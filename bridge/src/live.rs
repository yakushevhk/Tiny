use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread;
use std::time::{Duration, Instant};

use crate::decode::decode_file_stream;
use crate::protocol::{DeviceOut, EventOut};
use crate::resample::{StreamingResampler, TARGET_RATE, mono_interleaved};
use crate::{
    App, JobControl, cancelled, done, emit, emit_error, emit_tiny_events, paused, stopped,
    unregister_job,
};

const CAPTURE_QUEUE_CHUNKS: usize = 64;
const INFER_CHUNK: usize = 512;

struct AudioChunk {
    samples: Vec<f32>,
    rms: f32,
    peak: f32,
    at_input: f32,
}

pub fn enumerate_devices() -> Vec<DeviceOut> {
    let mut out = Vec::new();
    for host_id in cpal::available_hosts() {
        let Ok(host) = cpal::host_from_id(host_id) else {
            continue;
        };
        let default = host
            .default_input_device()
            .and_then(|d| d.id().ok())
            .map(|x| x.to_string());
        let Ok(devices) = host.input_devices() else {
            continue;
        };
        for d in devices {
            let id = d
                .id()
                .map(|x| x.to_string())
                .unwrap_or_else(|_| "unknown".into());
            let label = d
                .description()
                .map(|x| x.to_string())
                .unwrap_or_else(|_| id.clone());
            let is_default = default.as_ref().is_some_and(|x| *x == id);
            out.push(DeviceOut {
                id,
                label,
                is_default,
                input: true,
            });
        }
    }
    out
}

pub fn run_live(
    app: Arc<App>,
    request: u64,
    models: Arc<tinyasr::Models>,
    ctl: JobControl,
    device: String,
    lang: String,
    beam: usize,
    hotwords: Vec<String>,
    context_score: f32,
) {
    let started = Instant::now();
    if let Err(e) = run_live_inner(
        request,
        models,
        &ctl,
        device,
        &lang,
        beam,
        hotwords,
        context_score,
        started,
    ) {
        if e != "cancelled" {
            emit_error(Some(request), e);
        }
    }
    unregister_job(&app, request);
}

fn run_live_inner(
    request: u64,
    models: Arc<tinyasr::Models>,
    ctl: &JobControl,
    device: String,
    lang: &str,
    beam: usize,
    hotwords: Vec<String>,
    context_score: f32,
    started: Instant,
) -> Result<(), String> {
    let (tx, rx) = sync_channel::<AudioChunk>(CAPTURE_QUEUE_CHUNKS);
    let dropped = Arc::new(AtomicU64::new(0));
    let mut producer = if let Some(path) = device.strip_prefix("inject:") {
        Producer::Injection(start_injection(
            path.to_string(),
            tx.clone(),
            ctl.clone(),
            dropped.clone(),
        )?)
    } else {
        Producer::Cpal(start_capture(
            request,
            &device,
            tx.clone(),
            ctl.clone(),
            dropped.clone(),
        )?)
    };
    let (source_name, rate, channels, simulated) = producer.info();
    emit(&EventOut::Started {
        request,
        mode: "live".into(),
        device: source_name,
        simulated_input: simulated,
        sample_rate: rate,
        channels,
    });
    let mut opt = tinyasr::Options::default();
    opt.decode_rtf = 0.25;
    opt.clock = Some(Box::new(move || started.elapsed().as_secs_f64()));
    opt.beam = beam;
    let mut session = tinyasr::Session::new(&models, lang, opt)
        .map_err(|e| format!("cannot create live session: {e}"))?;
    if !hotwords.is_empty() {
        let refs: Vec<&str> = hotwords.iter().map(|s| s.as_str()).collect();
        session.set_context_phrases(&refs, context_score);
    }
    let mut resampler = StreamingResampler::new(rate)?;
    let mut pcm = Vec::new();
    let mut audio_at = 0.0f32;
    let mut overflow_reported = 0u64;
    let mut last_overflow_emit = Instant::now() - Duration::from_millis(500);
    let mut last_level_emit = Instant::now() - Duration::from_millis(500);
    loop {
        let drops = dropped.load(Ordering::SeqCst);
        if drops != overflow_reported && last_overflow_emit.elapsed() >= Duration::from_millis(250)
        {
            overflow_reported = drops;
            last_overflow_emit = Instant::now();
            emit(&EventOut::Overflow {
                request,
                dropped: drops,
                at: audio_at,
            });
        }
        if cancelled(ctl) {
            producer.stop();
            done(request, audio_at, started, true);
            return Ok(());
        }
        if producer.capture_failed() {
            // The cpal error callback already emitted the concrete OS/backend error;
            // still finish the request so clients never wait forever after unplug/device loss.
            producer.stop();
            done(request, audio_at, started, false);
            return Ok(());
        }
        if stopped(ctl) {
            producer.stop();
            let mut tail = Vec::new();
            resampler.flush(&mut tail)?;
            pcm.extend_from_slice(&tail);
            if !pcm.is_empty() {
                emit_tiny_events(request, session.push(&pcm));
                audio_at += pcm.len() as f32 / TARGET_RATE as f32;
                pcm.clear();
            }
            emit_tiny_events(request, session.finish());
            done(request, audio_at, started, false);
            return Ok(());
        }
        match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(chunk) => {
                if paused(ctl) {
                    continue;
                }
                let mono = mono_interleaved(&chunk.samples, channels)?;
                resampler.push(&mono, &mut pcm)?;
                if last_level_emit.elapsed() >= Duration::from_millis(100) {
                    last_level_emit = Instant::now();
                    emit(&EventOut::Level {
                        request,
                        at: chunk.at_input,
                        rms: chunk.rms,
                        peak: chunk.peak,
                    });
                }
                while pcm.len() >= INFER_CHUNK {
                    let part: Vec<f32> = pcm.drain(..INFER_CHUNK).collect();
                    emit_tiny_events(request, session.push(&part));
                    audio_at += part.len() as f32 / TARGET_RATE as f32;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if producer.finished() {
                    let mut tail = Vec::new();
                    resampler.flush(&mut tail)?;
                    pcm.extend_from_slice(&tail);
                    if !pcm.is_empty() {
                        emit_tiny_events(request, session.push(&pcm));
                        audio_at += pcm.len() as f32 / TARGET_RATE as f32;
                        pcm.clear();
                    }
                    emit_tiny_events(request, session.finish());
                    done(request, audio_at, started, false);
                    return Ok(());
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                let mut tail = Vec::new();
                resampler.flush(&mut tail)?;
                pcm.extend_from_slice(&tail);
                if !pcm.is_empty() {
                    emit_tiny_events(request, session.push(&pcm));
                    audio_at += pcm.len() as f32 / TARGET_RATE as f32;
                    pcm.clear();
                }
                emit_tiny_events(request, session.finish());
                done(request, audio_at, started, false);
                return Ok(());
            }
        }
    }
}

enum Producer {
    Cpal(CpalProducer),
    Injection(InjectionProducer),
}

impl Producer {
    fn info(&self) -> (String, u32, u16, bool) {
        match self {
            Producer::Cpal(p) => (p.name.clone(), p.rate, p.channels, false),
            Producer::Injection(p) => (p.path.clone(), 16_000, 1, true),
        }
    }
    fn stop(&mut self) {
        match self {
            Producer::Cpal(p) => p.stop(),
            Producer::Injection(p) => p.stop(),
        }
    }
    fn finished(&self) -> bool {
        match self {
            Producer::Cpal(_) => false,
            Producer::Injection(p) => p.finished.load(Ordering::SeqCst),
        }
    }
    fn capture_failed(&self) -> bool {
        match self {
            Producer::Cpal(p) => p.failed.load(Ordering::SeqCst),
            Producer::Injection(_) => false,
        }
    }
}

struct CpalProducer {
    stream: Option<cpal::Stream>,
    name: String,
    rate: u32,
    channels: u16,
    failed: Arc<AtomicBool>,
}

impl CpalProducer {
    fn stop(&mut self) {
        self.stream.take();
    }
}

fn send_chunk(
    tx: &SyncSender<AudioChunk>,
    samples: Vec<f32>,
    input_rate: u32,
    frames_before: &mut u64,
    dropped: &Arc<AtomicU64>,
) {
    if samples.is_empty() {
        return;
    }
    let mut sum2 = 0.0f32;
    let mut peak = 0.0f32;
    for &x in &samples {
        sum2 += x * x;
        peak = peak.max(x.abs());
    }
    let rms = (sum2 / samples.len().max(1) as f32).sqrt();
    let frames = samples.len() as u64;
    let at_input = *frames_before as f32 / input_rate as f32;
    *frames_before += frames;
    let chunk = AudioChunk {
        samples,
        rms,
        peak,
        at_input,
    };
    if tx.try_send(chunk).is_err() {
        // Bounded queue: dropping and reporting backpressure is preferable to unbounded memory growth.
        dropped.fetch_add(1, Ordering::SeqCst);
    }
}

fn start_capture(
    request: u64,
    device_sel: &str,
    tx: SyncSender<AudioChunk>,
    ctl: JobControl,
    dropped: Arc<AtomicU64>,
) -> Result<CpalProducer, String> {
    let host = cpal::default_host();
    let device = if device_sel == "default" || device_sel.is_empty() {
        host.default_input_device()
            .ok_or_else(|| "no input audio device".to_string())?
    } else {
        let mut found = None;
        if let Ok(devices) = host.input_devices() {
            for d in devices {
                let id = d.id().map(|x| x.to_string()).unwrap_or_default();
                let label = d.description().map(|x| x.to_string()).unwrap_or_default();
                if id == device_sel || label == device_sel {
                    found = Some(d);
                    break;
                }
            }
        }
        found.ok_or_else(|| format!("input audio device not found: {device_sel}"))?
    };
    let name = device
        .description()
        .map(|x| x.to_string())
        .unwrap_or_else(|_| {
            device
                .id()
                .map(|x| x.to_string())
                .unwrap_or_else(|_| "input".into())
        });
    let config = device
        .default_input_config()
        .map_err(|e| format!("cannot get input device config: {e}"))?;
    let rate = config.sample_rate();
    let channels = config.channels();
    if channels == 0 || channels > 32 {
        return Err(format!("unsupported capture channel count {channels}"));
    }
    let frames_before = 0u64;
    let ctl_err = ctl.clone();
    let failed = Arc::new(AtomicBool::new(false));
    let failed_err = failed.clone();
    let err_fn = move |e| {
        failed_err.store(true, Ordering::SeqCst);
        if !ctl_err.cancel.load(Ordering::SeqCst) {
            emit_error(Some(request), format!("audio capture stream error: {e}"));
        }
    };
    macro_rules! build {
        ($t:ty, $scale:expr) => {{
            let tx2 = tx.clone();
            let mut frames = frames_before;
            device
                .build_input_stream(
                    config.clone().into(),
                    move |data: &[$t], _: &cpal::InputCallbackInfo| {
                        let scale: fn($t) -> f32 = $scale;
                        let samples: Vec<f32> = data.iter().map(|&x| scale(x)).collect();
                        send_chunk(&tx2, samples, rate, &mut frames, &dropped);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("cannot open input stream: {e}"))?
        }};
    }
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => build!(f32, |x| x),
        cpal::SampleFormat::I16 => build!(i16, |x| x as f32 / 32768.0),
        cpal::SampleFormat::I32 => build!(i32, |x| x as f32 / 2147483648.0),
        cpal::SampleFormat::I8 => build!(i8, |x| x as f32 / 128.0),
        cpal::SampleFormat::U8 => build!(u8, |x| (x as f32 - 128.0) / 128.0),
        cpal::SampleFormat::U16 => build!(u16, |x| (x as f32 - 32768.0) / 32768.0),
        cpal::SampleFormat::U32 => build!(u32, |x| (x as f32 - 2147483648.0) / 2147483648.0),
        other => return Err(format!("unsupported capture sample format {other:?}")),
    };
    stream
        .play()
        .map_err(|e| format!("cannot start input stream: {e}"))?;
    Ok(CpalProducer {
        stream: Some(stream),
        name,
        rate,
        channels,
        failed,
    })
}

struct InjectionProducer {
    path: String,
    finished: Arc<std::sync::atomic::AtomicBool>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl InjectionProducer {
    fn stop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn start_injection(
    path: String,
    tx: SyncSender<AudioChunk>,
    ctl: JobControl,
    dropped: Arc<AtomicU64>,
) -> Result<InjectionProducer, String> {
    let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let finished2 = finished.clone();
    let cancel2 = cancel.clone();
    let ctl2 = ctl.clone();
    let path2 = path.clone();
    let handle = thread::spawn(move || {
        let mut frames_before = 0u64;
        let result = decode_file_stream(&path2, &ctl2, |_, _| {}, &mut |chunk| {
            for part in chunk.chunks(1600) {
                if cancel2.load(Ordering::SeqCst) || ctl2.cancel.load(Ordering::SeqCst) {
                    return Err("cancelled".into());
                }
                send_chunk(&tx, part.to_vec(), 16_000, &mut frames_before, &dropped);
                thread::sleep(Duration::from_millis(35)); // injected fixture: intentionally near-realtime, not a microphone
            }
            Ok(())
        });
        if let Err(e) = result {
            if e != "cancelled" {
                emit_error(
                    None,
                    format!("injected audio decode failed for {path2}: {e}"),
                );
            }
        }
        finished2.store(true, Ordering::SeqCst);
    });
    Ok(InjectionProducer {
        path,
        finished,
        cancel,
        handle: Some(handle),
    })
}
