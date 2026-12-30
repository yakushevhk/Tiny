use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread;
use std::time::{Duration, Instant};

use crate::decode::decode_file_stream;
use crate::gain::GainControl;
use crate::protocol::{DeviceOut, EventOut};
use crate::resample::{StreamingResampler, TARGET_RATE, mono_interleaved};
use crate::{
    App, JobControl, cancelled, done, done_with_reason, emit, emit_error, emit_tiny_events, paused,
    stopped, unregister_job,
};

const CAPTURE_QUEUE_CHUNKS: usize = 64;
const INFER_CHUNK: usize = 512;

struct AudioChunk {
    samples: Vec<f32>,
    rms: f32,
    peak: f32,
    at_input: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InjectionMode {
    Fast,
    Realtime,
    MockDropout,
    MockUnplug,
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

#[allow(clippy::too_many_arguments)]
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
    gain_mode: String,
    low_cpu: bool,
    include_confidence: bool,
    silence_stop_ms: u64,
    vad_on: f32,
    vad_off: f32,
    redecode_onset_ms: u64,
    redecode_refresh_ms: u64,
    redecode_backoff_ms: u64,
    redecode_warmup_ms: u64,
    stable_partials: bool,
    hide_stream_tail: bool,
    live_beam: u64,
    final_beam: u64,
    inject_chunk_ms: u64,
    vad: Arc<tinyasr::Vad>,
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
        gain_mode,
        low_cpu,
        include_confidence,
        silence_stop_ms,
        vad_on,
        vad_off,
        redecode_onset_ms,
        redecode_refresh_ms,
        redecode_backoff_ms,
        redecode_warmup_ms,
        stable_partials,
        hide_stream_tail,
        live_beam,
        final_beam,
        inject_chunk_ms,
        vad,
        started,
    ) && e != "cancelled"
    {
        emit_error(Some(request), e);
    }
    unregister_job(&app, request);
}

#[allow(clippy::too_many_arguments)]
fn run_live_inner(
    request: u64,
    models: Arc<tinyasr::Models>,
    ctl: &JobControl,
    device: String,
    lang: &str,
    beam: usize,
    hotwords: Vec<String>,
    context_score: f32,
    gain_mode: String,
    low_cpu: bool,
    include_confidence: bool,
    silence_stop_ms: u64,
    vad_on: f32,
    vad_off: f32,
    redecode_onset_ms: u64,
    redecode_refresh_ms: u64,
    redecode_backoff_ms: u64,
    redecode_warmup_ms: u64,
    stable_partials: bool,
    hide_stream_tail: bool,
    live_beam: u64,
    final_beam: u64,
    inject_chunk_ms: u64,
    vad: Arc<tinyasr::Vad>,
    started: Instant,
) -> Result<(), String> {
    if gain_mode != "off" && gain_mode != "vad" {
        return Err(format!(
            "unknown gain_mode '{gain_mode}' (expected off or vad)"
        ));
    }
    if silence_stop_ms > 0 && !(500..=10_000).contains(&silence_stop_ms) {
        return Err(format!(
            "silence_stop_ms must be 0 (disabled) or 500..=10000, got {silence_stop_ms}"
        ));
    }
    if !vad_on.is_finite()
        || !vad_off.is_finite()
        || !(0.0..=1.0).contains(&vad_on)
        || !(0.0..=1.0).contains(&vad_off)
        || vad_off > vad_on
    {
        return Err(format!(
            "invalid live vad thresholds: on={vad_on}, off={vad_off}"
        ));
    }
    if redecode_onset_ms != 0 && !(40..=320).contains(&redecode_onset_ms) {
        return Err(format!(
            "redecode_onset_ms must be 0 (upstream default) or 40..=320, got {redecode_onset_ms}"
        ));
    }
    if redecode_refresh_ms != 0 && !(80..=640).contains(&redecode_refresh_ms) {
        return Err(format!(
            "redecode_refresh_ms must be 0 (upstream default) or 80..=640, got {redecode_refresh_ms}"
        ));
    }
    if redecode_backoff_ms != 0 && !(80..=640).contains(&redecode_backoff_ms) {
        return Err(format!(
            "redecode_backoff_ms must be 0 (disabled) or 80..=640, got {redecode_backoff_ms}"
        ));
    }
    if redecode_warmup_ms != 0 && !(200..=2000).contains(&redecode_warmup_ms) {
        return Err(format!(
            "redecode_warmup_ms must be 0 (library default) or 200..=2000, got {redecode_warmup_ms}"
        ));
    }
    if live_beam > 16 {
        return Err(format!(
            "live_beam must be 0 (upstream default) or 1..=16, got {live_beam}"
        ));
    }
    if final_beam > 16 {
        return Err(format!(
            "final_beam must be 0 (upstream default) or 1..=16, got {final_beam}"
        ));
    }
    if inject_chunk_ms != 0 && !(20..=640).contains(&inject_chunk_ms) {
        return Err(format!(
            "inject_chunk_ms must be 0 (100 ms default) or 20..=640, got {inject_chunk_ms}"
        ));
    }
    // Tiny's opt-in low-CPU live mode is the product's fast realtime mode.
    // Zero-valued experiment knobs select the measured adaptive fast defaults here
    // while the vendored library defaults remain upstream-conservative. Rollback is
    // explicit: redecode_onset_ms=200, redecode_refresh_ms=640,
    // redecode_backoff_ms=0, final_beam=4.
    let redecode_onset_ms = if low_cpu && redecode_onset_ms == 0 {
        80
    } else {
        redecode_onset_ms
    };
    let redecode_refresh_ms = if low_cpu && redecode_refresh_ms == 0 {
        80
    } else {
        redecode_refresh_ms
    };
    let final_beam = if low_cpu && final_beam == 0 {
        3
    } else {
        final_beam
    };
    let redecode_backoff_ms = if low_cpu && redecode_backoff_ms == 0 {
        640
    } else {
        redecode_backoff_ms
    };
    let redecode_warmup_ms = if low_cpu && redecode_warmup_ms == 0 {
        800
    } else {
        redecode_warmup_ms
    };
    let (tx, rx) = sync_channel::<AudioChunk>(CAPTURE_QUEUE_CHUNKS);
    let dropped = Arc::new(AtomicU64::new(0));
    let injected = device
        .strip_prefix("injectrt:")
        .map(|p| (p, InjectionMode::Realtime))
        .or_else(|| {
            device
                .strip_prefix("inject:")
                .map(|p| (p, InjectionMode::Fast))
        })
        .or_else(|| {
            device
                .strip_prefix("mockdropout:")
                .map(|p| (p, InjectionMode::MockDropout))
        })
        .or_else(|| {
            device
                .strip_prefix("mockunplug:")
                .map(|p| (p, InjectionMode::MockUnplug))
        });
    let mut producer = if let Some((path, mode)) = injected {
        Producer::Injection(start_injection(
            request,
            path.to_string(),
            mode,
            inject_chunk_ms,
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
    let onset_frames = if redecode_onset_ms == 0 {
        5
    } else {
        redecode_onset_ms.div_ceil(40) as usize
    };
    let opt = tinyasr::Options {
        decode_rtf: 0.25,
        clock: Some(Box::new(move || started.elapsed().as_secs_f64())),
        beam,
        low_cpu,
        live_onset_frames: onset_frames,
        redecode_refresh_ms: redecode_refresh_ms as usize,
        redecode_backoff_ms: redecode_backoff_ms as usize,
        redecode_warmup_ms: redecode_warmup_ms as usize,
        stable_partials,
        hide_stream_tail,
        live_beam: live_beam as usize,
        final_beam: final_beam as usize,
    };
    let mut session = tinyasr::Session::new(&models, lang, opt)
        .map_err(|e| format!("cannot create live session: {e}"))?;
    if !hotwords.is_empty() {
        let refs: Vec<&str> = hotwords.iter().map(|s| s.as_str()).collect();
        session.set_context_phrases(&refs, context_score);
    }
    let mut silence_monitor = if silence_stop_ms > 0 {
        Some(SilenceMonitor::new(
            vad.clone(),
            vad_on,
            vad_off,
            silence_stop_ms,
        ))
    } else {
        None
    };
    let mut gain_ctl = if gain_mode == "vad" {
        Some(GainControl::new(vad))
    } else {
        None
    };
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
                let n = push_session_audio(
                    request,
                    &mut session,
                    &mut gain_ctl,
                    &pcm,
                    true,
                    include_confidence,
                );
                audio_at += n as f32 / TARGET_RATE as f32;
                pcm.clear();
            } else {
                let n = push_session_audio(
                    request,
                    &mut session,
                    &mut gain_ctl,
                    &[],
                    true,
                    include_confidence,
                );
                audio_at += n as f32 / TARGET_RATE as f32;
            }
            emit_tiny_events(request, session.finish(), include_confidence);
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
                let mut silence_reached = false;
                while pcm.len() >= INFER_CHUNK {
                    let part: Vec<f32> = pcm.drain(..INFER_CHUNK).collect();
                    if let Some(mon) = silence_monitor.as_mut() {
                        silence_reached = mon.push(&part);
                    }
                    let n = push_session_audio(
                        request,
                        &mut session,
                        &mut gain_ctl,
                        &part,
                        false,
                        include_confidence,
                    );
                    audio_at += n as f32 / TARGET_RATE as f32;
                    if silence_reached {
                        break;
                    }
                }
                if silence_reached {
                    producer.stop();
                    let mut tail = Vec::new();
                    resampler.flush(&mut tail)?;
                    pcm.extend_from_slice(&tail);
                    let n = push_session_audio(
                        request,
                        &mut session,
                        &mut gain_ctl,
                        &pcm,
                        true,
                        include_confidence,
                    );
                    audio_at += n as f32 / TARGET_RATE as f32;
                    emit_tiny_events(request, session.finish(), include_confidence);
                    done_with_reason(request, audio_at, started, false, Some("silence".into()));
                    return Ok(());
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if producer.finished() {
                    let mut tail = Vec::new();
                    resampler.flush(&mut tail)?;
                    pcm.extend_from_slice(&tail);
                    if !pcm.is_empty() {
                        let n = push_session_audio(
                            request,
                            &mut session,
                            &mut gain_ctl,
                            &pcm,
                            true,
                            include_confidence,
                        );
                        audio_at += n as f32 / TARGET_RATE as f32;
                        pcm.clear();
                    } else {
                        let n = push_session_audio(
                            request,
                            &mut session,
                            &mut gain_ctl,
                            &[],
                            true,
                            include_confidence,
                        );
                        audio_at += n as f32 / TARGET_RATE as f32;
                    }
                    emit_tiny_events(request, session.finish(), include_confidence);
                    done(request, audio_at, started, false);
                    return Ok(());
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                let mut tail = Vec::new();
                resampler.flush(&mut tail)?;
                pcm.extend_from_slice(&tail);
                if !pcm.is_empty() {
                    let n = push_session_audio(
                        request,
                        &mut session,
                        &mut gain_ctl,
                        &pcm,
                        true,
                        include_confidence,
                    );
                    audio_at += n as f32 / TARGET_RATE as f32;
                    pcm.clear();
                } else {
                    let n = push_session_audio(
                        request,
                        &mut session,
                        &mut gain_ctl,
                        &[],
                        true,
                        include_confidence,
                    );
                    audio_at += n as f32 / TARGET_RATE as f32;
                }
                emit_tiny_events(request, session.finish(), include_confidence);
                done(request, audio_at, started, false);
                return Ok(());
            }
        }
    }
}

fn push_session_audio(
    request: u64,
    session: &mut tinyasr::Session<'_>,
    gain_ctl: &mut Option<GainControl>,
    input: &[f32],
    finish_gain: bool,
    include_confidence: bool,
) -> usize {
    let mut shaped = Vec::new();
    if let Some(g) = gain_ctl.as_mut() {
        g.process(input, &mut shaped);
        if finish_gain {
            g.finish(&mut shaped);
        }
    } else {
        shaped.extend_from_slice(input);
    }
    if shaped.is_empty() {
        return 0;
    }
    let n = shaped.len();
    emit_tiny_events(request, session.push(&shaped), include_confidence);
    n
}

struct SilenceMonitor {
    vad: Arc<tinyasr::Vad>,
    state: tinyasr::VadState,
    pending: Vec<f32>,
    on: f32,
    off: f32,
    open: bool,
    spoke: bool,
    silent_samples: usize,
    stop_samples: usize,
}

impl SilenceMonitor {
    fn new(vad: Arc<tinyasr::Vad>, on: f32, off: f32, stop_ms: u64) -> Self {
        Self {
            vad,
            state: tinyasr::VadState::new(),
            pending: Vec::new(),
            on,
            off,
            open: false,
            spoke: false,
            silent_samples: 0,
            stop_samples: stop_ms as usize * TARGET_RATE as usize / 1000,
        }
    }

    /// Returns true once continuous standalone-VAD non-speech after speech reaches
    /// the configured bounded silence duration. Input is the ungained 16 kHz mono stream.
    fn push(&mut self, input: &[f32]) -> bool {
        const CHUNK: usize = 512;
        self.pending.extend_from_slice(input);
        while self.pending.len() >= CHUNK {
            let chunk: Vec<f32> = self.pending.drain(..CHUNK).collect();
            let p = self.vad.chunk(&mut self.state, &chunk);
            if p > self.on {
                self.open = true;
                self.spoke = true;
                self.silent_samples = 0;
            } else if p <= self.off {
                self.open = false;
            }
            if self.open {
                self.silent_samples = 0;
            } else if self.spoke {
                self.silent_samples += CHUNK;
            }
        }
        self.spoke && !self.open && self.silent_samples >= self.stop_samples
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
            Producer::Injection(p) => p.failed.load(Ordering::SeqCst),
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
    if device_sel == "mock:denied" {
        return Err("mock microphone permission denied".to_string());
    }
    if device_sel == "mock:no-device" {
        return Err("mock no input audio device".to_string());
    }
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
    failed: Arc<AtomicBool>,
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
    request: u64,
    path: String,
    mode: InjectionMode,
    inject_chunk_ms: u64,
    tx: SyncSender<AudioChunk>,
    ctl: JobControl,
    dropped: Arc<AtomicU64>,
) -> Result<InjectionProducer, String> {
    let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let failed = Arc::new(AtomicBool::new(false));
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let finished2 = finished.clone();
    let failed2 = failed.clone();
    let cancel2 = cancel.clone();
    let ctl2 = ctl.clone();
    let path2 = path.clone();
    let chunk_samples = 16
        * (if inject_chunk_ms == 0 {
            100
        } else {
            inject_chunk_ms
        }) as usize;
    let handle = thread::spawn(move || {
        let mut frames_before = 0u64;
        let playback_started = Instant::now();
        let result = decode_file_stream(&path2, &ctl2, |_, _| {}, &mut |chunk| {
            for part in chunk.chunks(chunk_samples) {
                if cancel2.load(Ordering::SeqCst) || ctl2.cancel.load(Ordering::SeqCst) {
                    return Err("cancelled".into());
                }
                let input_at = frames_before as f32 / 16_000.0;
                if mode == InjectionMode::MockUnplug && input_at >= 1.5 {
                    failed2.store(true, Ordering::SeqCst);
                    emit_error(
                        Some(request),
                        "mock hot-unplug: capture device removed".to_string(),
                    );
                    return Err("cancelled".into());
                }
                let in_dropout =
                    mode == InjectionMode::MockDropout && (1.0..2.0).contains(&input_at);
                if in_dropout {
                    frames_before += part.len() as u64;
                } else {
                    send_chunk(&tx, part.to_vec(), 16_000, &mut frames_before, &dropped);
                }
                if mode != InjectionMode::Fast {
                    // Realtime injected soak/latency mode: pace by the amount of
                    // audio already emitted, not by a fixed decode-dependent sleep.
                    let target = Duration::from_secs_f64(frames_before as f64 / 16_000.0);
                    let elapsed = playback_started.elapsed();
                    if target > elapsed {
                        thread::sleep(target - elapsed);
                    }
                } else {
                    thread::sleep(Duration::from_millis(35)); // fast injected fixture: intentionally not a microphone
                }
            }
            Ok(())
        });
        if let Err(e) = result
            && e != "cancelled"
        {
            emit_error(
                None,
                format!("injected audio decode failed for {path2}: {e}"),
            );
        }
        finished2.store(true, Ordering::SeqCst);
    });
    Ok(InjectionProducer {
        path,
        finished,
        failed,
        cancel,
        handle: Some(handle),
    })
}
