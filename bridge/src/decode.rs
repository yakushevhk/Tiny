use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::JobControl;
use crate::resample::{StreamingResampler, TARGET_RATE, mono_interleaved};

pub struct DecodedAudioInfo {
    #[allow(dead_code)]
    pub source_rate: u32,
    #[allow(dead_code)]
    pub source_channels: u16,
    pub duration: f32,
}

const MAX_COMPRESSED_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_OUTPUT_SECONDS: f32 = 90.0 * 60.0;
const MAX_OUTPUT_SAMPLES: usize = (MAX_OUTPUT_SECONDS as usize) * TARGET_RATE as usize;

pub fn decode_file_stream(
    path: &str,
    ctl: &JobControl,
    mut progress: impl FnMut(f32, f32),
    sink: &mut dyn FnMut(&[f32]) -> Result<(), String>,
) -> Result<DecodedAudioInfo, String> {
    let p = Path::new(path);
    if !p.is_file() {
        return Err(format!("audio file not found: {path}"));
    }
    let len = std::fs::metadata(p)
        .map_err(|e| format!("cannot stat {path}: {e}"))?
        .len();
    if len == 0 {
        return Err(format!("audio file is empty: {path}"));
    }
    if len > MAX_COMPRESSED_BYTES {
        return Err(format!(
            "audio file is too large ({len} bytes; limit {MAX_COMPRESSED_BYTES})"
        ));
    }
    let ext = p
        .extension()
        .and_then(|x| x.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !matches!(
        ext.as_str(),
        "wav"
            | "wave"
            | "flac"
            | "mp3"
            | "m4a"
            | "aac"
            | "mp4"
            | "ogg"
            | "oga"
            | "opus"
            | "webm"
            | "mka"
            | "caf"
            | "aiff"
            | "aif"
    ) {
        return Err(format!(
            "unsupported or unknown audio format extension '.{ext}' for {path}"
        ));
    }
    let file = File::open(p).map_err(|e| format!("cannot open {path}: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    hint.with_extension(&ext);
    let probed = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| format!("cannot recognize audio container {path}: {e}"))?;
    let mut format = probed;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| format!("no default audio track in {path}"))?;
    let track_id = track.id;
    let codec_params = track
        .codec_params
        .as_ref()
        .ok_or_else(|| format!("codec parameters missing in {path}"))?
        .audio()
        .ok_or_else(|| format!("track is not audio in {path}"))?;
    let rate = codec_params
        .sample_rate
        .ok_or_else(|| format!("unknown sample rate in {path}"))?;
    let channels = codec_params
        .channels
        .as_ref()
        .ok_or_else(|| format!("unknown channel count in {path}"))?
        .count() as u16;
    if rate == 0 || rate > 768_000 {
        return Err(format!("unsupported sample rate {rate} in {path}"));
    }
    if channels == 0 || channels > 32 {
        return Err(format!("unsupported channel count {channels} in {path}"));
    }
    let mut decoder = match symphonia::default::get_codecs()
        .make_audio_decoder(codec_params, &AudioDecoderOptions::default())
    {
        Ok(x) => x,
        Err(e) => {
            // Symphonia does not currently provide an Opus decoder. Use ffmpeg only as a
            // controlled subprocess fallback: argv is passed without a shell, input is a
            // local path already validated by extension/size, ffmpeg is restricted to the file
            // protocol, stdin is closed, PCM output is byte-capped, and runtime is bounded.
            return decode_with_ffmpeg_stream(path, ctl, progress, sink).map_err(|fe| {
                if fe == "cancelled" {
                    fe
                } else {
                    format!(
                        "no decoder for audio track in {path}: {e}; ffmpeg fallback failed: {fe}"
                    )
                }
            });
        }
    };
    let mut compressed_done = 0u64;
    let mut output_samples = 0usize;
    let mut last_progress = std::time::Instant::now();
    let mut resampler = StreamingResampler::new(rate)?;
    let max_source_frames = (MAX_OUTPUT_SECONDS * rate as f32) as usize;
    let mut source_frames = 0usize;
    loop {
        if ctl.cancel.load(std::sync::atomic::Ordering::SeqCst) {
            return Err("cancelled".into());
        }
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymphoniaError::ResetRequired) => {
                return Err("decoder reset required after stream discontinuity".into());
            }
            Err(e) => return Err(format!("demux failed for {path}: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        compressed_done = compressed_done.saturating_add(packet.data.len() as u64);
        let decoded = match decoder.decode(&packet) {
            Ok(x) => x,
            Err(SymphoniaError::DecodeError(e)) => {
                return Err(format!("audio decode failed for {path}: {e}"));
            }
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(e) => return Err(format!("audio decode failed for {path}: {e}")),
        };
        let n_interleaved = decoded.samples_interleaved();
        if n_interleaved == 0 {
            continue;
        }
        let mut interleaved = vec![0.0f32; n_interleaved];
        decoded.copy_to_slice_interleaved(&mut interleaved);
        let frames = interleaved.len() / channels as usize;
        if frames == 0 {
            continue;
        }
        source_frames = source_frames.saturating_add(frames);
        if source_frames > max_source_frames {
            return Err(format!(
                "audio is too long after decode (limit {} seconds)",
                MAX_OUTPUT_SECONDS
            ));
        }
        let mono = mono_interleaved(&interleaved[..frames * channels as usize], channels)?;
        let mut out = Vec::new();
        resampler.push(&mono, &mut out)?;
        output_samples = output_samples.saturating_add(out.len());
        if output_samples > MAX_OUTPUT_SAMPLES {
            return Err(format!(
                "audio is too long after resample (limit {} seconds)",
                MAX_OUTPUT_SECONDS
            ));
        }
        if !out.is_empty() {
            sink(&out)?;
        }
        if last_progress.elapsed() >= std::time::Duration::from_millis(200) {
            progress((compressed_done as f32 / len as f32).min(1.0), 1.0);
            last_progress = std::time::Instant::now();
        }
    }
    let mut tail = Vec::new();
    resampler.flush(&mut tail)?;
    output_samples = output_samples.saturating_add(tail.len());
    if output_samples > MAX_OUTPUT_SAMPLES {
        return Err(format!(
            "audio is too long after resample (limit {} seconds)",
            MAX_OUTPUT_SECONDS
        ));
    }
    if !tail.is_empty() {
        sink(&tail)?;
    }
    progress(1.0, 1.0);
    if output_samples == 0 {
        return Err(format!("no decodable audio samples in {path}"));
    }
    let duration = output_samples as f32 / TARGET_RATE as f32;
    Ok(DecodedAudioInfo {
        source_rate: rate,
        source_channels: channels,
        duration,
    })
}

fn decode_with_ffmpeg_stream(
    path: &str,
    ctl: &JobControl,
    mut progress: impl FnMut(f32, f32),
    sink: &mut dyn FnMut(&[f32]) -> Result<(), String>,
) -> Result<DecodedAudioInfo, String> {
    if ctl.cancel.load(std::sync::atomic::Ordering::SeqCst) {
        return Err("cancelled".into());
    }
    progress(0.05, 1.0);
    let local_path = std::fs::canonicalize(path)
        .map_err(|e| format!("cannot resolve local audio path {path}: {e}"))?
        .to_string_lossy()
        .into_owned();
    let mut child = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-timelimit",
            "120",
            "-protocol_whitelist",
            "file",
            "-i",
            local_path.as_str(),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start ffmpeg fallback decoder: {e}"))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| "ffmpeg stdout unavailable".to_string())?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| "ffmpeg stderr unavailable".to_string())?;
    let err_thread = std::thread::spawn(move || {
        // Keep draining so ffmpeg cannot block on a full stderr pipe, but retain only
        // a bounded diagnostic prefix if the process emits a very large amount.
        const STDERR_DIAGNOSTIC_CAP: usize = 64 * 1024;
        let mut retained = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            match stderr.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let room = STDERR_DIAGNOSTIC_CAP.saturating_sub(retained.len());
                    if room > 0 {
                        retained.extend_from_slice(&buf[..n.min(room)]);
                    }
                }
                Err(_) => break,
            }
        }
        retained
    });
    let mut buf = [0u8; 16 * 1024];
    let mut remainder = Vec::new();
    let mut output_samples = 0usize;
    loop {
        if ctl.cancel.load(std::sync::atomic::Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("cancelled".into());
        }
        let n = stdout
            .read(&mut buf)
            .map_err(|e| format!("cannot read ffmpeg PCM output: {e}"))?;
        if n == 0 {
            break;
        }
        remainder.extend_from_slice(&buf[..n]);
        let whole = remainder.len() / 4 * 4;
        if whole == 0 {
            continue;
        }
        let mut samples = Vec::with_capacity(whole / 4);
        for b in remainder[..whole].as_chunks::<4>().0 {
            samples.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
        remainder.drain(..whole);
        output_samples = output_samples.saturating_add(samples.len());
        if output_samples > MAX_OUTPUT_SAMPLES {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "audio is too long after decode (limit {} seconds)",
                MAX_OUTPUT_SECONDS
            ));
        }
        if let Err(e) = sink(&samples) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
        progress(
            (output_samples as f32 / MAX_OUTPUT_SAMPLES as f32).min(0.99),
            1.0,
        );
    }
    let status = child
        .wait()
        .map_err(|e| format!("ffmpeg fallback decoder failed to exit: {e}"))?;
    let stderr_bytes = err_thread.join().unwrap_or_default();
    if ctl.cancel.load(std::sync::atomic::Ordering::SeqCst) {
        return Err("cancelled".into());
    }
    if !status.success() {
        let err = String::from_utf8_lossy(&stderr_bytes);
        return Err(format!("ffmpeg exited with {}: {}", status, err.trim()));
    }
    progress(1.0, 1.0);
    if output_samples == 0 {
        return Err("ffmpeg produced no valid PCM output".into());
    }
    let duration = output_samples as f32 / TARGET_RATE as f32;
    if duration > MAX_OUTPUT_SECONDS {
        return Err(format!(
            "audio is too long ({duration:.1}s; limit {MAX_OUTPUT_SECONDS:.1}s)"
        ));
    }
    Ok(DecodedAudioInfo {
        source_rate: TARGET_RATE,
        source_channels: 1,
        duration,
    })
}
