use std::fs::File;
use std::path::Path;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::formats::probe::Hint;

use crate::resample::{mono_interleaved, resample_whole_mono, TARGET_RATE};
use crate::JobControl;

pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub source_rate: u32,
    pub source_channels: u16,
    pub duration: f32,
}

const MAX_COMPRESSED_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_OUTPUT_SECONDS: f32 = 90.0 * 60.0;

pub fn decode_file(path: &str, ctl: &JobControl, mut progress: impl FnMut(f32, f32)) -> Result<DecodedAudio, String> {
    let p = Path::new(path);
    if !p.is_file() { return Err(format!("audio file not found: {path}")); }
    let len = std::fs::metadata(p).map_err(|e| format!("cannot stat {path}: {e}"))?.len();
    if len == 0 { return Err(format!("audio file is empty: {path}")); }
    if len > MAX_COMPRESSED_BYTES { return Err(format!("audio file is too large ({len} bytes; limit {MAX_COMPRESSED_BYTES})")); }
    let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
    if !matches!(ext.as_str(), "wav" | "wave" | "flac" | "mp3" | "m4a" | "aac" | "mp4" | "ogg" | "oga" | "opus" | "webm" | "mka" | "caf" | "aiff" | "aif") {
        return Err(format!("unsupported or unknown audio format extension '.{ext}' for {path}"));
    }
    let file = File::open(p).map_err(|e| format!("cannot open {path}: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    hint.with_extension(&ext);
    let probed = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| format!("cannot recognize audio container {path}: {e}"))?;
    let mut format = probed;
    let track = format.default_track(TrackType::Audio).ok_or_else(|| format!("no default audio track in {path}"))?;
    let track_id = track.id;
    let codec_params = track.codec_params.as_ref().ok_or_else(|| format!("codec parameters missing in {path}"))?.audio().ok_or_else(|| format!("track is not audio in {path}"))?;
    let rate = codec_params.sample_rate.ok_or_else(|| format!("unknown sample rate in {path}"))?;
    let channels = codec_params.channels.as_ref().ok_or_else(|| format!("unknown channel count in {path}"))?.count() as u16;
    if rate == 0 || rate > 768_000 { return Err(format!("unsupported sample rate {rate} in {path}")); }
    if channels == 0 || channels > 32 { return Err(format!("unsupported channel count {channels} in {path}")); }
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(codec_params, &AudioDecoderOptions::default())
        .map_err(|e| format!("no decoder for audio track in {path}: {e}"))?;
    let mut mono = Vec::new();
    let mut compressed_done = 0u64;
    let mut last_progress = std::time::Instant::now();
    let max_source_frames = (MAX_OUTPUT_SECONDS * rate as f32) as usize;
    loop {
        if ctl.cancel.load(std::sync::atomic::Ordering::SeqCst) { return Err("cancelled".into()); }
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymphoniaError::ResetRequired) => return Err("decoder reset required after stream discontinuity".into()),
            Err(e) => return Err(format!("demux failed for {path}: {e}")),
        };
        if packet.track_id != track_id { continue }
        compressed_done = compressed_done.saturating_add(packet.data.len() as u64);
        let decoded = match decoder.decode(&packet) {
            Ok(x) => x,
            Err(SymphoniaError::DecodeError(e)) => return Err(format!("audio decode failed for {path}: {e}")),
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(format!("audio decode failed for {path}: {e}")),
        };
        let n_interleaved = decoded.samples_interleaved();
        if n_interleaved == 0 { continue }
        let mut interleaved = vec![0.0f32; n_interleaved];
        decoded.copy_to_slice_interleaved(&mut interleaved);
        let frames = interleaved.len() / channels as usize;
        if frames == 0 { continue }
        let chunk = mono_interleaved(&interleaved[..frames * channels as usize], channels)?;
        mono.extend_from_slice(&chunk);
        if mono.len() > max_source_frames {
            return Err(format!("audio is too long after decode (limit {} seconds)", MAX_OUTPUT_SECONDS));
        }
        if last_progress.elapsed() >= std::time::Duration::from_millis(200) {
            progress((compressed_done as f32 / len as f32).min(1.0), 1.0);
            last_progress = std::time::Instant::now();
        }
    }
    progress(1.0, 1.0);
    if mono.is_empty() { return Err(format!("no decodable audio samples in {path}")); }
    let samples = resample_whole_mono(&mono, rate)?;
    let duration = samples.len() as f32 / TARGET_RATE as f32;
    if duration > MAX_OUTPUT_SECONDS { return Err(format!("audio is too long ({duration:.1}s; limit {MAX_OUTPUT_SECONDS:.1}s)")); }
    Ok(DecodedAudio { samples, source_rate: rate, source_channels: channels, duration })
}
