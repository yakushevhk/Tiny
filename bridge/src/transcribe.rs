use std::sync::Arc;
use std::time::Instant;

use crate::{cancelled, done, emit, emit_error, unregister_job, words, App, JobControl};
use crate::decode::decode_file;
use crate::protocol::EventOut;

pub fn run_file(app: Arc<App>, request: u64, models: Arc<tinyasr::Models>, ctl: JobControl, path: String, lang: String, beam: usize, hotwords: Vec<String>, context_score: f32) {
    let started = Instant::now();
    let result = run_file_inner(request, models, &ctl, &path, &lang, beam, &hotwords, context_score, started);
    if let Err(e) = result {
        if e != "cancelled" { emit_error(Some(request), e); }
    }
    unregister_job(&app, request);
}

fn run_file_inner(request: u64, models: Arc<tinyasr::Models>, ctl: &JobControl, path: &str, lang: &str, beam: usize, hotwords: &[String], context_score: f32, started: Instant) -> Result<(), String> {
    if beam == 0 || beam > 16 { return Err(format!("beam must be 1..16, got {beam}")); }
    emit(&EventOut::Started { request, mode: "file".into(), device: path.into(), simulated_input: false, sample_rate: 0, channels: 0 });
    let decoded = decode_file(path, ctl, |done, total| {
        emit(&EventOut::Progress { request, done, total, stage: "decode".into() });
    })?;
    if cancelled(ctl) { done(request, decoded.duration, started, true); return Ok(()); }
    emit(&EventOut::Progress { request, done: 0.0, total: decoded.duration, stage: "inference".into() });
    let mut tr = tinyasr::Transcription::new(&models, lang, beam).map_err(|e| format!("cannot create transcription: {e}"))?;
    if !hotwords.is_empty() {
        let refs: Vec<&str> = hotwords.iter().map(|s| s.as_str()).collect();
        tr.set_context_phrases(&refs, context_score);
    }
    tr.push(&decoded.samples);
    tr.finish();
    let mut last_pos = 0.0f32;
    for piece in &mut tr {
        if cancelled(ctl) { done(request, decoded.duration, started, true); return Ok(()); }
        if piece.is_empty() { continue }
        emit(&EventOut::Commit { request, words: words(&piece) });
        let end = piece.iter().map(|w| w.end).fold(0.0f32, f32::max);
        if end > last_pos {
            last_pos = end;
            emit(&EventOut::Progress { request, done: end.min(decoded.duration), total: decoded.duration, stage: "inference".into() });
        }
    }
    done(request, decoded.duration, started, cancelled(ctl));
    Ok(())
}
