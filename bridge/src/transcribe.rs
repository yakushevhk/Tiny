use std::sync::Arc;
use std::time::Instant;

use crate::decode::decode_file_stream;
use crate::gain::GainControl;
use crate::protocol::EventOut;
use crate::{App, JobControl, cancelled, done, emit, emit_error, unregister_job, words};

#[allow(clippy::too_many_arguments)]
pub fn run_file(
    app: Arc<App>,
    request: u64,
    models: Arc<tinyasr::Models>,
    ctl: JobControl,
    path: String,
    lang: String,
    beam: usize,
    hotwords: Vec<String>,
    context_score: f32,
    gain_mode: String,
    include_confidence: bool,
    vad: std::sync::Arc<tinyasr::Vad>,
) {
    let started = Instant::now();
    let result = run_file_inner(
        request,
        models,
        &ctl,
        &path,
        &lang,
        beam,
        &hotwords,
        context_score,
        gain_mode,
        include_confidence,
        vad,
        started,
    );
    if let Err(e) = result {
        if e == "cancelled" {
            // Cancellation can race decode before a duration is known; still finish the
            // request explicitly so clients never wait forever for a terminal event.
            done(request, 0.0, started, true);
        } else {
            emit_error(Some(request), e);
        }
    }
    unregister_job(&app, request);
}

#[allow(clippy::too_many_arguments)]
fn run_file_inner(
    request: u64,
    models: Arc<tinyasr::Models>,
    ctl: &JobControl,
    path: &str,
    lang: &str,
    beam: usize,
    hotwords: &[String],
    context_score: f32,
    gain_mode: String,
    include_confidence: bool,
    vad: std::sync::Arc<tinyasr::Vad>,
    started: Instant,
) -> Result<(), String> {
    if beam == 0 || beam > 16 {
        return Err(format!("beam must be 1..16, got {beam}"));
    }
    emit(&EventOut::Started {
        request,
        mode: "file".into(),
        device: path.into(),
        simulated_input: false,
        sample_rate: 0,
        channels: 0,
    });
    let mut tr = tinyasr::Transcription::new(&models, lang, beam)
        .map_err(|e| format!("cannot create transcription: {e}"))?;
    if !hotwords.is_empty() {
        let refs: Vec<&str> = hotwords.iter().map(|s| s.as_str()).collect();
        tr.set_context_phrases(&refs, context_score);
    }
    emit(&EventOut::Progress {
        request,
        done: 0.0,
        total: 1.0,
        stage: "inference".into(),
    });
    if gain_mode != "off" && gain_mode != "vad" {
        return Err(format!(
            "unknown gain_mode '{gain_mode}' (expected off or vad)"
        ));
    }
    let mut gain_ctl = if gain_mode == "vad" {
        Some(GainControl::new(vad))
    } else {
        None
    };
    let mut last_pos = 0.0f32;
    // Incrementally polling upstream file transcription too early can cut a very
    // short initial word into its own premature piece (chunk-size dependent). Give
    // the VAD/EOU boundary logic one second of initial audio before the first poll;
    // the extra buffering is bounded and small compared with the sliding window.
    const FIRST_POLL_MIN_SAMPLES: usize = 16_000;
    let mut fed_samples = 0usize;
    let decoded = decode_file_stream(
        path,
        ctl,
        |done, total| {
            emit(&EventOut::Progress {
                request,
                done,
                total,
                stage: "decode".into(),
            });
        },
        &mut |chunk| {
            if cancelled(ctl) {
                return Err("cancelled".into());
            }
            let fed = if let Some(g) = gain_ctl.as_mut() {
                let mut shaped = Vec::new();
                g.process(chunk, &mut shaped);
                shaped
            } else {
                chunk.to_vec()
            };
            if !fed.is_empty() {
                tr.push(&fed);
                fed_samples = fed_samples.saturating_add(fed.len());
            }
            if fed_samples >= FIRST_POLL_MIN_SAMPLES {
                for piece in tr.by_ref() {
                    emit_piece(request, piece, 0.0, &mut last_pos, include_confidence);
                }
            }
            Ok(())
        },
    )?;
    if cancelled(ctl) {
        done(request, decoded.duration, started, true);
        return Ok(());
    }
    if let Some(g) = gain_ctl.as_mut() {
        let mut tail = Vec::new();
        g.finish(&mut tail);
        if !tail.is_empty() {
            tr.push(&tail);
            fed_samples = fed_samples.saturating_add(tail.len());
        }
    }
    if fed_samples >= FIRST_POLL_MIN_SAMPLES {
        for piece in tr.by_ref() {
            emit_piece(request, piece, 0.0, &mut last_pos, include_confidence);
        }
    }
    tr.finish();
    for piece in tr {
        if cancelled(ctl) {
            done(request, decoded.duration, started, true);
            return Ok(());
        }
        emit_piece(
            request,
            piece,
            decoded.duration,
            &mut last_pos,
            include_confidence,
        );
    }
    emit(&EventOut::Progress {
        request,
        done: decoded.duration,
        total: decoded.duration,
        stage: "inference".into(),
    });
    done(request, decoded.duration, started, cancelled(ctl));
    Ok(())
}

fn emit_piece(
    request: u64,
    piece: Vec<tinyasr::Word>,
    duration: f32,
    last_pos: &mut f32,
    include_confidence: bool,
) {
    if piece.is_empty()
        || !piece
            .iter()
            .any(|w| w.text.chars().any(char::is_alphanumeric))
    {
        return;
    }
    let end = piece.iter().map(|w| w.end).fold(0.0f32, f32::max);
    emit(&EventOut::Commit {
        request,
        words: words(&piece, include_confidence),
    });
    if end > *last_pos {
        *last_pos = end;
        if duration > 0.0 {
            emit(&EventOut::Progress {
                request,
                done: end.min(duration),
                total: duration,
                stage: "inference".into(),
            });
        }
    }
}
