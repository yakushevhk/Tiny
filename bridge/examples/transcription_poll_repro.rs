//! Diagnostic reproducer for upstream chunked file-transcription polling behavior.
//! Run from the repository root after downloading models:
//! `cd bridge && cargo run --release --example transcription_poll_repro`
//! It is not used by the application or benchmark path.

use std::fs;
fn wavpcm(p: &str) -> Vec<f32> {
    let b = fs::read(p).unwrap();
    // fixture is canonical 16kHz mono s16le WAV; scan data chunk generically enough for diagnostic use
    let mut i = 12usize;
    while i + 8 <= b.len() {
        let tag = &b[i..i + 4];
        let n = u32::from_le_bytes(b[i + 4..i + 8].try_into().unwrap()) as usize;
        if tag == b"data" {
            return b[i + 8..i + 8 + n]
                .chunks_exact(2)
                .map(|x| i16::from_le_bytes([x[0], x[1]]) as f32 / 32768.0)
                .collect();
        }
        i += 8 + n + (n % 2);
    }
    panic!("no data")
}
fn run(m: &tinyasr::Models, x: &[f32], chunk: usize, label: &str) {
    let mut tr = tinyasr::Transcription::new(m, "ru", 4).unwrap();
    let mut words = Vec::new();
    if chunk == 0 {
        tr.push(x)
    } else {
        for c in x.chunks(chunk) {
            tr.push(c);
            while let Some(w) = tr.next() {
                words.extend(w)
            }
        }
    }
    tr.finish();
    while let Some(w) = tr.next() {
        words.extend(w)
    }
    println!(
        "{}: {}",
        label,
        words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    );
}

fn run_delay(m: &tinyasr::Models, x: &[f32], chunk: usize, delay: usize) {
    let mut tr = tinyasr::Transcription::new(m, "ru", 4).unwrap();
    let mut words = Vec::new();
    let mut fed = 0usize;
    for c in x.chunks(chunk) {
        tr.push(c);
        fed += c.len();
        if fed >= delay {
            while let Some(w) = tr.next() {
                words.extend(w)
            }
        }
    }
    tr.finish();
    while let Some(w) = tr.next() {
        words.extend(w)
    }
    println!(
        "delay{}: {}",
        delay,
        words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    );
}

fn main() {
    let mut m =
        tinyasr::Models::load_file("../models/en-ru-uk.tzf", "../models/silero_vad.onnx").unwrap();
    m.set_para_file(Some(std::path::Path::new("../models/tinypar.tpar")))
        .unwrap();
    let x = wavpcm("../fixtures/piper-ru-nokia.wav");
    println!("samples {} secs {}", x.len(), x.len() as f32 / 16000.0);
    run(&m, &x, 0, "all");
    for n in [512, 1600, 4096, 8192, 16000] {
        run(&m, &x, n, &format!("chunk{n}"))
    }
    for d in [512, 1024, 2048, 4096, 8192, 12000, 16000, 24000, 32000] {
        run_delay(&m, &x, 512, d)
    }
}
