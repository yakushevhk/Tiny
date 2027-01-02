use std::{fs, time::Instant};

fn wav16(path: &str) -> Vec<f32> {
    let b = fs::read(path).unwrap();
    assert_eq!(&b[..4], b"RIFF");
    let mut pos = 12;
    let mut data = &b[..];
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let n = u32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if id == b"data" { data = &b[pos + 8..pos + 8 + n]; break; }
        pos += 8 + n + (n & 1);
    }
    data.chunks_exact(2).map(|x| i16::from_le_bytes([x[0], x[1]]) as f32 / 32768.0).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut m = tinyasr::Models::load_file(args.get(4).map(String::as_str).unwrap_or("/tmp/tinyasr-models/en-ru-uk.tzf"), "/tmp/tinyasr-models/silero_vad.onnx").unwrap();
    m.set_para_file(Some(std::path::Path::new("/tmp/tinyasr-models/tinypar.tpar"))).unwrap();
    m.set_threads(4);
    let wav = args.get(1).map(String::as_str).unwrap_or("/tmp/tinyasr-models/harvard16.wav");
    let lang = args.get(2).map(String::as_str).unwrap_or("en");
    let beam = args.get(3).and_then(|x| x.parse().ok()).unwrap_or(4);
    let pcm = wav16(wav);
    let seconds = pcm.len() as f32 / 16000.0;
    let t = Instant::now();
    let mut tr = tinyasr::Transcription::new(&m, lang, beam).unwrap();
    tr.push(&pcm);
    tr.finish();
    let mut text = String::new();
    for piece in &mut tr {
        for w in piece {
            if !w.join && !text.is_empty() { text.push(' '); }
            text.push_str(&w.text);
        }
    }
    let elapsed = t.elapsed().as_secs_f32();
    println!("audio {:.1}s decode {:.2}s speed {:.1}x\n{}", seconds, elapsed, seconds / elapsed, text);
}
