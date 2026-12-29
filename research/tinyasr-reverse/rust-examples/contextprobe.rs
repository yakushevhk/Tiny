use std::{fs, time::Instant};

fn wav16(path: &str) -> Vec<f32> {
    let b = fs::read(path).unwrap();
    let mut pos = 12;
    let mut data = &b[..];
    while pos + 8 <= b.len() {
        let n = u32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if &b[pos..pos + 4] == b"data" { data = &b[pos + 8..pos + 8 + n]; break; }
        pos += 8 + n + (n & 1);
    }
    data.chunks_exact(2).map(|x| i16::from_le_bytes([x[0], x[1]]) as f32 / 32768.0).collect()
}

fn text_of(tr: &mut tinyasr::Transcription) -> String {
    let mut text = String::new();
    for piece in tr {
        for w in piece {
            if !w.join && !text.is_empty() { text.push(' '); }
            text.push_str(&w.text);
        }
    }
    text
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = args.get(1).map(String::as_str).unwrap_or("/tmp/tinyasr-models/en-ru-uk.tzf");
    let wav = args.get(2).map(String::as_str).unwrap_or("/tmp/fleurs-eval/pcm/1609.wav");
    let lang = args.get(3).map(String::as_str).unwrap_or("ru");
    let beam = args.get(4).and_then(|x| x.parse().ok()).unwrap_or(4);
    let phrases: Vec<&str> = args.get(5..).unwrap_or(&[]).iter().map(String::as_str).collect();
    let mut m = tinyasr::Models::load_file(model, "/tmp/tinyasr-models/silero_vad.onnx").unwrap();
    m.set_para_file(Some(std::path::Path::new("/tmp/tinyasr-models/tinypar.tpar"))).unwrap();
    m.set_threads(4);
    let pcm = wav16(wav);
    for use_ctx in [false, true] {
        if use_ctx && phrases.is_empty() { continue }
        let mut tr = tinyasr::Transcription::new(&m, lang, beam).unwrap();
        if use_ctx { tr.set_context_phrases(&phrases, 1.3); }
        let t = Instant::now();
        tr.push(&pcm); tr.finish();
        let text = text_of(&mut tr);
        println!("{}\t{:.3}s\t{}", if use_ctx {"context"} else {"plain"}, t.elapsed().as_secs_f32(), text);
    }
}
