use std::fs;

fn wav16(path: &str) -> Vec<f32> {
    let b = fs::read(path).expect("read wav");
    let mut pos = 12usize;
    while pos + 8 <= b.len() {
        let n = u32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if &b[pos..pos + 4] == b"data" {
            return b[pos + 8..pos + 8 + n]
                .chunks_exact(2)
                .map(|x| i16::from_le_bytes([x[0], x[1]]) as f32 / 32768.0)
                .collect();
        }
        pos += 8 + n + (n & 1);
    }
    panic!("wav data chunk not found");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: vad_trace silero_vad.onnx input-16k-mono-s16.wav");
        std::process::exit(2);
    }
    let vad = tinyasr::Vad::from_onnx(&fs::read(&args[1]).expect("read vad")).expect("parse vad");
    let x = wav16(&args[2]);
    let mut st = tinyasr::VadState::new();
    for (i, ch) in x.chunks(512).enumerate() {
        if ch.len() < 512 {
            break;
        }
        let p = vad.chunk(&mut st, ch);
        let rms = (ch.iter().map(|v| v * v).sum::<f32>() / ch.len() as f32).sqrt();
        let peak = ch.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        println!(
            "{:.3}\tp={:.6}\trms={:.8}\tpeak={:.8}",
            i as f32 * 0.032,
            p,
            rms,
            peak
        );
    }
}
