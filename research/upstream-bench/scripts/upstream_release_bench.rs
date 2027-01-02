use std::time::{Duration, Instant};

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}
fn read_pcm(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect("raw pcm read");
    b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()
}
fn pct(mut xs: Vec<f64>, q: f64) -> f64 {
    if xs.is_empty() { return 0.0; }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ix = ((xs.len() - 1) as f64 * q / 100.0).round() as usize;
    xs[ix]
}
fn text_of(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    for w in words {
        if !out.is_empty() && !w.join { out.push(' '); }
        out.push_str(&w.text);
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 8 {
        eprintln!("usage: upstream_release_bench MODEL VAD TPAR-or-none RAWF32 MODE BEAM CHUNK_MS [LOWCPU]");
        std::process::exit(2);
    }
    let (model, vad, tpar, raw) = (&args[1], &args[2], &args[3], &args[4]);
    let mode = &args[5];
    let beam: usize = args[6].parse().unwrap();
    let chunk_ms: u64 = args[7].parse().unwrap();
    let low_cpu = args.get(8).is_some_and(|x| x == "1" || x == "lowcpu");
    let pcm = read_pcm(raw);
    let audio_s = pcm.len() as f64 / 16000.0;
    let mut models = tinyasr::Models::load_file(model, vad).expect("model load");
    models.set_threads(4);
    if tpar != "none" {
        models.set_para_file(Some(std::path::Path::new(tpar))).expect("tinypar load");
    }
    if mode == "file" {
        let t0 = Instant::now();
        let mut tr = tinyasr::Transcription::new(&models, "ru", beam).expect("transcription");
        tr.push(&pcm);
        tr.finish();
        let mut text = String::new();
        for piece in &mut tr {
            let part = text_of(&piece);
            if !text.is_empty() && !part.is_empty() { text.push(' '); }
            text.push_str(&part);
        }
        let elapsed = t0.elapsed().as_secs_f64();
        println!("{{\"mode\":\"file\",\"audio_s\":{:.6},\"elapsed_s\":{:.6},\"rtf\":{:.6},\"beam\":{},\"low_cpu\":false,\"text\":\"{}\"}}", audio_s, elapsed, audio_s / elapsed.max(1e-9), beam, esc(&text));
        return;
    }

    let wall0 = Instant::now();
    let mut opt = tinyasr::Options::default();
    opt.beam = beam;
    opt.low_cpu = low_cpu;
    opt.clock = Some(Box::new(move || wall0.elapsed().as_secs_f64()));
    let mut session = tinyasr::Session::new(&models, "ru", opt).expect("session");
    let chunk = (16000usize * chunk_ms as usize) / 1000;
    let paced = mode == "paced";
    let started = Instant::now();
    let mut computes = Vec::new();
    let mut partials = 0usize;
    let mut commits = 0usize;
    let mut emitted = 0usize;
    let mut committed = String::new();
    for part in pcm.chunks(chunk) {
        let c0 = Instant::now();
        for ev in session.push(part) {
            match ev {
                tinyasr::Event::Partial { .. } => partials += 1,
                tinyasr::Event::Commit(ws) => {
                    commits += 1;
                    let t = text_of(&ws);
                    if !committed.is_empty() && !t.is_empty() { committed.push(' '); }
                    committed.push_str(&t);
                }
                tinyasr::Event::Replace(ws) => { committed = text_of(&ws); }
                tinyasr::Event::Eou { .. } => {}
            }
        }
        computes.push(c0.elapsed().as_secs_f64() * 1000.0);
        emitted += part.len();
        if paced {
            let target = Duration::from_secs_f64(emitted as f64 / 16000.0);
            let elapsed = started.elapsed();
            if target > elapsed { std::thread::sleep(target - elapsed); }
        }
    }
    let fin0 = Instant::now();
    for ev in session.finish() {
        match ev {
            tinyasr::Event::Partial { .. } => partials += 1,
            tinyasr::Event::Commit(ws) => {
                commits += 1;
                let t = text_of(&ws);
                if !committed.is_empty() && !t.is_empty() { committed.push(' '); }
                committed.push_str(&t);
            }
            tinyasr::Event::Replace(ws) => { committed = text_of(&ws); }
            tinyasr::Event::Eou { .. } => {}
        }
    }
    let finish_s = fin0.elapsed().as_secs_f64();
    let total_s = started.elapsed().as_secs_f64();
    println!("{{\"mode\":\"{}\",\"audio_s\":{:.6},\"total_s\":{:.6},\"finish_after_audio_s\":{:.6},\"compute_p50_ms\":{:.3},\"compute_p95_ms\":{:.3},\"compute_max_ms\":{:.3},\"partials\":{},\"commits\":{},\"beam\":{},\"low_cpu\":{},\"chunk_ms\":{},\"text\":\"{}\"}}", mode, audio_s, total_s, finish_s, pct(computes.clone(), 50.0), pct(computes.clone(), 95.0), computes.iter().copied().fold(0.0, f64::max), partials, commits, beam, low_cpu, chunk_ms, esc(&committed));
}
