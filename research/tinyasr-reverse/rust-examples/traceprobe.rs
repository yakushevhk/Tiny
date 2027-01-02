use std::fs;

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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = args.get(1).map(String::as_str).unwrap_or("/tmp/tinyasr-models/en-ru-uk.tzf");
    let wav = args.get(2).map(String::as_str).unwrap_or("/tmp/tinyasr-models/mtedx16.wav");
    let lang = args.get(3).map(String::as_str).unwrap_or("ru");
    let topk = args.get(4).and_then(|x| x.parse().ok()).unwrap_or(8);
    let m = tinyasr::model::Model::from_file(std::path::Path::new(model)).unwrap();
    let langi = m.langs.iter().position(|l| l.code == lang).unwrap();
    println!("frame\ttime_s\tdur\tduration_logp\ttop_tokens(id:piece:logp)");
    for st in m.greedy_trace(&wav16(wav), langi, topk) {
        let toks: Vec<String> = st.top_tokens.iter().map(|&(id, lp)| format!("{}:{}:{:.3}", id, m.pieces[id as usize], lp)).collect();
        let ds: Vec<String> = st.duration_logp.iter().enumerate().map(|(i, x)| format!("{}:{:.2}", i, x)).collect();
        println!("{}\t{:.3}\t{}\t{}\t{}", st.frame, st.frame as f32 * 0.04, st.chosen_duration, ds.join(","), toks.join(" "));
    }
}
