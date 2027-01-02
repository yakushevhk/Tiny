use std::env;
use std::fs;
use tinyasr::model::{Model, trace};

fn u16le(b: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([b[p], b[p + 1]])
}
fn u32le(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]])
}

fn read_wav(path: &str) -> Result<Vec<f32>, String> {
    let b = fs::read(path).map_err(|e| format!("read wav: {e}"))?;
    if b.len() < 44 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not RIFF/WAVE".into());
    }
    let mut pos = 12usize;
    let (mut channels, mut rate, mut bits, mut format) = (0u16, 0u32, 0u16, 0u16);
    let mut data: Option<(usize, usize)> = None;
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let len = u32le(&b, pos + 4) as usize;
        let start = pos + 8;
        if start + len > b.len() {
            return Err("truncated chunk".into());
        }
        if id == b"fmt " {
            if len < 16 {
                return Err("short fmt".into());
            }
            format = u16le(&b, start);
            channels = u16le(&b, start + 2);
            rate = u32le(&b, start + 4);
            bits = u16le(&b, start + 14);
        } else if id == b"data" {
            data = Some((start, len));
        }
        pos = start + len + (len & 1);
    }
    if format != 1 || channels != 1 || rate != 16_000 || bits != 16 {
        return Err(format!(
            "unsupported wav format={format} channels={channels} rate={rate} bits={bits}"
        ));
    }
    let (start, len) = data.ok_or("missing data chunk")?;
    if len % 2 != 0 {
        return Err("odd pcm byte count".into());
    }
    let mut out = Vec::with_capacity(len / 2);
    for p in (start..start + len).step_by(2) {
        out.push(i16::from_le_bytes([b[p], b[p + 1]]) as f32 / 32768.0);
    }
    Ok(out)
}

fn arg(args: &[String], key: &str) -> Result<String, String> {
    args.iter()
        .position(|x| x == key)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .ok_or_else(|| format!("missing {key}"))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let model_path = arg(&args, "--model")?;
    let wav_path = arg(&args, "--wav")?;
    let out_prefix = arg(&args, "--out")?;
    let id = arg(&args, "--id")?;
    let reference = arg(&args, "--ref").unwrap_or_default();
    let beam: usize = arg(&args, "--beam")
        .unwrap_or_else(|_| "1".into())
        .parse()
        .map_err(|_| "bad beam")?;
    let lang_code = arg(&args, "--lang").unwrap_or_else(|_| "ru".into());
    let model = Model::from_file(std::path::Path::new(&model_path))?;
    let lang = model
        .langs
        .iter()
        .position(|l| l.code == lang_code)
        .ok_or_else(|| format!("language {lang_code} absent"))?;
    let audio = read_wav(&wav_path)?;
    let force_ids: Vec<u32> = arg(&args, "--force-ids").unwrap_or_default().split(',').filter(|x| !x.is_empty()).filter_map(|x| x.parse().ok()).collect();
    Model::trace_begin(&out_prefix)?;
    let encoded = model.encode_audio(&audio, lang);
    let (tokens, te, forced) = match encoded {
        Some((enc, te)) => {
            let tokens = model.search(&enc, te, lang, beam, false, None);
            let forced = if force_ids.is_empty() { None } else { model.forced_tdt(&enc, te, lang, &force_ids) };
            (tokens, te, forced)
        }
        None => (Vec::new(), 0, None),
    };
    Model::trace_end();
    let mut ts = String::new();
    for (i, t) in tokens.iter().enumerate() {
        if i != 0 {
            ts.push(',');
        }
        let piece = model.pieces.get(t.id as usize).map_or("", String::as_str);
        ts.push_str(&format!(
            "{{\"id\":{},\"piece\":\"{}\",\"frame\":{},\"time\":{},\"logp\":{}}}",
            t.id,
            trace::esc(piece),
            t.frame,
            trace::f(t.frame as f32 * 0.04),
            trace::f(t.logp)
        ));
    }
    let mut fs_events = String::new();
    let mut forced_score = String::from("null");
    let mut forced_count = 0usize;
    let mut curve_json = String::new();
    if let Some(forced_analysis) = &forced {
        let events = &forced_analysis.events;
        forced_score = trace::f(forced_analysis.score);
        forced_count = events.len();
        curve_json.push_str(&format!(",\"forced_curve_tokens\":{},\"forced_curve_frames\":{},\"forced_curve_states\":{},\"forced_curve_token_logps\":[", force_ids.len(), te, force_ids.len()+1));
        for (i, v) in forced_analysis.token_logps.iter().enumerate() {
            if i != 0 { curve_json.push(','); }
            if v.is_finite() { curve_json.push_str(&trace::f(*v)); } else { curve_json.push_str("null"); }
        }
        curve_json.push_str("],\"forced_curve_blank_logps\":[");
        for (i, v) in forced_analysis.blank_logps.iter().enumerate() {
            if i != 0 { curve_json.push(','); }
            if v.is_finite() { curve_json.push_str(&trace::f(*v)); } else { curve_json.push_str("null"); }
        }
        curve_json.push_str("],\"forced_curve_duration_logps\":[");
        for (i, v) in forced_analysis.duration_logps.iter().enumerate() {
            if i != 0 { curve_json.push(','); }
            if v.is_finite() { curve_json.push_str(&trace::f(*v)); } else { curve_json.push_str("null"); }
        }
        curve_json.push(']');
        for (i, e) in events.iter().enumerate() {
            if i != 0 { fs_events.push(','); }
            let piece = model.pieces.get(e.id as usize).map_or("", String::as_str);
            fs_events.push_str(&format!("{{\"blank\":{},\"id\":{},\"piece\":\"{}\",\"frame\":{},\"duration\":{},\"token_logp\":{},\"duration_logp\":{},\"score_after\":{}}}", e.blank, e.id, trace::esc(piece), e.frame, e.duration, trace::f(e.token_logp), trace::f(e.duration_logp), trace::f(e.score_after)));
        }
    }
    let final_json = format!("{{\"type\":\"teacher_trace_final\",\"id\":\"{}\",\"wav\":\"{}\",\"reference\":\"{}\",\"lang\":\"{}\",\"beam\":{},\"samples\":{},\"seconds\":{},\"encoder_frames\":{},\"token_count\":{},\"tokens\":[{}],\"forced_score\":{},\"forced_count\":{},\"forced_events\":[{}]{}}}", trace::esc(&id), trace::esc(&wav_path), trace::esc(&reference), trace::esc(&lang_code), beam, audio.len(), trace::f(audio.len() as f32 / 16000.0), te, tokens.len(), ts, forced_score, forced_count, fs_events, curve_json);
    fs::write(format!("{out_prefix}.final.json"), final_json + "\n")
        .map_err(|e| format!("write final: {e}"))?;
    Ok(())
}
