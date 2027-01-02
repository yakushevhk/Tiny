use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;

mod decode;
mod gain;
mod live;
mod protocol;
mod resample;
mod transcribe;

use protocol::{Command, EventOut, WordOut};

pub type SharedModels = Arc<RwLock<Option<Arc<tinyasr::Models>>>>;

#[derive(Clone, Default)]
pub struct JobControl {
    pub stop: Arc<AtomicBool>,
    pub cancel: Arc<AtomicBool>,
    pub pause: Arc<AtomicBool>,
}

pub struct App {
    models: SharedModels,
    vad: RwLock<Option<Arc<tinyasr::Vad>>>,
    jobs: Mutex<HashMap<u64, JobControl>>,
}

fn emit(ev: &EventOut) {
    let s = serde_json::to_string(ev).expect("event json");
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let _ = out.write_all(s.as_bytes());
    let _ = out.write_all(b"\n");
    let _ = out.flush();
}

fn emit_error(request: Option<u64>, message: impl Into<String>) {
    emit(&EventOut::Error {
        request: request.unwrap_or(0),
        message: message.into(),
    });
}

fn sha256_file(path: &str) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h).map_err(|e| format!("cannot read {path}: {e}"))?;
    Ok(hex(&h.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 15) as usize] as char);
    }
    s
}

fn check_hash(path: &str, expected: &Option<String>) -> Result<String, String> {
    let got = sha256_file(path)?;
    if let Some(want) = expected
        && !want.eq_ignore_ascii_case(&got)
    {
        return Err(format!(
            "sha256 mismatch for {path}: got {got}, expected {want}"
        ));
    }
    Ok(got)
}

fn nonempty(x: Option<String>) -> Option<String> {
    x.filter(|s| !s.is_empty())
}

#[allow(clippy::too_many_arguments)]
fn load_models(
    app: &App,
    model: String,
    vad: String,
    para: Option<String>,
    model_sha256: Option<String>,
    vad_sha256: Option<String>,
    para_sha256: Option<String>,
    threads: usize,
    vad_on: Option<f32>,
    vad_off: Option<f32>,
    vad_dynamic: bool,
) {
    let para = nonempty(para);
    let model_sha256 = nonempty(model_sha256);
    let vad_sha256 = nonempty(vad_sha256);
    let para_sha256 = nonempty(para_sha256);
    let result = (|| -> Result<(Arc<tinyasr::Models>, EventOut, Arc<tinyasr::Vad>), String> {
        let threads = if threads == 0 { 4 } else { threads };
        if threads > 32 {
            return Err(format!(
                "threads must be 1..32 (or 0 for default), got {threads}"
            ));
        }
        let mh = check_hash(&model, &model_sha256)?;
        let vh = check_hash(&vad, &vad_sha256)?;
        let ph = match &para {
            Some(p) if !p.is_empty() => Some(check_hash(p, &para_sha256)?),
            _ => None,
        };
        let vad_bytes = std::fs::read(&vad).map_err(|e| format!("cannot read vad file: {e}"))?;
        let standalone_vad = tinyasr::Vad::from_onnx(&vad_bytes)
            .map_err(|e| format!("standalone vad load failed: {e}"))?;
        let mut m = tinyasr::Models::load_file(&model, &vad)
            .map_err(|e| format!("tinyasr load failed: {e}"))?;
        if let Some(p) = para.as_ref().filter(|p| !p.is_empty()) {
            m.set_para_file(Some(std::path::Path::new(p)))
                .map_err(|e| format!("tinypar load failed: {e}"))?;
        }
        match (vad_on, vad_off) {
            (Some(on), Some(off)) => m
                .set_vad_thresholds(on, off)
                .map_err(|e| format!("invalid vad thresholds: {e}"))?,
            (None, None) => {}
            _ => return Err("vad_on and vad_off must be supplied together".into()),
        }
        m.set_dynamic_vad(vad_dynamic);
        m.set_threads(threads);
        let languages = m.langs().iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let m = Arc::new(m);
        let ev = EventOut::Loaded {
            languages,
            model_sha256: mh,
            vad_sha256: vh,
            para_sha256: ph,
            threads,
        };
        Ok((m, ev, Arc::new(standalone_vad)))
    })();
    match result {
        Ok((m, ev, vad)) => {
            *app.models.write().expect("models lock") = Some(m);
            *app.vad.write().expect("vad lock") = Some(vad);
            emit(&ev);
        }
        Err(e) => emit_error(None, e),
    }
}

fn models(app: &App) -> Result<(Arc<tinyasr::Models>, Arc<tinyasr::Vad>), String> {
    let m = app
        .models
        .read()
        .expect("models lock")
        .clone()
        .ok_or_else(|| "models are not loaded".to_string())?;
    let v = app
        .vad
        .read()
        .expect("vad lock")
        .clone()
        .ok_or_else(|| "models are not loaded".to_string())?;
    Ok((m, v))
}

fn register_job(app: &App, request: u64) -> Result<JobControl, String> {
    let mut jobs = app.jobs.lock().expect("jobs lock");
    if jobs.contains_key(&request) {
        return Err(format!("request {request} is already active"));
    }
    let ctl = JobControl::default();
    jobs.insert(request, ctl.clone());
    Ok(ctl)
}

fn unregister_job(app: &Arc<App>, request: u64) {
    app.jobs.lock().expect("jobs lock").remove(&request);
}

fn job(app: &App, request: u64) -> Result<JobControl, String> {
    app.jobs
        .lock()
        .expect("jobs lock")
        .get(&request)
        .cloned()
        .ok_or_else(|| format!("request {request} is not active"))
}

fn list_devices(request: u64) {
    let devices = live::enumerate_devices();
    emit(&EventOut::Devices { request, devices });
}

#[cfg(unix)]
fn install_parent_watchdog(app: Arc<App>) {
    let initial_ppid = unsafe { libc::getppid() };
    #[cfg(target_os = "linux")]
    unsafe {
        // If the UI process crashes before its normal shutdown path, do not leave a
        // CPU/memory-hungry inference worker behind. PR_SET_PDEATHSIG is a fast path;
        // the ppid poll below also covers reparenting/race cases and other Unix hosts.
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM, 0, 0, 0);
    }
    thread::spawn(move || {
        loop {
            if unsafe { libc::getppid() } != initial_ppid {
                for c in app.jobs.lock().expect("jobs lock").values() {
                    c.cancel.store(true, Ordering::SeqCst);
                    c.stop.store(true, Ordering::SeqCst);
                }
                std::process::exit(0);
            }
            thread::sleep(std::time::Duration::from_millis(200));
        }
    });
}

fn main() {
    emit(&EventOut::Ready {
        bridge: env!("CARGO_PKG_VERSION").into(),
        tinyasr: tinyasr::version(),
        protocol: 1,
    });
    let app = Arc::new(App {
        models: Arc::new(RwLock::new(None)),
        vad: RwLock::new(None),
        jobs: Mutex::new(HashMap::new()),
    });
    #[cfg(unix)]
    install_parent_watchdog(Arc::clone(&app));
    let stdin = std::io::stdin();
    for line in BufReader::new(stdin.lock()).lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let cmd = match serde_json::from_str::<Command>(&line) {
            Ok(c) => c,
            Err(e) => {
                emit_error(None, format!("bad command json: {e}"));
                continue;
            }
        };
        match cmd {
            Command::Load {
                model,
                vad,
                para,
                model_sha256,
                vad_sha256,
                para_sha256,
                threads,
                vad_on,
                vad_off,
                vad_dynamic,
            } => {
                load_models(
                    &app,
                    model,
                    vad,
                    para,
                    model_sha256,
                    vad_sha256,
                    para_sha256,
                    threads,
                    vad_on,
                    vad_off,
                    vad_dynamic,
                );
            }
            Command::Devices { request } => list_devices(request),
            Command::File {
                request,
                path,
                lang,
                beam,
                hotwords,
                context_score,
                gain_mode,
                include_confidence,
            } => {
                let res: Result<(Arc<tinyasr::Models>, Arc<tinyasr::Vad>, JobControl), String> =
                    (|| {
                        let (m, vad) = models(&app)?;
                        let ctl = register_job(&app, request)?;
                        Ok((m, vad, ctl))
                    })();
                match res {
                    Ok((m, vad, ctl)) => {
                        let app2 = Arc::clone(&app);
                        thread::spawn(move || {
                            transcribe::run_file(
                                app2,
                                request,
                                m,
                                ctl,
                                path,
                                lang,
                                beam,
                                hotwords,
                                context_score,
                                gain_mode,
                                include_confidence,
                                vad,
                            );
                        });
                    }
                    Err(e) => emit_error(Some(request), e),
                }
            }
            Command::LiveStart {
                request,
                device,
                lang,
                beam,
                hotwords,
                context_score,
                gain_mode,
                low_cpu,
                include_confidence,
                silence_stop_ms,
                vad_on,
                vad_off,
                redecode_onset_ms,
                redecode_refresh_ms,
                redecode_backoff_ms,
                redecode_warmup_ms,
                stable_partials,
                hide_stream_tail,
                live_beam,
                final_beam,
                inject_chunk_ms,
            } => {
                let res: Result<(Arc<tinyasr::Models>, Arc<tinyasr::Vad>, JobControl), String> =
                    (|| {
                        let (m, vad) = models(&app)?;
                        let ctl = register_job(&app, request)?;
                        Ok((m, vad, ctl))
                    })();
                match res {
                    Ok((m, vad, ctl)) => {
                        let app2 = Arc::clone(&app);
                        thread::spawn(move || {
                            live::run_live(
                                app2,
                                request,
                                m,
                                ctl,
                                device,
                                lang,
                                beam,
                                hotwords,
                                context_score,
                                gain_mode,
                                low_cpu,
                                include_confidence,
                                silence_stop_ms,
                                vad_on,
                                vad_off,
                                redecode_onset_ms,
                                redecode_refresh_ms,
                                redecode_backoff_ms,
                                redecode_warmup_ms,
                                stable_partials,
                                hide_stream_tail,
                                live_beam,
                                final_beam,
                                inject_chunk_ms,
                                vad,
                            );
                        });
                    }
                    Err(e) => emit_error(Some(request), e),
                }
            }
            Command::LivePause { request } => match job(&app, request) {
                Ok(c) => c.pause.store(true, Ordering::SeqCst),
                Err(e) => emit_error(Some(request), e),
            },
            Command::LiveResume { request } => match job(&app, request) {
                Ok(c) => c.pause.store(false, Ordering::SeqCst),
                Err(e) => emit_error(Some(request), e),
            },
            Command::LiveStop { request } => match job(&app, request) {
                Ok(c) => c.stop.store(true, Ordering::SeqCst),
                Err(e) => emit_error(Some(request), e),
            },
            Command::Cancel { request } => match job(&app, request) {
                Ok(c) => c.cancel.store(true, Ordering::SeqCst),
                Err(e) => emit_error(Some(request), e),
            },
            Command::Shutdown => {
                for c in app.jobs.lock().expect("jobs lock").values() {
                    c.cancel.store(true, Ordering::SeqCst);
                    c.stop.store(true, Ordering::SeqCst);
                }
                emit(&EventOut::Shutdown);
                break;
            }
        }
    }
    // When stdin closes (batch/CLI use), let already accepted jobs finish instead of
    // killing their worker threads at process exit. Explicit Shutdown remains immediate.
    loop {
        let n = app.jobs.lock().expect("jobs lock").len();
        if n == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

pub fn words(ws: &[tinyasr::Word], include_confidence: bool) -> Vec<WordOut> {
    ws.iter()
        .map(|w| WordOut::from_word(w, include_confidence))
        .collect()
}

pub fn emit_tiny_events(request: u64, evs: Vec<tinyasr::Event>, include_confidence: bool) {
    for ev in evs {
        match ev {
            tinyasr::Event::Commit(ws) => emit(&EventOut::Commit {
                request,
                words: words(&ws, include_confidence),
            }),
            tinyasr::Event::Replace(ws) => emit(&EventOut::Replace {
                request,
                words: words(&ws, include_confidence),
            }),
            tinyasr::Event::Partial { open, tail } => emit(&EventOut::Partial {
                request,
                open: words(&open, include_confidence),
                tail: words(&tail, include_confidence),
            }),
            tinyasr::Event::Eou { at, p } => emit(&EventOut::Eou { request, at, p }),
        }
    }
}

pub fn cancelled(ctl: &JobControl) -> bool {
    ctl.cancel.load(Ordering::SeqCst)
}
pub fn stopped(ctl: &JobControl) -> bool {
    ctl.stop.load(Ordering::SeqCst)
}
pub fn paused(ctl: &JobControl) -> bool {
    ctl.pause.load(Ordering::SeqCst)
}

pub fn done(request: u64, audio: f32, started: std::time::Instant, cancelled: bool) {
    done_with_reason(request, audio, started, cancelled, None);
}

pub fn done_with_reason(
    request: u64,
    audio: f32,
    started: std::time::Instant,
    cancelled: bool,
    stop_reason: Option<String>,
) {
    let elapsed = started.elapsed().as_secs_f32();
    emit(&EventOut::Done {
        request,
        audio,
        elapsed,
        realtime_factor: if elapsed > 0.0 { audio / elapsed } else { 0.0 },
        cancelled,
        stop_reason,
    });
}

pub fn error_json(message: &str) -> String {
    json!({"error": message}).to_string()
}
