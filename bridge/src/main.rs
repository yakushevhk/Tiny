use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;

mod decode;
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
    if let Some(want) = expected {
        if !want.eq_ignore_ascii_case(&got) {
            return Err(format!(
                "sha256 mismatch for {path}: got {got}, expected {want}"
            ));
        }
    }
    Ok(got)
}

fn nonempty(x: Option<String>) -> Option<String> {
    x.filter(|s| !s.is_empty())
}

fn load_models(
    app: &App,
    model: String,
    vad: String,
    para: Option<String>,
    model_sha256: Option<String>,
    vad_sha256: Option<String>,
    para_sha256: Option<String>,
    threads: usize,
) {
    let para = nonempty(para);
    let model_sha256 = nonempty(model_sha256);
    let vad_sha256 = nonempty(vad_sha256);
    let para_sha256 = nonempty(para_sha256);
    let result = (|| -> Result<(Arc<tinyasr::Models>, EventOut), String> {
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
        let mut m = tinyasr::Models::load_file(&model, &vad)
            .map_err(|e| format!("tinyasr load failed: {e}"))?;
        if let Some(p) = para.as_ref().filter(|p| !p.is_empty()) {
            m.set_para_file(Some(std::path::Path::new(p)))
                .map_err(|e| format!("tinypar load failed: {e}"))?;
        }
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
        Ok((m, ev))
    })();
    match result {
        Ok((m, ev)) => {
            *app.models.write().expect("models lock") = Some(m);
            emit(&ev);
        }
        Err(e) => emit_error(None, e),
    }
}

fn models(app: &App) -> Result<Arc<tinyasr::Models>, String> {
    app.models
        .read()
        .expect("models lock")
        .clone()
        .ok_or_else(|| "models are not loaded".to_string())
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

fn main() {
    emit(&EventOut::Ready {
        bridge: env!("CARGO_PKG_VERSION").into(),
        tinyasr: tinyasr::version(),
        protocol: 1,
    });
    let app = Arc::new(App {
        models: Arc::new(RwLock::new(None)),
        jobs: Mutex::new(HashMap::new()),
    });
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
            } => {
                let res: Result<(Arc<tinyasr::Models>, JobControl), String> = (|| {
                    let m = models(&app)?;
                    let ctl = register_job(&app, request)?;
                    Ok((m, ctl))
                })();
                match res {
                    Ok((m, ctl)) => {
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
            } => {
                let res: Result<(Arc<tinyasr::Models>, JobControl), String> = (|| {
                    let m = models(&app)?;
                    let ctl = register_job(&app, request)?;
                    Ok((m, ctl))
                })();
                match res {
                    Ok((m, ctl)) => {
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
                for (_, c) in app.jobs.lock().expect("jobs lock").iter() {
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

pub fn words(ws: &[tinyasr::Word]) -> Vec<WordOut> {
    ws.iter().map(WordOut::from).collect()
}

pub fn emit_tiny_events(request: u64, evs: Vec<tinyasr::Event>) {
    for ev in evs {
        match ev {
            tinyasr::Event::Commit(ws) => emit(&EventOut::Commit {
                request,
                words: words(&ws),
            }),
            tinyasr::Event::Replace(ws) => emit(&EventOut::Replace {
                request,
                words: words(&ws),
            }),
            tinyasr::Event::Partial { open, tail } => emit(&EventOut::Partial {
                request,
                open: words(&open),
                tail: words(&tail),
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
    let elapsed = started.elapsed().as_secs_f32();
    emit(&EventOut::Done {
        request,
        audio,
        elapsed,
        realtime_factor: if elapsed > 0.0 { audio / elapsed } else { 0.0 },
        cancelled,
    });
}

pub fn error_json(message: &str) -> String {
    json!({"error": message}).to_string()
}
