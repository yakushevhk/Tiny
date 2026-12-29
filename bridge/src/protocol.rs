use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordOut {
    pub text: String,
    pub start: f32,
    pub end: f32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub join: bool,
}

impl From<&tinyasr::Word> for WordOut {
    fn from(w: &tinyasr::Word) -> Self {
        Self { text: w.text.clone(), start: w.start, end: w.end, join: w.join }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Command {
    Load {
        model: String,
        vad: String,
        #[serde(default)]
        para: Option<String>,
        #[serde(default)]
        model_sha256: Option<String>,
        #[serde(default)]
        vad_sha256: Option<String>,
        #[serde(default)]
        para_sha256: Option<String>,
        #[serde(default = "default_threads")]
        threads: usize,
    },
    Devices { request: u64 },
    File {
        request: u64,
        path: String,
        lang: String,
        #[serde(default = "default_beam")]
        beam: usize,
        #[serde(default)]
        hotwords: Vec<String>,
        #[serde(default = "default_context_score")]
        context_score: f32,
    },
    LiveStart {
        request: u64,
        #[serde(default = "default_device")]
        device: String,
        lang: String,
        #[serde(default = "default_beam")]
        beam: usize,
        #[serde(default)]
        hotwords: Vec<String>,
        #[serde(default = "default_context_score")]
        context_score: f32,
    },
    LivePause { request: u64 },
    LiveResume { request: u64 },
    LiveStop { request: u64 },
    Cancel { request: u64 },
    Shutdown,
}

fn default_beam() -> usize { 4 }
fn default_threads() -> usize { 4 }
fn default_device() -> String { "default".into() }
fn default_context_score() -> f32 { tinyasr::DEFAULT_CONTEXT_SCORE }

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventOut {
    Ready { bridge: String, tinyasr: u32, protocol: u32 },
    Loaded { languages: Vec<String>, model_sha256: String, vad_sha256: String, #[serde(skip_serializing_if = "Option::is_none")] para_sha256: Option<String>, threads: usize },
    Devices { request: u64, devices: Vec<DeviceOut> },
    Started { request: u64, mode: String, device: String, simulated_input: bool, sample_rate: u32, channels: u16 },
    Level { request: u64, at: f32, rms: f32, peak: f32 },
    Overflow { request: u64, dropped: u64, at: f32 },
    Partial { request: u64, open: Vec<WordOut>, tail: Vec<WordOut> },
    Commit { request: u64, words: Vec<WordOut> },
    Replace { request: u64, words: Vec<WordOut> },
    Eou { request: u64, at: f32, p: f32 },
    Progress { request: u64, done: f32, total: f32, stage: String },
    Done { request: u64, audio: f32, elapsed: f32, realtime_factor: f32, cancelled: bool },
    Error { request: u64, message: String },
    Shutdown,
}

#[derive(Debug, Serialize)]
pub struct DeviceOut {
    pub id: String,
    pub label: String,
    pub is_default: bool,
    pub input: bool,
}
