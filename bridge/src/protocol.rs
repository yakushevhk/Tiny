use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordOut {
    pub text: String,
    pub start: f32,
    pub end: f32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub join: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_logp: Option<f32>,
}

impl WordOut {
    pub fn from_word(w: &tinyasr::Word, include_confidence: bool) -> Self {
        Self {
            text: w.text.clone(),
            start: w.start,
            end: w.end,
            join: w.join,
            token_logp: include_confidence.then_some(w.token_logp),
        }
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
        #[serde(default)]
        vad_on: Option<f32>,
        #[serde(default)]
        vad_off: Option<f32>,
        #[serde(default)]
        vad_dynamic: bool,
    },
    Devices {
        request: u64,
    },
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
        #[serde(default = "default_gain_mode")]
        gain_mode: String,
        #[serde(default)]
        include_confidence: bool,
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
        #[serde(default = "default_gain_mode")]
        gain_mode: String,
        #[serde(default)]
        low_cpu: bool,
        #[serde(default)]
        include_confidence: bool,
    },
    LivePause {
        request: u64,
    },
    LiveResume {
        request: u64,
    },
    LiveStop {
        request: u64,
    },
    Cancel {
        request: u64,
    },
    Shutdown,
}

fn default_beam() -> usize {
    4
}
fn default_threads() -> usize {
    4
}
fn default_device() -> String {
    "default".into()
}
fn default_context_score() -> f32 {
    tinyasr::DEFAULT_CONTEXT_SCORE
}
fn default_gain_mode() -> String {
    "off".into()
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventOut {
    Ready {
        bridge: String,
        tinyasr: u32,
        protocol: u32,
    },
    Loaded {
        languages: Vec<String>,
        model_sha256: String,
        vad_sha256: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        para_sha256: Option<String>,
        threads: usize,
    },
    Devices {
        request: u64,
        devices: Vec<DeviceOut>,
    },
    Started {
        request: u64,
        mode: String,
        device: String,
        simulated_input: bool,
        sample_rate: u32,
        channels: u16,
    },
    Level {
        request: u64,
        at: f32,
        rms: f32,
        peak: f32,
    },
    Overflow {
        request: u64,
        dropped: u64,
        at: f32,
    },
    Partial {
        request: u64,
        open: Vec<WordOut>,
        tail: Vec<WordOut>,
    },
    Commit {
        request: u64,
        words: Vec<WordOut>,
    },
    Replace {
        request: u64,
        words: Vec<WordOut>,
    },
    Eou {
        request: u64,
        at: f32,
        p: f32,
    },
    Progress {
        request: u64,
        done: f32,
        total: f32,
        stage: String,
    },
    Done {
        request: u64,
        audio: f32,
        elapsed: f32,
        realtime_factor: f32,
        cancelled: bool,
    },
    Error {
        request: u64,
        message: String,
    },
    Shutdown,
}

#[derive(Debug, Serialize)]
pub struct DeviceOut {
    pub id: String,
    pub label: String,
    pub is_default: bool,
    pub input: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_snake_case_decode() {
        let c: Command = serde_json::from_str(
            r#"{"type":"live_start","request":7,"device":"default","lang":"ru","beam":4}"#,
        )
        .expect("decode");
        match c {
            Command::LiveStart {
                request,
                device,
                lang,
                beam,
                ..
            } => {
                assert_eq!(request, 7);
                assert_eq!(device, "default");
                assert_eq!(lang, "ru");
                assert_eq!(beam, 4);
            }
            _ => panic!("wrong command"),
        }
    }

    #[test]
    fn event_serializes_as_json_lines_value() {
        let ev = EventOut::Overflow {
            request: 3,
            dropped: 2,
            at: 1.5,
        };
        let v: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&ev).unwrap()).unwrap();
        assert_eq!(v["type"], "overflow");
        assert_eq!(v["request"], 3);
        assert_eq!(v["dropped"], 2);
    }

    #[test]
    fn join_false_is_omitted_but_true_is_present() {
        let w0 = WordOut {
            text: "a".into(),
            start: 0.0,
            end: 0.1,
            join: false,
            token_logp: None,
        };
        let w1 = WordOut {
            text: "b".into(),
            start: 0.1,
            end: 0.2,
            join: true,
            token_logp: None,
        };
        let w2 = WordOut {
            token_logp: Some(-0.25),
            ..w1.clone()
        };
        assert!(serde_json::to_string(&w0).unwrap().find("join").is_none());
        assert!(
            serde_json::to_string(&w1)
                .unwrap()
                .contains("\"join\":true")
        );
        assert!(!serde_json::to_string(&w1).unwrap().contains("token_logp"));
        assert!(
            serde_json::to_string(&w2)
                .unwrap()
                .contains("\"token_logp\":-0.25")
        );
    }
}
