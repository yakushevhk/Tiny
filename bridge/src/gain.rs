use std::sync::Arc;

use tinyasr::{Vad, VadState};

/// Experimental bounded speech-gated input normalization.
///
/// The detector always inspects the original unscaled input. Gain is opened only
/// when that detector reports speech-like audio, is capped both in ratio and by
/// the chunk peak, and is smoothed to avoid pumping. It is intentionally a
/// pipeline experiment, not a model/weight modification.
pub struct GainControl {
    vad: Arc<Vad>,
    state: VadState,
    pending: Vec<f32>,
    gain: f32,
    open: bool,
    recent_peak: f32,
}

const CHUNK: usize = 512;
const SPEECH_ON: f32 = 0.08;
const SPEECH_OFF: f32 = 0.04;
const TARGET_RMS: f32 = 0.055;
const MAX_GAIN: f32 = 32.0; // +30.1 dB
const PEAK_CAP: f32 = 0.92;

impl GainControl {
    pub fn new(vad: Arc<Vad>) -> Self {
        Self {
            vad,
            state: VadState::new(),
            pending: Vec::new(),
            gain: 1.0,
            open: false,
            recent_peak: 0.0,
        }
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.pending.extend_from_slice(input);
        while self.pending.len() >= CHUNK {
            let chunk: Vec<f32> = self.pending.drain(..CHUNK).collect();
            let p = self.vad.chunk(&mut self.state, &chunk);
            if p >= SPEECH_ON {
                self.open = true;
            } else if p <= SPEECH_OFF {
                self.open = false;
            }
            let rms = (chunk.iter().map(|v| v * v).sum::<f32>() / chunk.len() as f32).sqrt();
            let peak = chunk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            self.recent_peak = (self.recent_peak * 0.95).max(peak);
            // Normalize only genuinely low-level input. Loud or already noisy input is
            // left untouched: raising it would mostly raise noise and can erase onsets
            // by changing the acoustic scale seen by the fixed model.
            let quiet_input = self.recent_peak < 0.05;
            let target = if self.open && quiet_input && rms > 1e-7 && peak > 1e-7 {
                (TARGET_RMS / rms)
                    .min(MAX_GAIN)
                    .min(PEAK_CAP / peak)
                    .max(1.0)
            } else {
                1.0
            };
            // Fast enough attack to protect quiet onsets, slower release to avoid
            // syllable-to-syllable pumping.
            self.gain = if target > self.gain {
                self.gain + (target - self.gain) * 0.65
            } else {
                self.gain + (target - self.gain) * 0.12
            };
            if (self.gain - 1.0).abs() < 0.01 {
                self.gain = 1.0;
            }
            out.extend(chunk.iter().map(|v| (v * self.gain).clamp(-1.0, 1.0)));
        }
    }

    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if !self.pending.is_empty() {
            let gain = self.gain;
            out.extend(self.pending.drain(..).map(|v| (v * gain).clamp(-1.0, 1.0)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_are_sane() {
        assert!(TARGET_RMS > 0.0 && TARGET_RMS < 0.2);
        assert!(MAX_GAIN > 1.0 && MAX_GAIN <= 64.0);
        assert!(PEAK_CAP < 1.0 && SPEECH_OFF < SPEECH_ON);
    }
}
