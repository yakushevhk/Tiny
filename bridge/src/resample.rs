use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{
    Async, FixedAsync, Indexing, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};

pub const TARGET_RATE: u32 = 16_000;

pub fn sinc_params() -> SincInterpolationParameters {
    SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: Some(0.92),
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    }
}

pub struct StreamingResampler {
    rate: u32,
    inner: Option<Async<f32>>,
    pending: Vec<f32>,
    delay_left: usize,
}

impl StreamingResampler {
    pub fn new(rate: u32) -> Result<Self, String> {
        if rate == 0 || rate > 768_000 {
            return Err(format!("unsupported capture sample rate {rate}"));
        }
        let inner = if rate == TARGET_RATE {
            None
        } else {
            let ratio = TARGET_RATE as f64 / rate as f64;
            Some(
                Async::<f32>::new_sinc(ratio, 1.0, &sinc_params(), 1024, 1, FixedAsync::Input)
                    .map_err(|e| format!("capture resampler init {rate}->{TARGET_RATE}: {e}"))?,
            )
        };
        let delay_left = inner.as_ref().map_or(0, |r| r.output_delay());
        Ok(Self {
            rate,
            inner,
            pending: Vec::new(),
            delay_left,
        })
    }

    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) -> Result<(), String> {
        if self.rate == TARGET_RATE {
            out.extend_from_slice(input);
            return Ok(());
        }
        self.pending.extend_from_slice(input);
        let Some(r) = self.inner.as_mut() else {
            return Ok(());
        };
        loop {
            let need = r.input_frames_next();
            if self.pending.len() < need {
                break;
            }
            let chunk: Vec<f32> = self.pending.drain(..need).collect();
            let adapter = InterleavedSlice::new(&chunk, 1, need)
                .map_err(|e| format!("capture resampler input: {e}"))?;
            let got = r
                .process(&adapter, None)
                .map_err(|e| format!("capture resample: {e}"))?
                .take_data();
            append_trimmed(&mut self.delay_left, got, out);
        }
        Ok(())
    }

    pub fn flush(&mut self, out: &mut Vec<f32>) -> Result<(), String> {
        if self.rate == TARGET_RATE || self.inner.is_none() {
            return Ok(());
        }
        let r = self.inner.as_mut().expect("checked");
        while !self.pending.is_empty() {
            let need = r.input_frames_next();
            let partial = self.pending.len().min(need);
            let mut chunk: Vec<f32> = self.pending.drain(..partial).collect();
            chunk.resize(need, 0.0);
            let adapter = InterleavedSlice::new(&chunk, 1, need)
                .map_err(|e| format!("capture resampler input: {e}"))?;
            let idx = Indexing {
                partial_len: Some(partial),
                ..Default::default()
            };
            let got = r
                .process(&adapter, Some(&idx))
                .map_err(|e| format!("capture resample flush: {e}"))?
                .take_data();
            append_trimmed(&mut self.delay_left, got, out);
            if partial < need {
                break;
            }
        }
        Ok(())
    }
}

pub fn mono_interleaved(input: &[f32], channels: u16) -> Result<Vec<f32>, String> {
    let ch = channels as usize;
    if ch == 0 || ch > 32 {
        return Err(format!("unsupported channel count {channels}"));
    }
    if ch == 1 {
        return Ok(input.to_vec());
    }
    let frames = input.len() / ch;
    let mut out = Vec::with_capacity(frames);
    for frame in 0..frames {
        let mut sum = 0.0f32;
        for c in 0..ch {
            sum += input[frame * ch + c];
        }
        out.push(sum / ch as f32);
    }
    Ok(out)
}

fn append_trimmed(delay_left: &mut usize, mut got: Vec<f32>, out: &mut Vec<f32>) {
    if *delay_left > 0 {
        let n = (*delay_left).min(got.len());
        got.drain(..n);
        *delay_left -= n;
    }
    out.extend_from_slice(&got);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mono_interleaved_downmixes_and_rejects_bad_channels() {
        let x = mono_interleaved(&[1.0, -1.0, 0.5, -0.5], 2).unwrap();
        assert_eq!(x, vec![0.0, 0.0]);
        assert!(mono_interleaved(&[0.0], 0).is_err());
        assert!(mono_interleaved(&[0.0], 33).is_err());
    }

    #[test]
    fn streaming_resampler_common_capture_rates_finish_finite() {
        for rate in [8_000, 24_000, 44_100, 48_000] {
            let mut r = StreamingResampler::new(rate).unwrap();
            let n = rate as usize / 2;
            let input: Vec<f32> = (0..n)
                .map(|i| (i as f32 * 440.0 * 2.0 * std::f32::consts::PI / rate as f32).sin() * 0.2)
                .collect();
            let mut out = Vec::new();
            for chunk in input.chunks(197) {
                r.push(chunk, &mut out).unwrap();
            }
            r.flush(&mut out).unwrap();
            assert!(out.iter().all(|x| x.is_finite()));
            let expected = TARGET_RATE as usize / 2;
            let delta = out.len().abs_diff(expected);
            assert!(
                delta <= 256,
                "rate {rate}: got {} samples, expected about {expected}",
                out.len()
            );
            assert!(out.iter().any(|x| x.abs() > 0.01));
        }
    }

    #[test]
    fn streaming_resampler_rejects_invalid_rates() {
        assert!(StreamingResampler::new(0).is_err());
        assert!(StreamingResampler::new(768_001).is_err());
    }
}
