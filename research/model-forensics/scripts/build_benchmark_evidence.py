#!/usr/bin/env python3
"""Aggregate existing and forensic benchmark artifacts into machine-readable audit evidence."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "benchmark/results"
FORENSIC = ROOT / "research/model-forensics/results"
OUT = FORENSIC / "benchmark-evidence.json"


def load(path):
    p = Path(path)
    return json.load(open(p)) if p.exists() else None


def subset_summary(s):
    if not s:
        return None
    keys = ["rows", "valid", "errors", "gain_mode", "hotwords", "context_score", "vad_on", "vad_off", "vad_dynamic", "simulated_input", "not_microphone", "realtime_paced"]
    out = {k: s.get(k) for k in keys if k in s}
    out["overall"] = s.get("overall")
    out["hardware"] = s.get("hardware")
    out["normalization"] = s.get("normalization")
    return out


def artifact(path):
    p = Path(path)
    return {"path": str(p.relative_to(ROOT)) if str(p).startswith(str(ROOT)) else str(p), "exists": p.exists()}


def main():
    tempo = load(FORENSIC / "tempo-file-summary.json")
    runtime = load(FORENSIC / "runtime-profile.json")
    perf = load(FORENSIC / "perf-hotspots.json")
    evidence = {
        "generated_by": "research/model-forensics/scripts/build_benchmark_evidence.py",
        "important_caveat": "Rows mix natural public FLEURS speech and synthetic Piper speech. Synthetic quiet is gain-reduced ordinary speech, not human whisper; tempo rows are digital perturbations, not natural fast/slow speech.",
        "datasets": {
            "fleurs_validation_public": {
                "license": "CC-BY-SA-4.0",
                "rows": 1075,
                "audio_vendored": False,
                "results": subset_summary(load(RES / "fleurs-validation-beam4-summary.json")),
                "artifacts": [artifact(RES / "fleurs-validation-beam4-results.jsonl"), artifact(RES / "fleurs-validation-error-taxonomy.json")]
            },
            "synthetic_robustness": {
                "license": "fictional Tiny scripts + pinned Piper Dmitri voice; see robustness-corpus-provenance.json",
                "manifest_sha256": "d77451046d3314e1f6ae5a746d6c8a2217ace9c4ca68090b126f030877f6438e",
                "file_dev": subset_summary(load(RES / "robustness-file-dev-summary.json")),
                "file_heldout": subset_summary(load(RES / "robustness-file-heldout-summary.json")),
                "live_dev_injected_not_mic": subset_summary(load(RES / "robustness-live-dev-summary.json")),
                "live_heldout_injected_not_mic": subset_summary(load(RES / "robustness-live-heldout-summary.json")),
                "artifacts": [artifact(RES / "robustness-corpus-manifest.jsonl"), artifact(RES / "robustness-corpus-provenance.json")]
            },
            "controlled_tempo_forensic": {
                "license": "same licensed synthetic Piper generation as robustness corpus",
                "results": subset_summary(tempo),
                "paired_variant_analysis": load(FORENSIC / "tempo-variant-analysis.json"),
                "artifacts": [artifact(FORENSIC / "tempo-corpus-manifest.jsonl"), artifact(FORENSIC / "tempo-corpus-provenance.json"), artifact(FORENSIC / "tempo-file-results.jsonl"), artifact(FORENSIC / "tempo-variant-analysis.json")]
            },
            "degradation": {
                "license": "licensed synthetic Piper/fictional scripts",
                "clean": subset_summary(load(RES / "degradation-clean-summary.json")),
                "clip": subset_summary(load(RES / "degradation-clip-summary.json")),
                "echo": subset_summary(load(RES / "degradation-echo-summary.json")),
                "opus16k": subset_summary(load(RES / "degradation-opus16k-summary.json")),
                "paired_comparisons": [artifact(RES / "compare-degradation-clip-vs-clean.json"), artifact(RES / "compare-degradation-echo-vs-clean.json"), artifact(RES / "compare-degradation-opus16k-vs-clean.json")]
            }
        },
        "reference_ru_asr": {
            "status": "completed for controlled tempo corpus",
            "engine": "vosk-model-small-ru-0.22",
            "license": "Apache 2.0 per upstream model table",
            "model_zip_sha256": "961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4",
            "summary": load(FORENSIC / "vosk-tempo-summary.json"),
            "artifacts": [artifact(FORENSIC / "vosk-tempo-results.jsonl"), artifact(FORENSIC / "vosk-tempo-summary.json")],
            "caveat": "Vosk outputs lowercase words and often spells numbers as words while references/Tiny may use digits; the published comparison therefore uses identical lexical normalization but is not a semantic inverse-text-normalization benchmark."
        },
        "isolated_variant_comparisons": {
            "beam1_vs_beam4": load(RES / "compare-beam1-vs-beam4.json"),
            "beam8_vs_beam4": load(RES / "compare-beam8-vs-beam4.json"),
            "fixed_vad008_004_vs_baseline": load(RES / "compare-edge-vad08-file.json"),
            "dynamic_vad_vs_baseline": load(RES / "compare-edge-vaddynamic-file.json"),
            "bounded_gain_vs_off": load(RES / "compare-edge-gain-file.json"),
            "hotword_score3_vs_control": load(RES / "compare-edge-hotword-score3.json"),
            "note": "These are isolated preprocessing/decoder/runtime-context comparisons on existing corpora; model weights were not changed."
        },
        "runtime": {
            "load": runtime,
            "hotspots": perf,
            "long_file_summaries": [artifact(RES / "long30-summary.json"), artifact(RES / "long60-two-pass-summary.json")],
            "thirty_minute_realtime_injected_soak": [artifact(RES / "desktop-soak-realtime3-final.json"), artifact(RES / "desktop-soak-realtime3-panel-final.json")]
        },
        "coverage_matrix": {
            "normal_public_russian_speech": {"status": "covered", "evidence": "FLEURS validation ru subset inside 1075-row benchmark"},
            "fast_controlled_tempo": {"status": "covered synthetic only", "evidence": "tempo-file and robustness fast115/fast135/fast160"},
            "slow_controlled_tempo": {"status": "covered synthetic only", "evidence": "tempo-file slow85/slow70"},
            "quiet": {"status": "covered synthetic only", "evidence": "robustness quiet24/quiet48; not whisper"},
            "human_whisper": {"status": "BLOCKED", "reason": "no licensed/consented human whisper corpus available; gain-reduced speech must not be relabelled whisper"},
            "accented_russian": {"status": "BLOCKED", "reason": "no locally available licensed corpus with accent labels; FLEURS rows do not provide reliable accent labels"},
            "code_switch": {"status": "covered synthetic", "evidence": "robustness code-switch bucket plus tokenizer probes"},
            "jargon_names_digits": {"status": "covered synthetic/natural mixed", "evidence": "robustness proper-name/digit buckets and FLEURS digit metrics"},
            "noise": {"status": "covered synthetic approximate", "evidence": "robustness noise15/noise25 additive white noise; levels not calibrated human/environmental SNR"},
            "silence_non_speech": {"status": "covered digital controls", "evidence": "30 s silence/white-noise rows and stress tests"},
            "clipping_echo_codec": {"status": "covered controlled degradations", "evidence": "degradation clean/clip/echo/opus16k paired rows"},
            "long_stream": {"status": "partially covered", "evidence": "30/60 min file benchmarks and 30 min realtime injected soak; no real microphone"},
            "mic_dropout_hot_unplug": {"status": "mock only", "evidence": "bridge stress/mock capture contract; hardware is BLOCKED on this VM"},
            "resampling": {"status": "covered synthetic plus unit tests", "evidence": "rate8k/rate24k/rate441stereo corpus rows and resampler tests"},
            "partial_final_boundaries": {"status": "covered injected only", "evidence": "robustness-live replace/partial metrics; not genuine microphone latency"},
            "confidence": {"status": "BLOCKED", "reason": "Token.logp exists inside upstream model but current bridge JSON does not expose it; changing protocol is application code and was not authorized in this audit"},
            "cold_warm_memory": {"status": "covered coarse Linux VM evidence", "evidence": "runtime-profile.json; cold is best-effort page-cache eviction, not cold boot"}
        }
    }
    OUT.write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    print(json.dumps({"ok": True, "out": str(OUT), "coverage": len(evidence["coverage_matrix"])}, indent=2))


if __name__ == "__main__":
    main()
