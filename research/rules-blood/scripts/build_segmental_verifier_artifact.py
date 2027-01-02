#!/usr/bin/env python3
"""Build the validation-frozen teacher-guided segmental verifier artifact.

Offline research-only generation: uses pinned instrumented TinyASR forced-alignment
traces and licensed exact-speaker train rows to derive context-dependent phone units,
then merges those explicit units into a Pure Blood rules artifact. The output runtime
contains no weights, neural graph, ONNX, teacher call, or hidden ML runtime.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_teacher_rules as B
import build_msw_teacher_rules as TM

K = 8

def resample(x, n=K):
    if len(x) == 0:
        return np.zeros((n, x.shape[1] if x.ndim == 2 else 15))
    if len(x) == 1:
        return np.repeat(x, n, axis=0)
    pos = np.linspace(0, len(x) - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(x) - 1)
    frac = pos - lo
    return x[lo] * (1 - frac[:, None]) + x[hi] * frac[:, None]

def extract_segmental(manifest_path, pron_path, trace_dir):
    B.uv_detail = TM.uv_detail_loose_energy
    rows = [json.loads(x) for x in open(manifest_path)]
    pron = json.load(open(pron_path))
    train = [x for x in rows if x['split'] == 'train']
    units, lex, used, missing = B.extract_segments(
        train, trace_dir, offset=-22, method='activation-center-flux',
        delta_mode='segment', unit_context='tri', normalize_mode='uv',
        feature_mode='cep-energy', unit_space='phones', pron=pron)
    keys = sorted(units)
    keyi = {k: i for i, k in enumerate(keys)}
    protos, dmeans, dstds, counts = [], [], [], []
    for key in keys:
        xs = units[key]
        protos.append(np.mean(np.stack([resample(z['frames']) for z in xs]), axis=0))
        lens = np.array([len(z['frames']) for z in xs], float)
        dmeans.append(float(lens.mean()))
        dstds.append(float(lens.std() + 1.0))
        counts.append(len(xs))
    labelseq = {}
    for lab, x in sorted(lex.items()):
        base = [p.casefold() for p in x['unit_names']]
        kk = [(base[i - 1] if i else '<w>') + '|' + base[i] + '|' +
              (base[i + 1] if i + 1 < len(base) else '</w>') for i in range(len(base))]
        if all(k in keyi for k in kk):
            labelseq[lab] = [keyi[k] for k in kk]
    meta = {
        'method': 'activation-center-flux', 'offset': -22, 'unit_context': 'tri',
        'feature_mode': 'cep-energy', 'canonical_frames': K,
        'train_rows': len(train), 'used_rows': len(used), 'missing_rows': len(missing),
        'unit_counts': counts, 'unit_keys': keys,
    }
    return keys, protos, dmeans, dstds, labelseq, meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='causal speech-only base artifact')
    ap.add_argument('--hybrid', required=True, help='validated teacher-composite hybrid artifact')
    ap.add_argument('--manifest', default=str(ROOT / 'data/msw-ru-distinct50-d3-train80-manifest.jsonl'))
    ap.add_argument('--pron', default=str(ROOT / 'data/ru-mfa-pronunciation-msw100.json'))
    ap.add_argument('--traces', required=True, help='offline teacher trace directory')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    keys, protos, dm, ds, labelseq, meta = extract_segmental(a.manifest, a.pron, a.traces)
    base = json.load(open(a.base))
    hy = json.load(open(a.hybrid))
    # Strict duration bounds were already validation-selected for the causal artifact. Make
    # compensation impossible so fragmentary continuous-speech VAD chunks cannot be stretched
    # into long commands merely because their DTW margin is strong.
    base['min_duration_ratio'] = 0.6
    base['max_duration_ratio'] = 1.7
    base['duration_compensation_min_ratio'] = 1e100
    base['duration_compensation_margin'] = 1e100
    base['duration_compensation_distance'] = -1e100
    # Teacher-composite whole-word templates remain explicit DBA prototypes extracted offline;
    # they are not a teacher runtime.
    for k in ['teacher_templates','hybrid_teacher_weight','teacher_dtw_band','hybrid_fixed_normalization',
              'hybrid_fixed_speech_mean','hybrid_fixed_speech_scale','hybrid_fixed_teacher_mean',
              'hybrid_fixed_teacher_scale','hybrid_teacher_topk','hybrid_teacher_fill_z',
              'partial_interval_ms','stable_partial_enabled','stable_repeat_margin','stable_single_margin',
              'stable_min_completion','stable_max_distance','partial_speech_only']:
        if k in hy:
            base[k] = hy[k]
    # Stable output is endpoint-generated in this design, so expensive hybrid partial rescoring
    # cannot affect stable/final decisions. Keep partials as cheap speech-only hypotheses;
    # validation showed byte-identical stable/final event streams with lower CPU.
    base['partial_speech_only'] = True
    labels = [x['id'] for x in base['labels']]
    missing = [x for x in labels if x not in labelseq]
    if missing:
        raise SystemExit('missing segmental pronunciations: ' + ','.join(missing))
    base['segmental_units'] = [
        {'frames': np.round(protos[i], 6).tolist(), 'duration_mean': dm[i], 'duration_std': ds[i]}
        for i in range(len(keys))]
    base['segmental_lexicon'] = [[int(v) for v in labelseq[lab]] for lab in labels]
    base['segmental_duration_weight'] = 0.3
    base['segmental_duration_deviation'] = 2.0
    # Validation-frozen acceptance rules. These are explicit linear evidence thresholds, not a
    # neural network. Feature order: segmental score, speech DTW distance, speech DTW margin,
    # input/template duration ratio, causal voice activity in prior 2 s, input frames, template
    # frames, teacher-composite distance, teacher-composite margin, teacher/speech agreement.
    base['accept_feature_mean'] = [0.8912977704861635,2.586803072749071,0.2581167174909869,1.0567499388724981,0.3118837247780881,34.01593959731544,28.92281879194631,-2.4154547949126024,0.5478217920763832,0.5151006711409396]
    base['accept_feature_scale'] = [0.5992638794275599,0.7497538590558457,0.2921955949946055,0.8123649477656563,0.31603946789915416,36.219927321724214,7.6729991231815475,0.5358627169258943,0.538321578543295,0.4997719177095631]
    base['accept_linear_coef'] = [-1.6280033836173387,-0.26699237559318445,1.836628640578199,1.0015577049001043,-4.367296608158637,-1.287652321501694,0.05791622018388266,-0.34742221542700596,0.6479036593732087,0.5710580314751172]
    base['accept_linear_intercept'] = -4.283277522543903
    base['accept_linear_threshold_logit'] = 0.13621020483454901
    base['stable_accept_feature_mean'] = [0.4770588137365704,2.2193353141468646,0.43151550770258884,0.976203665054344,0.20282469575697404,29.342905405405407,29.62331081081081]
    base['stable_accept_feature_scale'] = [0.18253422158711624,0.53375714433682,0.30984472024191284,0.20046623815919426,0.29916475401152964,11.181200302618148,7.251397618177485]
    base['stable_accept_linear_coef'] = [-0.974372716382012,-0.33792507127323734,2.7192132633835,0.4402224167101219,-3.770311908766714,-0.5006166044788561,-0.4197149585725825]
    base['stable_accept_linear_intercept'] = 0.40916825014212443
    base['stable_accept_linear_threshold_logit'] = 0.8
    base['context_activity_window_ms'] = 4000
    base['context_activity_max'] = 0.02
    base.setdefault('provenance', {})['segmental_verifier'] = meta
    base['provenance']['acceptance_rules'] = 'validation-only explicit linear evidence thresholds; continuous FLEURS validation used for OOV calibration; heldout locked and never used for fitting'
    base['provenance']['runtime_constraint'] = 'Pure Blood symbolic runtime; no neural weights/graph/ONNX/teacher/ML/network inference'
    with open(a.out, 'w') as f:
        json.dump(base, f, separators=(',', ':'), ensure_ascii=False)
    print(json.dumps({'out': a.out, 'units': len(keys), 'labels': len(labels), 'train_rows': meta['train_rows'], 'used_rows': meta['used_rows']}, ensure_ascii=False))

if __name__ == '__main__':
    main()
