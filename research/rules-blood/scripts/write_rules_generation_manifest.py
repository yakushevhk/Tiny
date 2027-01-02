#!/usr/bin/env python3
"""Write a machine-readable provenance manifest for generated rule artifacts."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def sha(p):
    p=Path(p);return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None

def main():
    files={
      'msc_manifest':ROOT/'data/msc-ru-manifest.jsonl',
      'rules_c':ROOT/'artifacts/rules-c-dtw.json',
      'rules_b':ROOT/'artifacts/rules-b-tree.json',
      'rules_c_fsm_plain':ROOT/'artifacts/rules-c-phoneme-fsm-plain.json',
      'rules_c_fsm_positioned':ROOT/'artifacts/rules-c-phoneme-fsm-positioned.json',
      'tensor_operation_map':ROOT/'inventory/tensor-operation-map.json',
      'weight_rule_examples':ROOT/'inventory/weight-rule-examples.json',
      'joiner_margin_feasibility':ROOT/'inventory/joiner-margin-feasibility.json',
      'induction_script':ROOT/'scripts/build_rule_artifacts.py',
      'weight_map_script':ROOT/'scripts/build_weight_rule_map.py',
      'joiner_analysis_script':ROOT/'scripts/analyze_joiner_rules.py',
      'phoneme_fsm_script':ROOT/'scripts/evaluate_phoneme_fsm.py',
      'msc_corpus_script':ROOT/'scripts/build_msc_corpus.py',
    }
    out={
      'format':'tiny-rules-generation-provenance-v1',
      'licenses':{
        'msc_audio':'CC-BY-4.0 metadata on rehost artur-muratov/multilingual-speech-commands-3lang-raw revision 0a1e90d8c6783dc5376ecc9089d32dd75f44ed99',
        'tinyasr_source':'Apache-2.0 upstream source used for mathematical audit only',
        'tinyasr_weights':'TelegramMessenger/TinyASR public model artifact audited locally; not embedded in rule runtime artifacts',
      },
      'inputs':{k:{'path':str(v),'sha256':sha(v),'bytes':v.stat().st_size if v.exists() else None} for k,v in files.items()},
      'runtime_rule_derivation':{
        'rules_c_dtw':'explicit speech-derived acoustic templates from licensed train split; no TinyASR tensor weights are embedded or executed',
        'rules_b_tree':'explicit sklearn-induced sparse thresholds over aggregate acoustic statistics from licensed train split; retained as negative baseline',
        'joiner_weight_rules':'exact tensor-derived inequalities are in inventory artifacts only; they require neural hidden activations and therefore are not part of Pure Blood runtime',
        'orthographic_fsm':'offline concatenative unit composition retained as negative evidence; not validated phonetic WFST and not used by the selected Pure Blood runtime',
      },
      'teacher_boundary':'TinyASR may be run only in offline research harnesses for comparison/error analysis; generated runtime artifacts do not invoke or depend on it.',
      'outputs':{k:{'path':str(files[k]),'sha256':sha(files[k]),'bytes':files[k].stat().st_size if files[k].exists() else None} for k in ['rules_c','rules_b','rules_c_fsm_plain','rules_c_fsm_positioned']},
    }
    p=ROOT/'artifacts/rules-generation-provenance.json';p.write_text(json.dumps(out,ensure_ascii=False,indent=2))
    (ROOT/'artifacts/rules-generation-provenance.json.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  rules-generation-provenance.json\n')
    print(json.dumps({'path':str(p),'sha256':sha(p)},ensure_ascii=False))
if __name__=='__main__':main()
