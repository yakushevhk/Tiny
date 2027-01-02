#!/usr/bin/env python3
"""Build a compact machine-readable verdict from final voice-agent artifacts."""
import argparse,json,os
from pathlib import Path

def load(p): return json.loads(Path(p).read_text())
def pct(x): return round(x*100,3)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('root'); a=ap.parse_args(); root=Path(a.root)
 bs=load(root/'final-live-baseline/summary.json')['overall']; cs=load(root/'final-live-candidate/summary.json')['overall']
 pair=load(root/'final-live-paired.json'); qual=load(root/'final-live-quality-paired.json')
 br=load(root/'final-live-baseline-resources.json'); cr=load(root/'final-live-candidate-resources.json')
 def cpu(r):
  # Integrate positive per-interval CPU percentages. A child process's cumulative
  # jiffies disappear when it exits, so first/last jiffies would undercount the bridge.
  ss=r.get('samples') or []
  total=0.0
  for prev,cur in zip(ss,ss[1:]):
   dt=cur.get('wall',0)-prev.get('wall',0)
   if dt>0 and cur.get('cpu_percent',0)>0: total += cur['cpu_percent']/100.0*dt
  return total
 rows=[]
 for key,label,target in [
  ('ttfp_onset','first partial after onset s','lower'),
  ('ttfsw_onset','first strict-stable word after onset s','lower'),
  ('ttfsp_onset','eventual exact stable prefix after onset s','lower'),
  ('ttfa','final after input EOF s','lower')]:
  m=pair['metrics'][key]
  rows.append({'metric':label,'baseline_mean':m['baseline_mean'],'candidate_mean':m['candidate_mean'],'delta':m['delta_candidate_minus_baseline'],'delta_ci95':m['delta_ci95'],'baseline_p50':bs.get(key.replace('ttf','ttf')+'_p50'),'candidate_p50':cs.get(key.replace('ttf','ttf')+'_p50')})
 # Explicit percentile table uses summary keys.
 def row(name,bkey,ckey=None):
  ckey=ckey or bkey
  return {'metric':name,'baseline_p50':bs.get(bkey+'_p50'),'baseline_p95':bs.get(bkey+'_p95'),'candidate_p50':cs.get(ckey+'_p50'),'candidate_p95':cs.get(ckey+'_p95')}
 percentiles=[row('TTFP capture-start','ttfp'),row('TTFP after onset','ttfp_onset'),row('strict stable word capture-start','ttfsw'),row('strict stable word after onset','ttfsw_onset'),row('eventual exact prefix after onset','ttfsp_onset'),row('final after input EOF','ttfa')]
 q=qual['metrics']; wer=q['wer']
 cpu_b=cpu(br); cpu_c=cpu(cr)
 out={
  'rows':pair['paired_rows'],'hypotheses_identical':pair['hypotheses_identical'],
  'percentiles':percentiles,
  'paired_latency':pair['metrics'],
  'paired_quality':q,
  'cpu_seconds':{'baseline':cpu_b,'candidate':cpu_c,'delta':cpu_c-cpu_b,'ratio':cpu_c/cpu_b if cpu_b else 0},
  'rss':{'baseline_peak_kib':br.get('peak_rss_kib'),'candidate_peak_kib':cr.get('peak_rss_kib')},
  'gates':{
   'wer_mean_delta_pp':wer['delta_candidate_minus_baseline']*100,
   'wer_delta_ci95_pp':[x*100 for x in wer['delta_ci95']],
   'wer_noninferior_0_5pp_upper_ci':wer['delta_ci95'][1]<=0.005,
   'no_overflow_rows':cs.get('overflow_rows')==0 and bs.get('overflow_rows')==0,
   'candidate_ttfp_onset_target':cs.get('ttfp_onset_p95',9)<=0.25 or (bs.get('ttfp_onset_p95',0) and cs.get('ttfp_onset_p95',9)<=0.75*bs.get('ttfp_onset_p95',0)),
   'candidate_strict_stable_word_onset_target':cs.get('ttfsw_onset_p95',9)<=0.25 or (bs.get('ttfsw_onset_p95',0) and cs.get('ttfsw_onset_p95',9)<=0.75*bs.get('ttfsw_onset_p95',0)),
   'candidate_final_after_input_target':cs.get('ttfa_p95',9)<=0.2 or (bs.get('ttfa_p95',0) and cs.get('ttfa_p95',9)<=0.75*bs.get('ttfa_p95',0)),
   'cpu_at_least_20pct_lower':cpu_c<=0.8*cpu_b if cpu_b else False,
  },
  'hardware':cr.get('hardware') or br.get('hardware'),
  'interpretation_note':'strict stable word requires the final first word to survive every later non-empty partial; TTFP may show unstable/corrected hypotheses. Zeros are excluded as missing, never treated as zero latency.'
 }
 (root/'final-voice-verdict.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out['gates'],indent=2))
if __name__=='__main__': main()
