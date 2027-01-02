#!/usr/bin/env python3
"""Offline TinyASR joiner-rule extraction for the symbolic R&D prototype.

The exact emitted-token comparison is linear in joiner hidden h=tanh(encoder_projection+
decoder_projection): token a beats token b iff (W[a]-W[b])·h + (bias[a]-bias[b]) >= 0.
This script verifies tensor shapes and can write a local compressed extraction artifact.
Weight-derived matrices are not written into the public repository; the committed output
is shape/count/hash/statistical evidence only.
"""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tinyasr-reverse/scripts'))
import numpy as np
from tzf import Tzf

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--out',required=True); ap.add_argument('--full-out',default='/tmp/tinyasr-joiner-rules-local.npz'); a=ap.parse_args()
 z=Tzf(a.model)
 w=z.tensor('joiner.output_linear.weight').astype(np.float32)
 b=z.tensor('joiner.output_linear.bias').astype(np.float32)
 pieces=z.pieces
 if w.shape!=(3104,512) or b.shape!=(3104,): raise SystemExit(f'unexpected joiner shape weight={w.shape} bias={b.shape}')
 shared=int(z.cfg.get('shared',32)); size=int(z.cfg.get('lang_size',1024))
 # TZF3 en-ru-uk order and ranges established by model-forensics. Russian output is
 # shared + English block + Russian block when first_block_all default semantics apply.
 ids=list(range(0,shared+size))+list(range(shared+size,shared+2*size))
 # Correct explicit construction for clarity: 0..1055 plus 1056..2079.
 ids=list(range(0,shared+size))+list(range(shared+size,shared+2*size))
 assert ids[0]==0 and len(ids)==2080 and max(ids)==2079
 wr=w[ids]; br=b[ids]
 # Store per-row rules compactly. Pairwise differences are derived mechanically and
 # exactly as needed; storing every pair would be millions of rows and is unnecessary.
 np.savez_compressed(a.full_out,weight_rows=wr,bias_rows=br,ids=np.array(ids,dtype=np.uint16),pieces=np.array([pieces[i] for i in ids],dtype=object))
 row_norm=np.linalg.norm(wr,axis=1)
 out={
  'model':str(Path(a.model).resolve()),'model_sha256':sha(a.model),'tensor':'joiner.output_linear.weight/bias','global_shape':list(w.shape),'dtype_after_extraction':'float32 decoded from int8 group512 rows plus f32 scales/bias','language':'ru','language_rows':len(ids),'id_ranges_used':[[0,shared+size-1],[shared+size,shared+2*size-1]],'rule_form':'token a beats token b iff dot(weight[a]-weight[b], h) + bias[a]-bias[b] >= 0, where h=tanh(encoder_projection+decoder_projection)','argmax_rule_count_if_materialized_pairwise':int(len(ids)*(len(ids)-1)),'local_full_artifact':str(Path(a.full_out).resolve()),'local_full_artifact_sha256':sha(a.full_out),'not_committed':'weight-derived matrices stay local and are not redistributed in the public repository','row_stats':{'weight_min':float(wr.min()),'weight_max':float(wr.max()),'weight_mean_abs':float(np.abs(wr).mean()),'bias_min':float(br.min()),'bias_max':float(br.max()),'row_l2_p50':float(np.percentile(row_norm,50)),'row_l2_p95':float(np.percentile(row_norm,95))},'decoder_embedding':{'tensor':'decoder embedding inventory only','shape':list(z.tensors['decoder.embedding.weight'].dims) if 'decoder.embedding.weight' in z.tensors else 'name not present; inspect tensor inventory'},'symbolic_runtime_warning':'these inequalities are exact for joiner argmax only after the neural encoder/decoder hidden vector exists; they are not by themselves a non-neural recognizer'
 }
 Path(a.out).parent.mkdir(parents=True,exist_ok=True); Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'rows':len(ids),'pairwise_rules':out['argmax_rule_count_if_materialized_pairwise'],'artifact_sha256':out['local_full_artifact_sha256']},indent=2))
if __name__=='__main__': main()
