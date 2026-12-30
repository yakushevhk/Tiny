#!/usr/bin/env python3
"""Build a tensor->operation->purpose->symbolic-extractability map and concrete weight-derived rules.

Audit/offline extraction only. It reads the pinned TZF3 artifact and never changes model weights.
"""
import csv,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
REV=ROOT/'research/tinyasr-reverse/scripts'
sys.path.insert(0,str(REV))
from tzf import Tzf
OUT=ROOT/'research/rules-blood/inventory'
SRC='vendor/tinyasr/src/model.rs'

def load_rows():
    return list(csv.DictReader(open(ROOT/'research/model-forensics/inventory/tzf-tensors.csv')))

def classify(name):
    source='vendor/tinyasr/src/model.rs:1490-1795'
    operation='parameter load/storage'
    purpose='model parameter'
    extract='limited: exact coefficient values can be inspected, but symbolic meaning depends on hidden activations'
    class_='hidden_affine'
    if name.startswith('encoder_embed.conv.'):
        operation='3x3 time-frequency convolution in frontend embed stack'
        purpose='local acoustic time-frequency feature extraction before ConvNeXt frontend'
        extract='partially extractable as explicit FIR-like kernels; coefficients are exact, semantic class is not intrinsic'
        class_='acoustic_kernel'; source='vendor/tinyasr/src/model.rs:1611-1615,2600-2672'
    elif 'convnext.depthwise_conv' in name:
        operation='7x7 depthwise temporal convolution in ConvNeXt frontend'
        purpose='temporal smoothing/context in frontend'
        extract='partially extractable as explicit temporal kernels; input channels are learned latent features'
        class_='acoustic_kernel'; source='vendor/tinyasr/src/model.rs:1615-1617,2600-2672'
    elif 'convnext.pointwise' in name or name=='encoder_embed.out.weight' or name=='encoder_embed.out.bias':
        operation='pointwise affine projection in frontend'
        purpose='channel mixing/projection to encoder width'
        extract='exact affine coefficients, but hidden-channel semantics are not symbolic'
        class_='hidden_affine'; source='vendor/tinyasr/src/model.rs:1595-1620'
    elif 'out_norm' in name or '.norm.' in name:
        operation='BiasNorm scale/bias normalization'
        purpose='per-channel normalization and bias'
        extract='exact scalar channel gains/biases; not decision rules by themselves'
        class_='normalization'; source='vendor/tinyasr/src/model.rs:1572,1620'
    elif '.feed_forward' in name:
        operation='two affine transforms around SwiGLU nonlinear feed-forward block'
        purpose='encoder feature transformation/channel mixing'
        extract='low: exact affine pieces exist, but nonlinear hidden mixture is a dense neural layer, not interpretable rules'
        class_='neural_hidden'; source='vendor/tinyasr/src/model.rs:1518-1523,1560-1562'
    elif '.self_attn_weights.' in name:
        operation='attention query/key/value positional weight projection'
        purpose='content+position attention score construction'
        extract='low: exact projections can be inspected, but attention posterior is input-dependent and non-symbolic'
        class_='neural_hidden'; source='vendor/tinyasr/src/model.rs:1543-1556'
    elif '.self_attn' in name:
        operation='attention input/output affine projection'
        purpose='attention sublayer feature projection'
        extract='low: exact affine coefficients only; no standalone symbolic decision boundary'
        class_='neural_hidden'; source='vendor/tinyasr/src/model.rs:1543-1550,1568-1569'
    elif '.nonlin_attention.' in name:
        operation='nonlinear attention input/output affine projection'
        purpose='input-dependent nonlinear attention/gating'
        extract='low: dense input-dependent neural computation, not a static symbolic rule set'
        class_='neural_hidden'; source='vendor/tinyasr/src/model.rs:1563-1567'
    elif '.conv_module' in name:
        operation='pointwise input projection, causal/chunkwise depthwise convolution, output projection'
        purpose='local temporal modeling inside Zipformer layer'
        extract='partially extractable exact temporal kernels, but channels are learned latent states'
        class_='latent_temporal_kernel'; source='vendor/tinyasr/src/model.rs:1524-1541,1570-1571'
    elif 'bypass' in name:
        operation='residual/bypass interpolation scale'
        purpose='learned convex-ish combination of layer input and transformed output'
        extract='high as numeric per-channel coefficients; useful for ranking/pruning, not language-level rules'
        class_='numeric_scalar_rule'; source='vendor/tinyasr/src/model.rs:919-925,1573-1574,1587'
    elif '.downsample.bias' in name or name=='encoder.downsample_output.bias':
        operation='softmax-weighted temporal downsampling/combination bias'
        purpose='fixed learned mixture over adjacent frames'
        extract='high: exact mixture probabilities can be exported as explicit numeric combination rules'
        class_='numeric_scalar_rule'; source='vendor/tinyasr/src/model.rs:1584-1593'
    elif name=='lang_embed.weight':
        operation='language embedding added to frontend rows'
        purpose='en/ru/uk language conditioning'
        extract='exact numeric vector; only meaningful relative to encoder hidden input'
        class_='conditioning_vector'; source='vendor/tinyasr/src/model.rs:1624-1631,2684-2686'
    elif name=='decoder.embedding.weight':
        operation='token embedding lookup'
        purpose='subword history representation for stateless/hybrid decoder'
        extract='medium: exact token vectors support nearest-neighbor/prototype analysis, but not acoustic rules alone'
        class_='token_prototype'; source='vendor/tinyasr/src/model.rs:1632-1645'
    elif name.startswith('decoder.conv'):
        operation='grouped/depthwise convolution over token embedding history plus affine refinement'
        purpose='context-2 stateless decoder feature construction'
        extract='medium: exact finite-context affine/convolution coefficients; input is token identity, so auditable'
        class_='symbolic_token_kernel'; source='vendor/tinyasr/src/model.rs:1656-1687,2014-2103'
    elif name.startswith('decoder.lstm') or name=='decoder.lstm_proj.weight':
        operation='single-layer LSTM recurrent correction and projection'
        purpose='hybrid decoder correction over token history'
        extract='low for exact symbolic extraction: recurrent nonlinear state; scalar gate is exactly extractable'
        class_='recurrent_hidden'; source='vendor/tinyasr/src/model.rs:1754-1768,1867-1977'
    elif name=='decoder.lstm_gate_m.g':
        operation='scalar gate multiplying LSTM correction'
        purpose='interpolates stateless decoder output and recurrent correction'
        extract='high: exact scalar interpolation rule'
        class_='numeric_scalar_rule'; source='vendor/tinyasr/src/model.rs:1754-1768,1867-1875'
    elif name.startswith('joiner.encoder_proj') or name.startswith('joiner.decoder_proj'):
        operation='affine projection of encoder/decoder features into joiner hidden width'
        purpose='construct additive transducer joiner input before tanh'
        extract='exact affine coefficients, but input activations remain neural hidden states'
        class_='hidden_affine'; source='vendor/tinyasr/src/model.rs:1700,1749,2104-2129'
    elif name.startswith('joiner.output_linear'):
        operation='final affine token logits from tanh joiner hidden vector'
        purpose='token/blank scoring'
        extract='high for exact margin algebra: pairwise token inequalities are linear in bounded tanh hidden state, though hidden state itself is neural'
        class_='exact_margin_rule'; source='vendor/tinyasr/src/model.rs:1702-1749,2104-2360'
    elif name.startswith('joiner.duration_linear'):
        operation='affine TDT duration logits from joiner hidden vector'
        purpose='predicts duration 0..4 output frames per emitted token/blank'
        extract='high for exact duration margin algebra; same hidden-state caveat as token margins'
        class_='exact_margin_rule'; source='vendor/tinyasr/src/model.rs:1750-1753,2257-2360'
    elif name.startswith('eou_head'):
        operation='end-of-turn attention/MLP head over final encoder frames plus decoder state'
        purpose='end-of-utterance probability'
        extract='low/medium: some exact affine pieces, but attention+MLP hidden behavior is neural'
        class_='neural_hidden'; source='vendor/tinyasr/src/model.rs:1142-1185,2480-2525'
    return {
        'name':name,'operation':operation,'purpose':purpose,'symbolic_extractability':extract,
        'extractability_class':class_,'source_evidence':source
    }

def qrow_scale(z,name,row):
    info=z.tensors[name]
    if not info.integer: return None
    arr=z.tensor(name)
    # Decode raw code by reversing decoded value/scale when group covers row (the joiner case).
    return arr

def margin_examples(z):
    W=z.tensor('joiner.output_linear.weight')
    B=z.tensor('joiner.output_linear.bias')
    D=z.tensor('joiner.duration_linear.weight')
    DB=z.tensor('joiner.duration_linear.bias')
    info=z.tensors['joiner.output_linear.weight']
    pairs=[(1570,1167,'vremya-vs-da'),(1109,1085,'chto-vs-na'),(1570,0,'vremya-vs-blank'),(1167,0,'da-vs-blank')]
    examples=[]
    for a,b,slug in pairs:
        delta=W[a]-W[b]; bd=float(B[a]-B[b])
        l1=np.abs(delta); order=np.argsort(-l1)
        ub=float(bd+l1.sum()); lb=float(bd-l1.sum())
        cum=np.cumsum(l1[order]); total=float(l1.sum())
        cov90=int(np.searchsorted(cum,0.9*total)+1) if total else 0
        comps=[]
        for idx in order[:12]:
            flat=int(a*W.shape[1]+idx)
            comps.append({
                'hidden_index':int(idx),'weight_delta':float(delta[idx]),
                'l1_share':float(l1[idx]/total) if total else 0.0,
                'tensor':'joiner.output_linear.weight','row_a':int(a),'row_b':int(b),'flat_index_a':flat,
                'stored_representation':'int8 code times one f32 row scale; decoded value shown',
                'raw_offset':info.raw_off,'scale_offset':info.scale_off,'group':info.group,
            })
        examples.append({
            'id':slug,'type':'pairwise_joiner_token_margin','token_a':{'id':a,'piece':z.pieces[a]},'token_b':{'id':b,'piece':z.pieces[b]},
            'exact_rule':'token_a_beats_b iff sum_i weight_delta[i] * joiner_hidden[i] + bias_delta > 0; joiner_hidden=tanh(encoder_projection+decoder_projection), so each component is in (-1,1)',
            'bias_delta':bd,'margin_bound_if_hidden_in_unit_box':[lb,ub],
            'always_decisive_under_unit_box': bool(lb>0 or ub<0),
            'l1_mass':total,'coefficients_for_90pct_l1_mass':cov90,'residual_l1_after_top12':float(total-l1[order[:12]].sum()),
            'top_components':comps,
            'provenance':{'tensor':'joiner.output_linear.weight','shape':list(W.shape),'kind':'int8','group':info.group,'raw_offset':info.raw_off,'scale_offset':info.scale_offset if hasattr(info,'scale_offset') else info.scale_off,'bias_tensor':'joiner.output_linear.bias'},
        })
    dur=[]
    for b in [1,2,3,4]:
        delta=D[0]-D[b];bd=float(DB[0]-DB[b]);l1=np.abs(delta)
        dur.append({'type':'duration0_margin','duration_a':0,'duration_b':b,'bias_delta':bd,'bound':[float(bd-l1.sum()),float(bd+l1.sum())],'l1_mass':float(l1.sum()),'top5_indices':[int(x) for x in np.argsort(-l1)[:5]],'top5_weights':[float(delta[x]) for x in np.argsort(-l1)[:5]]})
    # Token embedding neighborhoods for several Russian tokens.
    E=z.tensor('decoder.embedding.weight')
    En=E/np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-9)
    emb=[]
    for tid in [1570,1167,1109,1085,1637]:
        sims=En@En[tid]
        ids=np.argsort(-sims)
        emb.append({'token':{'id':tid,'piece':z.pieces[tid]},'nearest_ru_or_shared':[{'id':int(j),'piece':z.pieces[int(j)],'cosine':float(sims[int(j)])} for j in ids[1:8]]})
    scalars={
        'decoder_lstm_gate':float(z.tensor('decoder.lstm_gate_m.g')),
        'encoder_downsample_output_softmax':np.exp(z.tensor('encoder.downsample_output.bias')-z.tensor('encoder.downsample_output.bias').max()).tolist(),
    }
    scalars['encoder_downsample_output_softmax']=(np.array(scalars['encoder_downsample_output_softmax'])/sum(scalars['encoder_downsample_output_softmax'])).tolist()
    return {'token_margin_examples':examples,'duration_margin_examples':dur,'token_embedding_neighborhood_examples':emb,'scalar_rules':scalars}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    z=Tzf(str(ROOT/'models/en-ru-uk.tzf'))
    rows=load_rows(); mapped=[]
    for r in rows:
        x=classify(r['name']); x.update({k:r[k] for k in ['order','module','submodule','kind','dims','values','group','scale_type','stored_bytes','raw_offset','scale_offset']})
        mapped.append(x)
    (OUT/'tensor-operation-map.json').write_text(json.dumps({'artifact':'models/en-ru-uk.tzf','artifact_sha256':'78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69','source_commit':'c2e03f26442ab2e4b9e14c3919a85eede2f86d84','rows':mapped},ensure_ascii=False,indent=2))
    with open(OUT/'tensor-operation-map.csv','w',newline='') as f:
        cols=['order','name','module','submodule','kind','dims','values','group','scale_type','stored_bytes','operation','purpose','symbolic_extractability','extractability_class','source_evidence','raw_offset','scale_offset']
        w=csv.DictWriter(f,cols);w.writeheader();w.writerows(mapped)
    rules=margin_examples(z)
    rules['extraction_boundary']='These are exact algebra over stored weights where stated, but joiner_hidden/encoder activations are still produced by the neural network in the teacher. They are not standalone non-neural ASR rules.'
    (OUT/'weight-rule-examples.json').write_text(json.dumps(rules,ensure_ascii=False,indent=2))
    counts={}
    for x in mapped: counts[x['extractability_class']]=counts.get(x['extractability_class'],0)+1
    print(json.dumps({'rows':len(mapped),'classes':counts,'out':str(OUT)},ensure_ascii=False))
if __name__=='__main__':main()
