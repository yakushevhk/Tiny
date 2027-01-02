"""Deterministic DSP shared by offline extraction/evaluation and mirrored in Pure Blood.

This is not TinyASR's frontend. It is an explicit rule-runtime frontend:
16 kHz mono, pre-emphasis, 25 ms frames/10 ms hop, 512-point FFT, 26 triangular
mel filters, log energies, DCT-II cepstrum, per-utterance cepstral mean normalization.
"""
import numpy as np

SR=16000
FRAME_LEN=400
HOP=160
FFT_LEN=512
BANDS=26
CEP=13
PREEMPH=0.97

def hamming(n):
    return 0.54-0.46*np.cos(2*np.pi*np.arange(n)/(n-1))
HAM=hamming(FRAME_LEN)

def melhz(f): return 2595.0*np.log10(1.0+f/700.0)
def hzmel(m): return 700.0*(10.0**(m/2595.0)-1.0)

def mel_filterbank():
    freqs=np.arange(FFT_LEN//2+1)*SR/FFT_LEN
    lo,hi=20.0,8000.0
    ms=np.linspace(melhz(lo),melhz(hi),BANDS+2)
    cfs=hzmel(ms)
    fb=np.zeros((BANDS,FFT_LEN//2+1),dtype=np.float64)
    for b in range(BANDS):
        l,c,r=cfs[b],cfs[b+1],cfs[b+2]
        for i,f in enumerate(freqs):
            if l<f<=c: fb[b,i]=(f-l)/(c-l)
            elif c<f<r: fb[b,i]=(r-f)/(r-c)
    return fb
MEL=mel_filterbank()

def dct_matrix(n=BANDS,ncoeff=CEP):
    ii=np.arange(n)
    return np.cos(np.pi/n*(ii[None,:]+0.5)*np.arange(ncoeff)[:,None])
DCT=dct_matrix()

def dct2(x,ncoeff=CEP):
    return DCT[:ncoeff]@x

def frames_from_pcm(x):
    x=np.asarray(x,dtype=np.float64)
    if len(x)<FRAME_LEN:return np.zeros((0,CEP+2))
    y=np.empty_like(x);y[0]=x[0];y[1:]=x[1:]-PREEMPH*x[:-1]
    nfr=1+(len(x)-FRAME_LEN)//HOP
    idx=np.arange(nfr)[:,None]*HOP+np.arange(FRAME_LEN)[None,:]
    fy=y[idx];raw=x[idx]
    zc=np.mean(raw[:,1:]*raw[:,:-1]<0.0,axis=1)
    ms=np.mean(raw*raw,axis=1)+1e-15
    spec=np.abs(np.fft.rfft(fy*HAM[None,:],FFT_LEN,axis=1))**2
    le=np.log(np.maximum(spec@MEL.T,1e-12))
    cep=le@DCT.T
    return np.concatenate([cep,np.log(ms)[:,None],zc[:,None]],axis=1).astype(np.float64)

def frames_mel_from_pcm(x):
    """26-dim log-mel energies + log energy + zero-crossing rate, same framing as frames_from_pcm."""
    x=np.asarray(x,dtype=np.float64)
    if len(x)<FRAME_LEN:return np.zeros((0,BANDS+2))
    y=np.empty_like(x);y[0]=x[0];y[1:]=x[1:]-PREEMPH*x[:-1]
    nfr=1+(len(x)-FRAME_LEN)//HOP
    idx=np.arange(nfr)[:,None]*HOP+np.arange(FRAME_LEN)[None,:]
    fy=y[idx];raw=x[idx]
    zc=np.mean(raw[:,1:]*raw[:,:-1]<0.0,axis=1)
    ms=np.mean(raw*raw,axis=1)+1e-15
    spec=np.abs(np.fft.rfft(fy*HAM[None,:],FFT_LEN,axis=1))**2
    le=np.log(np.maximum(spec@MEL.T,1e-12))
    return np.concatenate([le,np.log(ms)[:,None],zc[:,None]],axis=1).astype(np.float64)

def speech_segment(feat,rel=0.08,pad=3,min_frames=4):
    if len(feat)==0:return feat,0,0
    e=feat[:,CEP]
    mx=float(e.max());thr=mx+np.log(rel) # log energy threshold rel*max
    ids=np.where(e>=thr)[0]
    if len(ids)==0:return feat,0,len(feat)
    a=max(0,int(ids[0])-pad);b=min(len(feat),int(ids[-1])+pad+1)
    if b-a<min_frames:
        c=(a+b)//2;a=max(0,c-min_frames//2);b=min(len(feat),a+min_frames)
    return feat[a:b],a,b

def cmvn(feat):
    z=feat.copy()
    mu=z[:,:CEP].mean(axis=0);z[:,:CEP]-=mu
    return z

def extract(x,trim=True,normalize=True):
    f=frames_from_pcm(x)
    if trim:f,_,_=speech_segment(f)
    if normalize:f=cmvn(f)
    return f

def resample_rows(x,n=32):
    if len(x)==0:return np.zeros((n,x.shape[1] if x.ndim==2 else CEP+2))
    if len(x)==1:return np.repeat(x,n,axis=0)
    pos=np.linspace(0,len(x)-1,n)
    lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(x)-1);frac=pos-lo
    return x[lo]*(1-frac[:,None])+x[hi]*frac[:,None]

def compact_feat(feat,nframes=32):
    return resample_rows(feat[:,:CEP],nframes)

def aggregate_features(feat):
    c=feat[:,:CEP]
    if len(c)==0:return np.zeros(1+1+CEP*4)
    return np.concatenate([[len(c),float(np.exp(feat[:,CEP].max())) if len(feat) else 0.0],c.mean(0),c.std(0),c.min(0),c.max(0)])
