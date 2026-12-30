"""Small numba DTW kernels used only by offline rule induction/evaluation.
They are never needed by the Pure Blood runtime artifact."""
import numpy as np
from numba import njit,prange

@njit(cache=True)
def dtw_one(a,b):
    n=len(a);m=len(b);d=a.shape[1]
    inf=1e100
    prev=np.empty(m+1);cur=np.empty(m+1)
    for j in range(m+1):prev[j]=inf
    prev[0]=0.0
    for i in range(1,n+1):
        cur[0]=inf
        for j in range(1,m+1):
            c=0.0
            for k in range(d):
                z=a[i-1,k]-b[j-1,k];c+=z*z
            best=prev[j]
            if cur[j-1]<best:best=cur[j-1]
            if prev[j-1]<best:best=prev[j-1]
            cur[j]=best+c
        for j in range(m+1):prev[j]=cur[j]
    return prev[m]/(n+m)

@njit(parallel=True,cache=True)
def dtw_matrix(test,tlens,templates,plens):
    nt=len(test);np_=len(templates)
    out=np.empty((nt,np_))
    for i in prange(nt):
        a=test[i,:tlens[i]]
        for j in range(np_):
            out[i,j]=dtw_one(a,templates[j,:plens[j]])
    return out

def pack(feats,maxlen=100):
    x=np.zeros((len(feats),maxlen,feats[0].shape[1]));l=np.zeros(len(feats),dtype=np.int64)
    for i,f in enumerate(feats):
        n=min(len(f),maxlen);l[i]=n;x[i,:n]=f[:n]
    return x,l
