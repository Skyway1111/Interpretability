import torch as th, numpy as np
from az.model import load, logits
th.set_grad_enabled(False); dev='cuda'
g=th.Generator(device=dev).manual_seed(12); N=2**22
x=th.randn(1,N,10,generator=g,device=dev,dtype=th.float64)
w=load('example'); L=logits([w],x)[0]; x=x[0]
srt=x.argsort(-1,descending=True); y=x.gather(1,srt); p,q=srt[:,0],srt[:,1]
M,S=y[:,0:1],y[:,1:2]
relu=th.relu
def fit(F,key,ng,name):
    Lc=L-L.mean(1,keepdim=True); res=0; tot=0; ok=0
    for c in range(ng):
        m=key==c
        if m.sum()<4*F.shape[1]: continue
        A=F[m]; B=Lc[m]; sol=th.linalg.lstsq(A,B).solution; pr=A@sol
        res+=((B-pr)**2).sum().item(); tot+=((B-B.mean(0))**2).sum().item(); ok+=(pr.argmax(-1)==q[m]).sum().item()
    print(f'{name}: R2 {1-res/tot:.4f}  surrogate acc {ok/N:.4f}')
key=p*10+q
fit(th.cat([x],1),key,100,'x')
fit(th.cat([x,M,S],1),key,100,'x,M,S')
fit(th.cat([x,relu(x),M,S,relu(M),relu(S)],1),key,100,'x,relu x,M,S,relu')
fit(th.cat([x,relu(x),relu(M-x),relu(S-x),M,S],1),key,100,'x,relu x,relu(M-x),relu(S-x),M,S')
print('true acc',(L.argmax(-1)==q).double().mean().item())
