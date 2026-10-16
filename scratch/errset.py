import torch as th, numpy as np
from az.model import load, correct, noisy
th.set_grad_enabled(False); dev='cuda'
g=th.Generator(device=dev).manual_seed(14); N=2**22
x=th.randn(1,N,10,generator=g,device=dev,dtype=th.float64)
srt=x[0].argsort(-1,descending=True); y=x[0].gather(1,srt)
p,q,r=srt[:,0],srt[:,1],srt[:,2]
sc=y[:,:3].abs().mean(1)+1e-9
gST=((y[:,1]-y[:,2])/sc).clamp(max=2); gMS=((y[:,0]-y[:,1])/sc).clamp(max=2)
npos=(y>0).sum(1).clamp(max=3)
def binid(v,edges): return th.bucketize(v.contiguous(),th.tensor(edges,device=dev,dtype=th.float64))
bST=binid(gST,[.02,.05,.1,.2,.4,.8]); bMS=binid(gMS,[.02,.05,.1,.2,.4,.8])
keys={'none':th.zeros_like(p),
      'gaps':bST*7+bMS,
      'gaps+npos':(bST*7+bMS)*4+npos,
      'pq':p*10+q,
      'gaps+pq':(bST*7+bMS)*100+p*10+q,
      'gaps+pqr':((bST*7+bMS)*100+p*10+q)*10+r,
      'gaps+pqr+npos':(((bST*7+bMS)*100+p*10+q)*10+r)*4+npos}
for name in ['example','s0']:
    for k,w in enumerate([load(name)]+noisy(load(name),0.002,1,seed=3)):
        err=(~correct([w],x)[0]).double()
        base=err.var().item()
        out=[]
        for kn,key in keys.items():
            u,inv=th.unique(key,return_inverse=True)
            s=th.zeros(len(u),device=dev,dtype=th.float64).index_add_(0,inv,err); c=th.zeros(len(u),device=dev,dtype=th.float64).index_add_(0,inv,th.ones_like(err))
            pr=(s/c)[inv]; out.append(f'{kn} {1-((err-pr)**2).mean().item()/base:.3f}')
        print(f'{name}{" noisy" if k else ""} err={err.mean().item():.3f} | fraction of error variance explained by: '+' | '.join(out))
