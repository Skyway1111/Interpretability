import torch as th, numpy as np
from az.model import load, logits, noisy
th.set_grad_enabled(False); dev='cuda'
g=th.Generator(device=dev).manual_seed(10); N=2**20
x=th.randn(1,N,10,generator=g,device=dev,dtype=th.float64)
srt=x[0].argsort(-1,descending=True); y=x[0].gather(1,srt)
p,q,r=srt[:,0],srt[:,1],srt[:,2]
gST=y[:,1]-y[:,2]; gMS=y[:,0]-y[:,1]
for name in ['example','s0']:
    base=load(name)
    for k,w in enumerate([base]+noisy(base,0.002,3,seed=5)):
        l=logits([w],x)[0]; pred=l.argmax(-1); ok=pred==q; err=~ok
        e=err.double().mean().item()
        fr=(pred[err]==r[err]).double().mean().item(); fp=(pred[err]==p[err]).double().mean().item()
        near=(gST<0.1)|(gMS<0.1)
        print(f'{name}{"" if k==0 else " noisy"+str(k)}: err {e:.4f}  pred=3rd {fr:.2f} pred=max {fp:.2f} other {1-fr-fp:.2f} | err rate near-tie(<0.1) {err[near].double().mean().item():.3f} far {err[~near].double().mean().item():.3f} | share of errors near-tie {near[err].double().mean().item():.2f} (near mass {near.double().mean().item():.2f})')
