import torch as th, numpy as np
from az.model import load, correct, logits
th.set_grad_enabled(False); dev='cuda'
g=th.Generator(device=dev).manual_seed(9); N=2**21
x=th.randn(1,N,10,generator=g,device=dev,dtype=th.float64)
for name in ['example','s0','s2']:
    w=load(name)
    full=correct([w],x)[0]
    srt=x[0].argsort(-1,descending=True)
    rank=srt.argsort(-1)  # rank of each position (0=max)
    print(name,'full acc %.4f'%full.double().mean().item())
    for k in [2,3,4,5,6,8]:
        for mode in ['zero','neg']:
            xx=x[0].clone()
            mask=rank>=k
            if mode=='zero': xx[mask]=0.0
            else: xx[mask]=xx[mask]-10.0   # push far below (keeps order)
            l=logits([w],xx[None])[0]
            ok=(l.argmax(-1)==srt[:,1])
            print(f'   top-{k} keep, others {mode}: acc {ok.double().mean().item():.4f}  agree-with-full-correctness {(ok==full).double().mean().item():.4f}')
