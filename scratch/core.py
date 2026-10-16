import torch as th, numpy as np
from az.model import load, logits, noisy, W
th.set_grad_enabled(False); dev='cuda'
g=th.Generator(device=dev).manual_seed(13); N=2**21
x=th.randn(1,N,10,generator=g,device=dev,dtype=th.float64)
q=x[0].argsort(-1)[:,-2]
core=[2,4,7,6,1,8]; sat=[i for i in range(16) if i not in core]
for name in ['example','s0','s1','s2','s3','s4']:
    w=load(name)
    full=logits([w],x)[0]; okf=full.argmax(-1)==q
    Wi,Wh,Wo=[a.copy() for a in w]
    # (a) cut satellite -> core feedback
    Wh_a=Wh.copy(); Wh_a[np.ix_(core,sat)]=0
    la=logits([W(Wi,Wh_a,Wo)],x)[0]; oka=la.argmax(-1)==q
    # (b) also drop satellite readout
    Wo_b=Wo.copy(); Wo_b[:,sat]=0
    lb=logits([W(Wi,Wh_a,Wo_b)],x)[0]; okb=lb.argmax(-1)==q
    # (c) only drop satellite readout (keep feedback)
    lc=logits([W(Wi,Wh,Wo_b)],x)[0]; okc=lc.argmax(-1)==q
    f=lambda o:o.double().mean().item()
    print(f'{name}: full {f(okf):.4f} | no sat->core {f(oka):.4f} (agree {f(oka==okf):.4f}) | core only {f(okb):.4f} (agree {f(okb==okf):.4f}) | no sat readout {f(okc):.4f}')
