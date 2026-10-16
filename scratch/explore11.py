import torch as th, numpy as np
from az.model import load
th.set_grad_enabled(False); dev='cuda'
w=load('example'); Wi,Wh,Wo=(th.tensor(a,device=dev) for a in w)
g=th.Generator(device=dev).manual_seed(11); N=2**22
x=th.randn(N,10,generator=g,device=dev,dtype=th.float64)
h=th.zeros(N,16,dtype=th.float64,device=dev); J=th.zeros(N,16,10,dtype=th.float64,device=dev)
for t in range(10):
    z=h@Wh.T+x[:,t:t+1]*Wi; m=(z>0).double()
    J=th.einsum('ij,njk->nik',Wh,J); J[:,:,t]+=Wi; J=J*m[:,:,None]; h=z*m
JL=th.einsum('oi,nik->nok',Wo,J)
srt=x.argsort(-1,descending=True); y=x.gather(1,srt)
ar=th.arange(N,device=dev)
p,q,r,s4=srt[:,0],srt[:,1],srt[:,2],srt[:,3]
c=(JL[ar,q]-JL[ar,r]).gather(1,srt)   # margin q vs r, coefficients by rank
for k,(name,key,ng) in enumerate([('pq',p*10+q,100),('pqr',(p*10+q)*10+r,1000),('pqrs',((p*10+q)*10+r)*10+s4,10000)]):
    tot=c.var(0)
    cnt=th.zeros(ng,device=dev,dtype=th.float64).index_add_(0,key,th.ones(N,device=dev,dtype=th.float64))
    mean=th.zeros(ng,10,device=dev,dtype=th.float64).index_add_(0,key,c)/cnt.clamp(min=1)[:,None]
    within=((c-mean[key])**2).mean(0)
    print(name,'fraction of coef variance explained by config, ranks1-6:',(1-within/tot)[:6].cpu().numpy().round(3))
# margin value: fraction of margin variance explained by config-mean coefficients applied to actual y
m=(c*y).sum(1)
for name,key,ng in [('pqrs',((p*10+q)*10+r)*10+s4,10000)]:
    cnt=th.zeros(ng,device=dev,dtype=th.float64).index_add_(0,key,th.ones(N,device=dev,dtype=th.float64))
    mean=th.zeros(ng,10,device=dev,dtype=th.float64).index_add_(0,key,c)/cnt.clamp(min=1)[:,None]
    mhat=(mean[key]*y).sum(1)
    print('margin R2 with config-mean coefs:',1-((m-mhat)**2).mean().item()/m.var().item(), ' sign agreement',((m>0)==(mhat>0)).double().mean().item())
