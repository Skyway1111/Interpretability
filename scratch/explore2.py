import torch as th, numpy as np
th.set_grad_enabled(False); dev='cuda'
sd=th.load('_ext/models/one_layer_16_hidden_94_acc_2nd_argmax.pth',weights_only=True,map_location='cpu')
Wi=sd['rnn.weight_ih_l0'][:,0].double().to(dev); Wh=sd['rnn.weight_hh_l0'].double().to(dev); Wo=sd['linear.weight'].double().to(dev)
def run(x):
    h=th.zeros(x.shape[0],16,dtype=x.dtype,device=dev)
    for t in range(10): h=th.relu(h@Wh.T+x[:,t:t+1]*Wi)
    return h@Wo.T, h
g=th.Generator(device=dev).manual_seed(2)
N=2**23
x=th.randn(N,10,generator=g,device=dev,dtype=th.float64)
l,h=run(x)
srt=x.argsort(-1,descending=True); y=x.gather(1,srt)  # sorted values
p,q,r=srt[:,0],srt[:,1],srt[:,2]
ok=(l.argmax(-1)==q)
# logit differences relevant: l_q - l_j. Fit per config (p,q) : l (10-dim) ~ linear in features
def fit(feats, cfg, ncfg, name):
    # feats: N x F ; per-config least squares of logits (centered across positions: subtract mean logit) 
    lc=l-l.mean(-1,keepdim=True)
    F=feats.shape[1]; tot=0; res=0; acc_sur=0
    for c in range(ncfg):
        m=cfg==c
        if m.sum()<F*5: continue
        A=feats[m]; B=lc[m]
        sol=th.linalg.lstsq(A,B).solution
        pr=A@sol
        res+=((B-pr)**2).sum().item(); tot+=((B-B.mean(0))**2).sum().item()
        acc_sur+=(pr.argmax(-1)==q[m]).sum().item()
    print(f'{name}: R2={1-res/tot:.5f} surrogate acc={acc_sur/N:.4f}')
ones=th.ones(N,1,dtype=th.float64,device=dev)
relu=th.relu
cfg_pq=p*10+q
cfg_pqr=(p*10+q)*10+r
f1=th.stack([y[:,0],y[:,1]],1)
f2=th.stack([y[:,0],y[:,1],y[:,2]],1)
f3=th.stack([y[:,0],y[:,1],y[:,2],relu(y[:,0]),relu(y[:,1]),relu(y[:,2])],1)
f4=th.cat([y, relu(y)],1)
f5=th.cat([y[:,:3],relu(y[:,:3]), x[:,9:10], relu(x[:,9:10])],1)
fit(f1,cfg_pq,100,'pq | M,S')
fit(f2,cfg_pq,100,'pq | M,S,T')
fit(f3,cfg_pq,100,'pq | M,S,T,relu')
fit(f4,cfg_pq,100,'pq | all sorted y, relu')
fit(f3,cfg_pqr,1000,'pqr | M,S,T,relu')
fit(f4,cfg_pqr,1000,'pqr | all sorted y,relu')
fit(f5,cfg_pqr,1000,'pqr | MST relu + last')
print('true acc',ok.double().mean().item())
