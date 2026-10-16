import torch as th, numpy as np
th.set_grad_enabled(False); dev='cuda'
sd=th.load('_ext/models/one_layer_16_hidden_94_acc_2nd_argmax.pth',weights_only=True,map_location='cpu')
Wi=sd['rnn.weight_ih_l0'][:,0].double().to(dev); Wh=sd['rnn.weight_hh_l0'].double().to(dev); Wo=sd['linear.weight'].double().to(dev)
g=th.Generator(device=dev).manual_seed(5)
def pats(x):
    h=th.zeros(x.shape[0],16,dtype=th.float64,device=dev); P=[]
    for t in range(10):
        z=h@Wh.T+x[:,t:t+1]*Wi; P.append(z>0); h=th.relu(z)
    return th.stack(P,1).reshape(x.shape[0],-1), (h@Wo.T)
K=10000
res=[]
for trial in range(20):
    pi=th.randperm(10,generator=th.Generator().manual_seed(trial)).to(dev)  # pi[rank]=position
    y=th.randn(K,10,generator=g,device=dev,dtype=th.float64).sort(-1,descending=True).values
    x=th.empty_like(y); x[:,pi]=y
    P,l=pats(x)
    npos=(y>0).sum(1)
    # distinct patterns overall and within sign-count classes
    u=th.unique(P,dim=0).shape[0]
    us=[th.unique(P[npos==k],dim=0).shape[0] for k in range(11) if (npos==k).sum()>0]
    # majority-pattern share within each sign class
    acc=(l.argmax(-1)==pi[1]).double().mean().item()
    # bit-level determinism given pi & npos
    det=0
    for k in range(11):
        m=npos==k
        if m.sum()==0: continue
        f=P[m].double().mean(0); det+=(th.maximum(f,1-f).mean()*m.sum()).item()
    res.append((u,max(us),det/K,acc))
    print(f'pi={pi.tolist()} distinct={u} max-within-signclass={max(us)} bit-determinism|pi,npos={det/K:.4f} acc|pi={acc:.3f}')
