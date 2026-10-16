import torch as th, numpy as np, collections
th.set_grad_enabled(False); dev='cuda'
sd=th.load('_ext/models/one_layer_16_hidden_94_acc_2nd_argmax.pth',weights_only=True,map_location='cpu')
Wi=sd['rnn.weight_ih_l0'][:,0].double().to(dev); Wh=sd['rnn.weight_hh_l0'].double().to(dev); Wo=sd['linear.weight'].double().to(dev)
g=th.Generator(device=dev).manual_seed(3)
N=2**21
x=th.randn(N,10,generator=g,device=dev,dtype=th.float64)
h=th.zeros(N,16,dtype=th.float64,device=dev); P=[]
for t in range(10):
    z=h@Wh.T+x[:,t:t+1]*Wi; P.append(z>0); h=th.relu(z)
P=th.stack(P,1) # N,10,16
l=h@Wo.T
srt=x.argsort(-1,descending=True); q=srt[:,1]
ok=l.argmax(-1)==q
# event code per t: 2 = new max, 1 = new 2nd max (not max), 0 = neither ; also running max sign
M=th.full((N,),-1e9,dtype=th.float64,device=dev); S=M.clone(); ev=[]
for t in range(10):
    xt=x[:,t]
    newmax=xt>M; new2=(~newmax)&(xt>S)
    e=newmax.long()*2+new2.long()
    S=th.where(newmax,M,th.where(new2,xt,S)); M=th.where(newmax,xt,M)
    ev.append(e)
ev=th.stack(ev,1)
code=(ev*th.tensor([3**i for i in range(10)],device=dev)).sum(1)
vals,inv,cnts=th.unique(code,return_inverse=True,return_counts=True)
print('distinct event configs',len(vals))
c=cnts.sort(descending=True).values.double(); cs=(c.cumsum(0)/N).cpu().numpy()
for k in [1,10,50,100,300,1000,3000]:
    if k<=len(cs): print(' top',k,'cover',cs[k-1])
# canonical (majority) mask per event config and per (t, neuron)
Pf=P.reshape(N,-1).double()
nc=len(vals)
sums=th.zeros(nc,160,dtype=th.float64,device=dev).index_add_(0,inv,Pf)
maj=(sums/cnts[:,None].double())>0.5
agree=(P.reshape(N,-1)==maj[inv]).double()
print('per-(t,neuron) agreement with majority mask given event config:',agree.mean().item())
print('fraction of samples whose full pattern == majority:',agree.prod(1).mean().item() if False else (agree.min(1).values==1).double().mean().item())
# per neuron agreement
print('per-neuron agreement:',agree.reshape(N,10,16).mean((0,1)).cpu().numpy().round(3))
# run linear system with canonical masks
majm=maj[inv].reshape(N,10,16).double()
h=th.zeros(N,16,dtype=th.float64,device=dev)
for t in range(10):
    h=(h@Wh.T+x[:,t:t+1]*Wi)*majm[:,t]
l2=h@Wo.T
ok2=l2.argmax(-1)==q
print('true acc',ok.double().mean().item(),' canonical-mask linear acc',ok2.double().mean().item(),' agreement of predictions',(l2.argmax(-1)==l.argmax(-1)).double().mean().item())
