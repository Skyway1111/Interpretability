import torch as th, numpy as np, collections, sys
th.set_grad_enabled(False)
dev='cuda'
sd=th.load('_ext/models/one_layer_16_hidden_94_acc_2nd_argmax.pth',weights_only=True,map_location='cpu')
Wi=sd['rnn.weight_ih_l0'][:,0].double().to(dev); Wh=sd['rnn.weight_hh_l0'].double().to(dev); Wo=sd['linear.weight'].double().to(dev)
def run(x, pat=False):
    h=th.zeros(x.shape[0],16,dtype=x.dtype,device=dev); P=[]
    for t in range(10):
        z=h@Wh.T+x[:,t:t+1]*Wi; 
        if pat: P.append(z>0)
        h=th.relu(z)
    return h@Wo.T, (th.stack(P,1) if pat else None), h
g=th.Generator(device=dev).manual_seed(1)
N=2**21
x=th.randn(N,10,generator=g,device=dev,dtype=th.float64)
l,P,h=run(x,True)
srt=x.argsort(-1,descending=True); p=srt[:,0]; q=srt[:,1]
pred=l.argmax(-1); ok=(pred==q)
print('acc',ok.double().mean().item())
# accuracy by (p,q)
A=th.zeros(10,10,dtype=th.float64,device=dev); C=th.zeros(10,10,dtype=th.float64,device=dev)
A.index_put_((p,q),ok.double(),accumulate=True); C.index_put_((p,q),th.ones_like(ok,dtype=th.float64),accumulate=True)
np.set_printoptions(precision=3,linewidth=200,suppress=True)
print('acc by p (rows=max pos) q (cols=2nd pos)\n',(A/C.clamp(min=1)).cpu().numpy())
# what does the model predict when wrong
wrong=~ok
print('wrong: pred==p (predicts max pos)', (pred[wrong]==p[wrong]).double().mean().item(), ' pred==3rd', (pred[wrong]==srt[wrong,2]).double().mean().item())
# by number of positives
npos=(x>0).sum(-1)
for k in range(11):
    m=npos==k
    if m.sum()>0: print('npos',k,'frac',m.double().mean().item(),'acc',ok[m].double().mean().item())
# margin stats: M-S and S-T gaps relation to error
M=x.gather(1,srt[:,:1])[:,0]; S=x.gather(1,srt[:,1:2])[:,0]; T=x.gather(1,srt[:,2:3])[:,0]
for lo,hi in [(0,.05),(.05,.1),(.1,.2),(.2,.5),(.5,9)]:
    m=((M-S)>=lo)&((M-S)<hi); print('M-S in',lo,hi,'frac %.3f acc %.4f'%(m.double().mean().item(),ok[m].double().mean().item()))
for lo,hi in [(0,.05),(.05,.1),(.1,.2),(.2,.5),(.5,9)]:
    m=((S-T)>=lo)&((S-T)<hi); print('S-T in',lo,hi,'frac %.3f acc %.4f'%(m.double().mean().item(),ok[m].double().mean().item()))
# activation pattern stats
Pb=P.reshape(N,-1).cpu().numpy()
packed=np.packbits(Pb,axis=1)
keys=[r.tobytes() for r in packed[:2**20]]
cnt=collections.Counter(keys)
print('distinct patterns in 2^20:',len(cnt))
v=np.array(sorted(cnt.values(),reverse=True))
cs=np.cumsum(v)/v.sum()
for k in [1,10,100,1000,10000,100000]:
    if k<=len(cs): print('top',k,'patterns cover',cs[k-1])
# per-neuron firing rates over time
print('fire rate neuron x time\n',P.double().mean(0).T.cpu().numpy())
