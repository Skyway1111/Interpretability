import torch as th, numpy as np
th.set_grad_enabled(False); dev='cuda'
sd=th.load('_ext/models/one_layer_16_hidden_94_acc_2nd_argmax.pth',weights_only=True,map_location='cpu')
Wi=sd['rnn.weight_ih_l0'][:,0].double().to(dev); Wh=sd['rnn.weight_hh_l0'].double().to(dev); Wo=sd['linear.weight'].double().to(dev)
g=th.Generator(device=dev).manual_seed(6)
def fwd(x):
    h=th.zeros(x.shape[0],16,dtype=th.float64,device=dev)
    for t in range(10): h=th.relu(h@Wh.T+x[:,t:t+1]*Wi)
    return h@Wo.T
K=20000
r2s=[];accs=[];accl=[]
for trial in range(30):
    pi=th.randperm(10,generator=th.Generator().manual_seed(100+trial)).to(dev)
    y=th.randn(K,10,generator=g,device=dev,dtype=th.float64).sort(-1,descending=True).values
    x=th.empty_like(y); x[:,pi]=y
    L=fwd(x); Lc=L-L.mean(1,keepdim=True)
    # global linear fit within pi: L ~ y @ C  (homogeneous)
    C=th.linalg.lstsq(y,Lc).solution
    pr=y@C
    r2=1-((Lc-pr)**2).sum()/((Lc-Lc.mean(0))**2).sum()
    # piecewise by sign count
    acc=(L.argmax(-1)==pi[1]).double().mean().item(); al=(pr.argmax(-1)==pi[1]).double().mean().item()
    r2s.append(r2.item()); accs.append(acc); accl.append(al)
print('R2 of single linear map within pi: mean %.4f min %.4f'%(np.mean(r2s),np.min(r2s)))
print('acc|pi true vs linear surrogate: mean abs diff %.4f'%np.mean(np.abs(np.array(accs)-np.array(accl))))
print(np.round(np.array([accs,accl]).T,3)[:10])
