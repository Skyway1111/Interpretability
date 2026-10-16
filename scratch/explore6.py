import torch as th, numpy as np
th.set_grad_enabled(False); dev='cuda'
sd=th.load('_ext/models/one_layer_16_hidden_94_acc_2nd_argmax.pth',weights_only=True,map_location='cpu')
Wi=sd['rnn.weight_ih_l0'][:,0].double().to(dev); Wh=sd['rnn.weight_hh_l0'].double().to(dev); Wo=sd['linear.weight'].double().to(dev)
g=th.Generator(device=dev).manual_seed(4); N=2**20
x=th.randn(N,10,generator=g,device=dev,dtype=th.float64)
# forward with Jacobian: J_t = dh_t/dx (N,16,10)
h=th.zeros(N,16,dtype=th.float64,device=dev); J=th.zeros(N,16,10,dtype=th.float64,device=dev)
for t in range(10):
    z=h@Wh.T+x[:,t:t+1]*Wi; m=(z>0).double()
    J=th.einsum('ij,njk->nik',Wh,J); J[:,:,t]+=Wi; J=J*m[:,:,None]; h=z*m
L=h@Wo.T; JL=th.einsum('oi,nik->nok',Wo,J)  # N,10,10
srt=x.argsort(-1,descending=True); y=x.gather(1,srt)
p,q,r=srt[:,0],srt[:,1],srt[:,2]
# margin l_q - l_r and l_q - l_p ; coefficients by rank
ar=th.arange(N,device=dev)
def coeffs(a,b):
    d=JL[ar,a]-JL[ar,b]      # N,10 (by position)
    return d.gather(1,srt)   # by rank
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for name,(a,b) in {'l_q-l_r':(q,r),'l_q-l_p':(q,p)}.items():
    c=coeffs(a,b)
    print(name,' mean coef by rank',c.mean(0).cpu().numpy())
    print(' '*len(name),' sd   coef by rank',c.std(0).cpu().numpy())
    contrib=(c*y)
    print(' '*len(name),' sd contrib by rank',contrib.std(0).cpu().numpy())
# check Euler: margin == sum coef*y
c=coeffs(q,r); print('euler check',( (L[ar,q]-L[ar,r]) - (c*y).sum(1)).abs().max().item())
# margin relative to S-T scale: how does model margin compare to ideal
