import torch as th, numpy as np, glob
th.set_grad_enabled(False); dev='cuda'
def load(f):
    sd=th.load(f,weights_only=True,map_location='cpu')
    return [sd['rnn.weight_ih_l0'][:,0].double(), sd['rnn.weight_hh_l0'].double(), sd['linear.weight'].double()]
def acc_batch(Wi,Wh,Wo,N,g):
    # Wi: B,16  Wh: B,16,16  Wo: B,10,16 ; N samples per model
    B=Wi.shape[0]
    x=th.randn(B,N,10,generator=g,device=dev,dtype=th.float64)
    h=th.zeros(B,N,16,device=dev,dtype=th.float64)
    for t in range(10): h=th.relu(th.einsum('bnj,bij->bni',h,Wh)+x[:,:,t:t+1]*Wi[:,None,:])
    l=th.einsum('bnj,bij->bni',h,Wo)
    return (l.argmax(-1)==x.argsort(-1)[...,-2]).double().mean(1)
g=th.Generator(device=dev).manual_seed(0)
files=['_ext/models/one_layer_16_hidden_94_acc_2nd_argmax.pth']+sorted(glob.glob('_ext/models/2nd_argmax_16_10_*.pth'))
for f in files:
    W=[w.to(dev) for w in load(f)]
    a=acc_batch(W[0][None],W[1][None],W[2][None],2**22,g).item()
    print(f.split('/')[-1], 'acc %.4f'%a, ' |Wi|max %.1f |Wh| rms %.2f |Wo| rms %.2f'%(W[0].abs().max(),W[1].pow(2).mean().sqrt(),W[2].pow(2).mean().sqrt()))
    for sig in [0.01,0.02,0.05,0.1]:
        B=64
        Wn=[w[None].repeat(B,*[1]*w.dim())+sig*th.randn(B,*w.shape,generator=g,device=dev,dtype=th.float64) for w in W]
        a=acc_batch(*Wn,2**16,g).cpu().numpy()
        print('   sigma %.2f: mean %.3f sd %.3f min %.3f max %.3f'%(sig,a.mean(),a.std(),a.min(),a.max()))
