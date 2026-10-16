import torch as th, numpy as np, glob
th.set_grad_enabled(False); dev='cuda'
exec(open('scratch/explore4.py').read().split('g=th.Generator')[0])
g=th.Generator(device=dev).manual_seed(0)
files=['_ext/models/one_layer_16_hidden_94_acc_2nd_argmax.pth']+sorted(glob.glob('_ext/models/2nd_argmax_16_10_*.pth'))
for f in files[:3]:
    W=[w.to(dev) for w in load(f)]
    print(f.split('/')[-1])
    for sig in [0.0005,0.001,0.002,0.003,0.005]:
        B=64
        Wn=[w[None].repeat(B,*[1]*w.dim())+sig*th.randn(B,*w.shape,generator=g,device=dev,dtype=th.float64) for w in W]
        a=acc_batch(*Wn,2**16,g).cpu().numpy()
        print('   abs sigma %.4f: mean %.3f sd %.3f min %.3f max %.3f'%(sig,a.mean(),a.std(),a.min(),a.max()))
    # which matrix is fragile?
    for k,name in enumerate(['Wi','Wh','Wo']):
        B=64; sig=0.003
        Wn=[w[None].repeat(B,*[1]*w.dim()) for w in W]
        Wn[k]=Wn[k]+sig*th.randn(Wn[k].shape,generator=g,device=dev,dtype=th.float64)
        a=acc_batch(*Wn,2**16,g).cpu().numpy()
        print('   only %s sigma %.3f: mean %.3f sd %.3f'%(name,sig,a.mean(),a.std()))
