import numpy as np, torch as th
from az.model import load
from az.estimators import adf
from az import gauss
w=load('example'); Wi,Wh,Wo=w
# instrument: copy estimate loop but return final keys
src=open('az/estimators/adf.py').read().split('    # P(argmax')[0].replace('def estimate(w, budget=None):','def run(w):')+'    return m0,mu,S,p,q\n'
ns={}; exec(src,adf.__dict__,ns); m0,mu,S,p,q=ns['run'](w)
print('keys',len(m0),'total mass',m0.sum(),' mass range',m0.min(),m0.max(),' (exact 1/90=%.4f)'%(1/90))
# MC
N=2**21; x=np.random.default_rng(0).standard_normal((N,10))
h=np.zeros((N,16))
for t in range(10): h=np.maximum(h@Wh.T+x[:,t:t+1]*Wi,0)
srt=np.argsort(-x,1); P,Q=srt[:,0],srt[:,1]
for k in np.argsort(-m0)[:4]:
    sel=(P==p[k])&(Q==q[k])
    print(f'key ({p[k]},{q[k]}) adf mass {m0[k]:.4f} mc {sel.mean():.4f}')
    print('  adf mean h',np.round(mu[k,:16],2)); print('  mc  mean h',np.round(h[sel].mean(0),2))
    print('  adf sd h  ',np.round(np.sqrt(np.diag(S[k,:16,:16])),2)); print('  mc  sd h  ',np.round(h[sel].std(0),2))
    print('  adf M,S', np.round(mu[k,16:],3), ' mc', np.round([x[sel,p[k]].mean(), x[sel,q[k]].mean()],3))
