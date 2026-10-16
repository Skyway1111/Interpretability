"""Prototype: Gaussian mixture over routes (fixed activation patterns) in input space."""
import numpy as np, sys, time
from scipy.special import ndtr, log_ndtr
from az.model import load
LOG2PI=np.log(2*np.pi)
def trunc(mu,S,a):
    """truncate N(mu,S) (batched K) to a.x>0 ; returns logP, mu', S'"""
    Sa=np.einsum('kij,kj->ki',S,a); v=np.einsum('ki,ki->k',a,Sa); v=np.maximum(v,1e-300)
    s=np.einsum('ki,ki->k',a,mu); sd=np.sqrt(v); al=s/sd
    lp=log_ndtr(al)
    lam=np.exp(-0.5*al**2-0.5*LOG2PI-lp)
    mu2=mu+Sa*(lam/sd)[:,None]
    S2=S-np.einsum('ki,kj->kij',Sa,Sa)*((lam*(lam+al))/v)[:,None,None]
    return lp,mu2,S2
def run(w,eps,maxK=200000):
    Wi,Wh,Wo=w
    K=1; lw=np.zeros(1); mu=np.zeros((1,10)); S=np.eye(10)[None].copy(); A=np.zeros((1,16,10)); p=np.zeros(1,int); q=np.full(1,-1)
    for t in range(10):
        e=np.zeros(10); e[t]=1
        # label split
        if t==1:
            a=np.zeros((K,10)); a[:,1]=1; a[:,0]=-1
            l1,m1,S1=trunc(mu,S,a); l2,m2,S2=trunc(mu,S,-a)
            lw=np.concatenate([lw+l1,lw+l2]); mu=np.concatenate([m1,m2]); S=np.concatenate([S1,S2]); A=np.concatenate([A,A])
            p,q=np.concatenate([np.full(K,1),np.full(K,0)]),np.concatenate([np.full(K,0),np.full(K,1)]); K*=2
        elif t>=2:
            # new max: x_t > x_p ; else new2: x_t > x_q ; else none.  Do sequential: first split on x_t-x_p, then the 'below' child on x_t-x_q
            a=np.zeros((K,10)); a[np.arange(K),t]+=1; a[np.arange(K),p]-=1
            l1,m1,S1=trunc(mu,S,a); l0,m0,S0=trunc(mu,S,-a)
            b=np.zeros((K,10)); b[np.arange(K),t]+=1; b[np.arange(K),q]-=1
            l2,m2,S2=trunc(m0,S0,b); l3,m3,S3=trunc(m0,S0,-b)
            lw=np.concatenate([lw+l1,lw+l0+l2,lw+l0+l3]); mu=np.concatenate([m1,m2,m3]); S=np.concatenate([S1,S2,S3]); A=np.concatenate([A,A,A])
            p,q=np.concatenate([np.full(K,t),p,p]),np.concatenate([p,np.full(K,t),q]); K*=3
        # prune tiny
        keep=lw>np.log(1e-12); lw,mu,S,A,p,q=lw[keep],mu[keep],S[keep],A[keep],p[keep],q[keep]; K=len(lw)
        B=np.einsum('ij,kjl->kil',Wh,A); B[:,:,t]+=Wi
        act=np.ones((K,16),bool)
        for i in range(16):
            a=B[:,i,:]  # but B rows depend on earlier act decisions? no: pre-activations at this step depend only on A (previous step)
            m=np.einsum('ki,ki->k',a,mu); v=np.einsum('ki,kij,kj->k',a,S,a); sd=np.sqrt(np.maximum(v,1e-300))
            P=ndtr(m/sd)
            on=P>1-eps; off=P<eps; unc=~(on|off)
            act[off,i]=False
            if unc.any():
                idx=np.where(unc)[0]
                l1,m1,S1=trunc(mu[idx],S[idx],a[idx]); l2,m2,S2=trunc(mu[idx],S[idx],-a[idx])
                # child1 active (in place), child2 inactive (append)
                lw2=lw[idx]+l2; mu[idx],S[idx]=m1,S1; lw[idx]=lw[idx]+l1
                act2=act[idx].copy(); act2[:,i]=False
                lw=np.concatenate([lw,lw2]); mu=np.concatenate([mu,m2]); S=np.concatenate([S,S2]); A=np.concatenate([A,A[idx]]); B=np.concatenate([B,B[idx]])
                act=np.concatenate([act,act2]); p=np.concatenate([p,p[idx]]); q=np.concatenate([q,q[idx]]); K=len(lw)
            if K>maxK: return None,K
        A=B*act[:,:,None]
    L=np.einsum('oi,kil->kol',Wo,A)  # K,10,10
    # P(correct): l_q - l_j >0 for j!=q, sequential ADF
    lc=lw.copy(); m_,S_=mu.copy(),S.copy()
    ar=np.arange(K)
    for j in range(10):
        a=L[ar,q]-L[:,j]
        mask=q!=j
        a[~mask]=0; a[~mask,0]=1e-9  # dummy
        l1,m1,S1=trunc(m_,S_,a)
        lc=np.where(mask,lc+l1,lc); m_=np.where(mask[:,None],m1,m_); S_=np.where(mask[:,None,None],S1,S_)
    return np.exp(lc).sum()/np.exp(lw).sum(), K, np.exp(lw).sum()
w=load(sys.argv[1] if len(sys.argv)>1 else 'example')
for eps in [1e-1,3e-2,1e-2,3e-3,1e-3]:
    t0=time.time(); r=run(w,eps); print('eps',eps,'est/K/mass',r,'%.1fs'%(time.time()-t0)); sys.stdout.flush()
