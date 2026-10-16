import numpy as np
from az.model import load
np.set_printoptions(precision=2,suppress=True,linewidth=220)
w=load('example'); Wi,Wh,Wo=w
# rescale neuron i by c_i = 1/|Wi_i| for big inputs, else by 1/||Wo col||? use |Wi| if >0.5 else 1
c=np.where(np.abs(Wi)>0.5,1/np.abs(Wi),1.0)
Wi2=Wi*c; Wh2=(Wh*c[:,None])/c[None,:]; Wo2=Wo/c[None,:]
order=[2,4,7,6,1,8,14,0,3,5,9,10,11,12,13,15]
print('order',order)
print('Wi',Wi2[order])
print('Wh (rows=to, cols=from)\n',Wh2[np.ix_(order,order)])
print('Wo^T\n',Wo2[:,order].T)
ev=np.linalg.eigvals(Wh); print('eig |.|',np.sort(np.abs(ev))[::-1]); print('eig',ev[np.argsort(-np.abs(ev))])
