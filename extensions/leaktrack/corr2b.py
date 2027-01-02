import numpy as np,sys
z=np.load(sys.argv[1]); loc=z['loc'].astype(int); n=len(loc); np.set_printoptions(linewidth=220,suppress=True,precision=2)
G=sum((z[f'real{L}'][0]-z[f'model{L}'][0]) for L in (2,3,4)); G=(G+G.T)/2; w,v=np.linalg.eigh(G); o=np.argsort(-np.abs(w)); print('eigenvalues of the excess covariance at lags 2 to 4 (x1000)',np.round(1e3*w[o][:8],2))
for k in o[:4]: u=v[:,k]*np.sign(v[np.abs(v[:,k]).argmax(),k]); q=np.argsort(-np.abs(u))[:9]; print('  %.2f'%(1e3*w[k]),[(tuple(loc[i].tolist()),round(float(u[i]),2)) for i in q])
for L in (0,1,2,3): 
    H=1e3*(z[f'real{L}'][0]-z[f'model{L}'][0]); print('excess at lag',L); print('       ',' '.join('%5s'%('%d,%d'%tuple(l)) for l in loc)); [print('%6s'%('%d,%d'%tuple(loc[i])),' '.join('%5.1f'%x if abs(x)>.35 else '    .' for x in H[i])) for i in range(n)]
