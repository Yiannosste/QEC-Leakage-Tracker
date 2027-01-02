"""Do the found errors match the stray couplings that Google names in its error budget (2408.13687, fig. 2c and table S4: ZZ and swap-like errors between nearest or diagonal neighbours during parallel CZ gates)?
A ZZ error on two check qubits during the gates makes both answer wrong in the same round. Here: the learned rate of that event for every pair of check qubits, in five separate Willow codes that share qubits.
stray.py out.json"""
import pickle,json,sys,numpy as np
from scipy.stats import spearmanr,pearsonr
def load(f):
    """joint wrong answers of two checks (added by either of the two label-free pair searches), and wrong answers of one check, per round"""
    z=pickle.load(open(f,'rb')); J={}; S={}; first={}
    for i,k in enumerate(z['ci']):
        T={}
        for x,y,t in k[2]: T.setdefault((int(x),int(y)),[]).append(int(t))
        if not all(sorted(v)==[0,1] for v in T.values()): continue
        p=float(np.ravel(z['p'][i])[0]); q=tuple(sorted(T))
        if len(T)==2 and k[0] in ('x',('b',0)): J[q]=J.get(q,0)+p
        if len(T)==1 and k[0]==('b',0): S[q[0]]=S.get(q[0],0)+p
    return J,S
E={'d7 q6_7':'innov/v4w7_%s_1.pkl'}|{f'd5 {p}':f'innov/v4w5_{p}_%s_1.pkl' for p in ('q4_7','q6_5','q6_9','q8_7')}; G={}; out={}
dist=lambda q:round(float(np.hypot(q[0][0]-q[1][0],q[0][1]-q[1][1])),2)
for n,f in E.items():
    (JX,SX),(JZ,SZ)=load(f%'X'),load(f%'Z'); ks=sorted(set(JX)|set(JZ)); G[n]={k:(JX.get(k,0)+JZ.get(k,0))/2 for k in ks}; x=[JX.get(k,0) for k in ks]; y=[JZ.get(k,0) for k in ks]
    C=sorted(SX); allp=[(a,c) for i,a in enumerate(C) for c in C[i+1:]]; row={}
    for d in (1.41,2.0,2.83,3.16): a=[k for k in allp if dist(k)==d]; row[d]=dict(pairs_on_chip=len(a),with_joint_error=sum(1 for k in a if G[n].get(k,0)>1e-5),joint_per_round=round(sum(G[n].get(k,0) for k in a),5),by_chance=round(float(sum((SX[k[0]]*SX[k[1]]+SZ[k[0]]*SZ[k[1]])/2 for k in a)),5))
    out[n]=dict(checks=len(C),x_range=[min(c[0] for c in C),max(c[0] for c in C)],y_range=[min(c[1] for c in C),max(c[1] for c in C)],pairs=len(ks),rank_X_Z=round(float(spearmanr(x,y)[0]),3),p=float(spearmanr(x,y)[1]),by_distance=row); print(n,out[n])
a=G['d7 q6_7']; cmp={}
for n in list(E)[1:]:
    ks=[k for k in set(a)&set(G[n]) if dist(k)==1.41]; u=np.array([a[k] for k in ks]); v=np.array([G[n][k] for k in ks]); cmp[n]=dict(shared_neighbour_pairs=len(ks),rank=round(float(spearmanr(u,v)[0]),3),p=float(spearmanr(u,v)[1]),log_corr=round(float(np.corrcoef(np.log(u+1e-6),np.log(v+1e-6))[0,1]),3),ratio_of_sums=round(float(v.sum()/u.sum()),2)); print('same qubits, d=7 code against',n,cmp[n])
xs=[]; ys=[]; pts=[]
for n in list(E)[1:]:
    C=sorted({c for k in G[n] for c in k}|set(load(E[n]%'X')[1])); ks=[(p,q) for i,p in enumerate(C) for q in C[i+1:] if dist((p,q))==1.41]; xs+=[a.get(k,0) for k in ks]; ys+=[G[n].get(k,0) for k in ks]; pts+=[dict(code=n,checks=k,d7=round(a.get(k,0),7),d5=round(G[n].get(k,0),7)) for k in ks]
xs,ys=np.array(xs),np.array(ys); r=spearmanr(xs,ys); cmp['all neighbour pairs of the four d=5 codes, zeros included']=dict(pairs=len(xs),rank=round(float(r[0]),3),p=float(r[1]),in_both=int(((xs>1e-5)&(ys>1e-5)).sum()),only_d7=int(((xs>1e-5)&(ys<=1e-5)).sum()),only_d5=int(((xs<=1e-5)&(ys>1e-5)).sum()),neither=int(((xs<=1e-5)&(ys<=1e-5)).sum()),mean_d7_when_only_d7=float(xs[(xs>1e-5)&(ys<=1e-5)].mean()),mean_d7_when_both=float(xs[(xs>1e-5)&(ys>1e-5)].mean())); print(cmp['all neighbour pairs of the four d=5 codes, zeros included']); out['points']=pts
C=sorted(load(E['d7 q6_7']%'X')[1]); out['all neighbour pairs, d7']=[dict(checks=k,rate=round(a.get(k,0),7)) for k in ((p,q) for i,p in enumerate(C) for q in C[i+1:]) if dist(k)==1.41]
out['same qubits in two codes']=cmp; out['strongest pairs, d7']=[dict(checks=k,rate=round(v,6),d5={n:round(G[n][k],6) for n in list(E)[1:] if k in G[n]}) for k,v in sorted(a.items(),key=lambda t:-t[1])[:15]]
for r in out['strongest pairs, d7'][:10]: print(r)
if len(sys.argv)>1: json.dump(out,open(sys.argv[1],'w'),indent=1)
