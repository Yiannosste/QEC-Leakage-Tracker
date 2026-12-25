"""Figure: errors that follow a clock (72-qubit chip with leakage removal). fig_clock.py osc_X.pkl osc_Z.pkl out.png [numbers.json]
Two detectors that only the swap touches: how often do both flip because of one error, in every round? Raw detection events, no model, no labels. All run lengths together: the same round number is the same point."""
from figstyle import *; import sys,pickle; from scipy.optimize import least_squares
PAIRS=[((3.,6.),(5.,8.),'(4,6) with (4,8)',3.1),((4.,7.),(6.,9.),'(5,7) with (5,9)',16.)]
def series(H,u,v):
    S={}
    for r,h in H.items():
        q=[i for i,(a,b) in enumerate(h['near']) if {h['keys'][a],h['keys'][b]}=={u,v}][0]
        for t in range(1,r): S.setdefault(t,[]).append((h['V'][t-1,q],h['W'][t-1,q],r))
    t=np.array(sorted(S)); w=[1/np.array([x[1] for x in S[k]]) for k in t]; y=np.array([(a*[x[0] for x in S[k]]).sum()/a.sum() for a,k in zip(w,t)]); return t,y,np.array([a.sum()**-.5 for a in w]),S
def fit(t,y,e,T0):
    f=lambda p,t:p[0]*(1+p[1]*np.cos(2*np.pi*t/p[2]+p[3])); best=None
    for T in np.linspace(.96,1.04,9)*T0:
        for ph in np.linspace(0,2*np.pi,7)[:-1]:
            s=least_squares(lambda p:(f(p,t)-y)/e,[y.mean(),.8,T,ph])
            if best is None or s.cost<best.cost: best=s
    p=best.x; c=np.linalg.inv(best.jac.T@best.jac); s=np.sqrt(np.diag(c)*max(1,2*best.cost/(len(t)-4)))
    if p[1]<0: p[1]=-p[1]; p[3]+=np.pi
    p[3]=(p[3]+np.pi)%(2*np.pi)-np.pi; return p,s,2*best.cost/(len(t)-4)
def main(fx,fz,out,js=None):
    H={'X':pickle.load(open(fx,'rb')),'Z':pickle.load(open(fz,'rb'))}; J={}; fig,ax=plt.subplots(2,1,figsize=(9.2,6.2),gridspec_kw=dict(hspace=.42))
    for A,(u,v,nm,T0) in zip(ax,PAIRS):
        R={}
        for b,co in (('X',C['ours']),('Z',C['blind'])):
            t,y,e,S=series(H[b],u,v); p,s,ch=fit(t,y,e,T0); R[b]=dict(mean=p[0],depth=p[1],depth_error=s[1],period=p[2],period_error=s[2],phase=p[3],phase_error=s[3],chi2=ch); g=[(x[0]-y[i])/np.sqrt(max(x[1]-e[i]**2,1e-12)) for i,k in enumerate(t) for x in S[k] if len(S[k])>1]; R[b]['same value in runs of different length, spread / counting noise']=float(np.std(g))
            tt=np.linspace(.5,50,2400); A.plot(tt,100*p[0]*(1+p[1]*np.cos(2*np.pi*tt/p[2]+p[3])),color=co,lw=1,alpha=.38,zorder=2); A.errorbar(t,100*y,100*e,fmt='o',ms=4.6,color=co,mec='white',mew=.5,elinewidth=1,label=b+' runs',zorder=3)
        T=np.mean([R[b]['period'] for b in 'XZ']); A.set(xlim=(0,50),ylabel='swaps, % per round',title='Qubits %s: up and down every %.1f rounds'%(nm,T)); A.set_ylim(bottom=min(-.05,A.get_ylim()[0])); J[nm]=R
    ax[1].set_xlabel('round'); ax[0].legend(loc='upper right',ncol=2,bbox_to_anchor=(1,1.17),borderaxespad=0); fig.savefig(out)
    for k,q in J.items():
        for b,z in q.items(): print(k,b,{x:round(float(y),4) for x,y in z.items()})
    if js: json.dump(J,open(js,'w'),indent=1,default=float)
if __name__=='__main__': main(*sys.argv[1:5])
