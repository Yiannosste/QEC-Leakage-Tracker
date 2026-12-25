"""The same swap, seen by different codes: mean rate, depth and period from raw detection events (outputs of oscil.py). clocktab.py [out.json]"""
import sys,pickle,json,numpy as np; from fig_clock import series; from scipy.optimize import least_squares
SW={'(4,6)-(4,8)':[((3.,6.),(5.,8.)),((3.,8.),(5.,6.))],'(5,7)-(5,9)':[((4.,7.),(6.,9.))],'(5,5)-(7,5)':[((5.,6.),(7.,4.)),((5.,4.),(7.,6.))],'(5,3)-(6,4)':[((4.,3.),(7.,4.)),((5.,2.),(6.,5.))],'(7,3)-(7,5)':[((6.,3.),(8.,5.))]}
CODES={'d=5':'innov/oscA_07_%s.pkl','d=3 at (5,7)':'innov/osc3_07_5_7_%s.pkl','d=3 at (5,5)':'innov/osc3_07_5_5_%s.pkl','d=3 at (7,5)':'innov/osc3_07_7_5_%s.pkl','d=3 at (5,3)':'innov/osc3_07_5_3_%s.pkl','d=3 at (3,5)':'innov/osc3_07_3_5_%s.pkl'}
def scan(t,y,e):
    w=1/e**2; best=(1e99,0,None); fs=np.arange(.015,.5001,.0005)
    for f in fs:
        A=np.stack([np.ones(len(t)),np.cos(2*np.pi*f*t),np.sin(2*np.pi*f*t)],1); c=np.linalg.lstsq(A*np.sqrt(w)[:,None],y*np.sqrt(w),rcond=None)[0]; q=((A@c-y)**2*w).sum()
        if q<best[0]: best=(q,f,c)
    q0=((y-(w*y).sum()/w.sum())**2*w).sum(); q,f,c=best; g=lambda p:(p[0]+p[1]*np.cos(2*np.pi*p[3]*t)+p[2]*np.sin(2*np.pi*p[3]*t)-y)/e; s=least_squares(g,[*c,f],x_scale=[1e-3,1e-3,1e-3,1e-3]); C=np.linalg.inv(s.jac.T@s.jac)*max(1,2*s.cost/(len(t)-4)); p=s.x
    return dict(mean=p[0],depth=np.hypot(p[1],p[2])/p[0],freq=p[3],freq_error=np.sqrt(C[3,3]),period=1/p[3],period_error=np.sqrt(C[3,3])/p[3]**2,phase=float(np.arctan2(-p[2],p[1])),gain=(q0-2*s.cost)/max(1,2*s.cost/(len(t)-4)),chi2=2*s.cost/(len(t)-4))
if __name__=='__main__':
    J={}
    for s,prs in SW.items():
        for c,f in CODES.items():
            for b in 'XZ':
                try: H=pickle.load(open(f%b,'rb'))
                except FileNotFoundError: continue
                L=[]
                for u,v in prs:
                    try: L.append(series(H,u,v)[:3])
                    except IndexError: pass
                if not L: continue
                t=L[0][0]; y=np.mean([x[1] for x in L],0); e=np.sqrt(np.mean([x[2]**2 for x in L],0)/len(L)); q=scan(t,y,e); J.setdefault(s,{})[f'{c} {b}']=q
                print('%-12s %-14s %s  rate %.4f depth %.2f  period %.3f +- %.3f  phase %+.2f  strength %.0f chi2 %.1f'%(s,c,b,q['mean'],q['depth'],q['period'],q['period_error'],q['phase'],q['gain'],q['chi2']))
    if len(sys.argv)>1: json.dump(J,open(sys.argv[1],'w'),indent=1,default=float)
