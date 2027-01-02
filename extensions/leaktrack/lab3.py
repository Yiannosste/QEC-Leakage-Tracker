"""Last learning stage for the small code (d=3): the rates move so that the right logical answer becomes likelier (labels of the learning shots, 0..19999 only). AlphaQubit uses labels too.
Two errors that light up the same detectors but differ in the logical bit look the same in the syndrome. Only labels can tell how likely each one is, so every class first gets such a twin with a small share of its rate.
CHIP=wil PATCH=d3_at_.. lab3.py basis in.pkl out.pkl rounds steps shots lr evw share share_found     evw = weight of the syndrome evidence next to the labels
share = starting rate of a twin (part of the rate of its normal form), share_found = the same for the pairs that the decoder found itself, 0 = no twins"""
from pairx import *; from s72 import adam
b,start,out,rs,steps,nb,lr,evw,share,shx=sys.argv[1],sys.argv[2],sys.argv[3],[int(x) for x in sys.argv[4].split(',')],int(sys.argv[5]),int(sys.argv[6]),float(sys.argv[7]),float(sys.argv[8]),float(sys.argv[9]),float(sys.argv[10]); S=os.environ.get('SAMPLE','wil'); t0=time.time(); log=lambda *a,**k:print(*a,**k)
fit=fitof(S,b); z=pickle.load(open(start,'rb')); cl=dict(z.get('cl',{})); ic={k:i for i,k in enumerate(z['ci'])}; tw={}; nice=lambda k:tuple(sorted((round(float(x),2),round(float(y),2),int(t)) for x,y,t in k))
if share:
    R={}
    for k,i in ic.items(): # all kinds of classes. The detectors of the final data readout have their own coordinates, so their twins only land there
        q=(nice(k[2]),k[1]); p=float(np.mean(z['p'][i]))
        if k[0] in ('x',('b',0)) or any(abs(v-round(v))>1e-6 for x,y,t in q[0] for v in (x,y)): R[q]=(max(R.get(q,(0,0))[0],p),k[0]=='x')
    tw={(k,1-o):((shx if x else share)*p,0.) for (k,o),(p,x) in R.items() if (k,1-o) not in R}; cl.update({k:v for k,v in tw.items() if k not in cl})
pv,M,_c,isx=loadX(S,b,rs,z,fit,cl,1.,1.); pr=pv.o; n=0
for k,i in pr.ci.items():
    if k in ic: pr.p[i]=z['p'][ic[k]]; n+=1
log(P,b,'classes',len(pr.p),'taken over',n,'twins',len(tw),'in the last layer',sum(any(abs(v-round(v))>1e-6 for x,y,t in k for v in (x,y)) for k,o in tw),'%.0f s'%(time.time()-t0),flush=True); 
if len(pv.ev): # gate leaks: each lives one round and its partner flips for sure, so those numbers stay fixed. The chance to hand the leak over stays as learned without labels
    _a=pr.args
    def args(m,r):
        pr.d[pv.nu:]=1.; fixF(pr); a=_a(m,r); H=np.zeros((m.nq,m.nq))
        for e,(q,_) in enumerate(pv.ev): H[pv.nu+e,q]=pv.h[e]
        a['H']=H; return a
    pr.args=args
p0=pr.p[:,0].copy(); tr={r:data(S,P,b,r,0,20000) for r in rs}; adam('leak',pr,M,tr,steps,nb,lr=lr,evw=evw,dcut=2e-4,delta=2e-5,every=max(steps//8,1),log=log)
pr.d[pv.nu:]=1.; fixF(pr); q=pack(pv,z['ev'],rs); q['kind']=z.get('kind','old'); q['cl']=cl; q['isx']=isx; q['labels']=dict(steps=steps,shots=nb,lr=lr,evw=evw,share=share,share_found=shx); pickle.dump(q,open(out,'wb')); nm=list(pr.ci); o=np.argsort(-np.abs(np.log(pr.p[:,0]/p0))*np.sqrt(np.maximum(pr.p[:,0],p0)))[:12]
for i in o: log('  %.2e -> %.2e'%(p0[i],pr.p[i,0]),nm[i][0],nm[i][1],nice(nm[i][2]))
log('done %.0f s'%(time.time()-t0))
