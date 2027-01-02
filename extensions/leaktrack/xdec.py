"""Independent check on Google 72Q validation shots: my learned noise model (no leak tracking) written as an ordinary Stim error model and given to other people's decoders.
Shows how much comes from the learned noise and how much from the sum. xdec.py fit_blind.pkl shots rounds(comma)"""
import sys,time,stim; from gev import *; from beliefmatching import BeliefMatching; import pymatching
f,nv,rs=sys.argv[1],int(sys.argv[2]),[int(x) for x in sys.argv[3].split(',')]; nm=os.path.basename(f)[:-4]; w=nm.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; assert mode=='blind'; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,rs); L=np.load(f'gval/{nm}.npz'); LL=np.load(f"gval/{nm.replace('blind','leak')}.npz"); tot={}
for r in rs:
    m=M[r]; a=pr.args(m,r); D,O,Q=data(S,p,b,r,20000,20000+nv); dem=stim.DetectorErrorModel(); E={}
    for i in stim.Circuit.from_file(path(S,p,b,r)+'/circuit_noisy_si1000.stim').detector_error_model(decompose_errors=True,ignore_decomposition_failures=True).flattened():
        if i.type!='error': continue
        c=[set(),0]
        for t in list(i.targets_copy())+[None]:
            if t is None or t.is_separator():
                if 0<len(c[0])<3: E.setdefault(frozenset(c[0]),set()).add(c[1])
                c=[set(),0]
            elif t.is_relative_detector_id(): c[0]^={t.val}
            else: c[1]^=1
    def split(d,o):   # known edges that add up to the hyperedge
        if not d: return [] if o==0 else None
        x=d[0]
        for k in range(len(d)):
            e=frozenset((x,d[k])); rest=[y for y in d if y not in e]
            for u in E.get(e,()):
                z=split(rest,o^u)
                if z is not None: return [(e,u)]+z
        return None
    lost=0
    for (d,o,_),q in zip(m.mech,a['mp']):
        if q<=1e-9: continue
        d=[int(m.key[x]) for x in d]; z=[(frozenset(d),int(o))] if len(d)<3 else split(d,int(o))
        if z is None: lost+=q; continue
        T_=[]
        for k,(e,u) in enumerate(z): T_+=([stim.target_separator()] if k else [])+[stim.target_relative_detector_id(x) for x in sorted(e)]+([stim.target_logical_observable_id(0)] if u else [])
        dem.append('error',float(q),T_)
    print('rate of hyperedges without a split %.2e of %.2f'%(lost,a['mp'].sum()),flush=True)
    res={}; t=time.time(); bm=BeliefMatching(dem,max_bp_iters=20); res['belief matching, my noise']=int((bm.decode_batch(D.astype(np.uint8))[:,0].astype(bool)!=O).sum()); t1=time.time()-t
    for d,k in DECS.items(): res['Google '+d]=int((pred(S,p,b,r,k,20000,20000+nv)!=O).sum())
    res['my sum, my noise']=int(((L[f'llr{r}'][:nv]>0)!=O).sum()); res['with leak tracking']=int(((LL[f'llr{r}'][:nv]>0)!=O).sum())
    try:
        import tesseract_decoder.tesseract as T; t=time.time(); c=T.TesseractConfig(dem=dem,det_beam=15); de=T.TesseractDecoder(c); n2=min(nv,1000); res[f'tesseract, my noise ({n2})']=int(sum(bool(de.decode_from_detection_events(np.nonzero(D[i])[0].tolist())[0] if hasattr(de,'decode_from_detection_events') else de.decode(D[i])[0])!=bool(O[i]) for i in range(n2))); res[f'my sum ({n2})']=int(((L[f'llr{r}'][:n2]>0)!=O[:n2]).sum()); t2=time.time()-t
    except Exception as e: print('tesseract skipped',repr(e)[:200]); t2=0
    for k,v in res.items(): tot[k]=tot.get(k,0)+v
    print(nm,'r',r,'shots',nv,res,'time %.0f %.0f s'%(t1,t2),flush=True)
print('sum',tot)
