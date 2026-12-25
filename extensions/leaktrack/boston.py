"""ibm_boston memory data (dynamic compass code on heavy-hex, no leakage removal, no mid-circuit reset)."""
import sys,os,gzip,json,pickle,time,numpy as np,stim
from lt2 import LT,lib
ROOT=os.environ.get('BOSTON_ROOT','boston')
def load(path):
    m=json.load(open(path+'/metadata.json')); c=stim.Circuit(gzip.open(path+'/circuit.stim.gz','rt').read()); nd=m['num_detectors']
    D=np.unpackbits(np.fromfile(path+'/detection_events.b8',np.uint8).reshape(m['shots'],-1),axis=1,bitorder='little')[:,:nd].astype(bool); O=np.unpackbits(np.fromfile(path+'/obs_flips_actual.b8',np.uint8).reshape(m['shots'],-1),axis=1,bitorder='little')[:,0].astype(bool)
    return c,D,O,m
def geometry(c):
    """layer of each measurement = index of its block of consecutive M instructions; detector = (mean x, mean y, last layer)"""
    flat=list(c.flattened()); co=c.get_final_qubit_coordinates(); lay=-1; prev=False; mq=[]; ml=[]; tick={}; dets=[]; used=set()
    for i,ins in enumerate(flat):
        if ins.name in ('M','MZ','MX','MR'):
            if not prev: lay+=1; prev=True
            for t in ins.targets_copy(): mq.append(t.value); ml.append(lay)
        elif ins.name in ('TICK','CX','H','CZ','R'):
            prev=False
            if ins.name=='TICK': tick[i]=lay+1
        if ins.name in ('CX','CZ','H','R'):
            for t in ins.targets_copy(): used.add(t.value)
        if ins.name=='DETECTOR':
            rec=[len(mq)+t.value for t in ins.targets_copy()]; xy=np.mean([co[mq[k]] for k in rec],axis=0); dets.append((xy[0],xy[1],max(ml[k] for k in rec),min(ml[k] for k in rec)))
    tick={i:r for i,r in tick.items() if r<=lay}   # nothing after the final readout matters
    return np.array(dets),tick,sorted(used),lay
def build(c,pL=1e-3,tau=10.,order=None,dem=None):
    X,tick,used,last=geometry(c); leakable=np.zeros(c.num_qubits,bool); leakable[used]=True; best=None
    for o in ('x','y') if order is None else (order,):
        d=LT.from_circuit(c,pL=pL,tau=tau,order=o,pos_xyz=X[:,:3],tick_rounds=tick,leakable=leakable,dem=dem)
        if best is None or d.mean_width<best.mean_width: best=d; best.order=o
    return best
if __name__=='__main__':
    p=ROOT+'/2026-06-01_memory_patches_d3_d5/'+sys.argv[1]; n=int(sys.argv[2]); c,D,O,m=load(p); t=time.time(); b=build(c); X,tick,used,last=geometry(c)
    print(m['patch'],m['state'],m['rounds'],'det',D.shape,'layers',last+1,'span',int((X[:,2]-X[:,3]).max()),'qubits',len(used),'mech',len(b.mech),'F',b.F,'W',b.W,'width',b.width,round(b.mean_width,1),b.order,'free logical',b.free_logical,'build %.1fs'%(time.time()-t),'mwpm/pub %.4f %.4f'%(m['mwpm_errors']/m['shots'],m['published'][1]/m['shots']),flush=True)
    D,O=D[:n],O[:n]; R=b.R
    for nm,k in [('blind',dict(pL=0.))]+[(f'pL{pl} tau{ta}',dict(pL=pl,tau=ta)) for pl in (1e-3,3e-3,1e-2) for ta in (5.,20.)]:
        t=time.time(); l,e=b.decode(D,K=1000,dcut=1e-3,delta=1e-4,alpha=.5,**k); dt=time.time()-t
        print(f'  {nm:16s} fails {((l>0)!=O).sum():4d} ({((l>0)!=O).mean():.4f}) exp {(1/(1+np.exp(np.abs(l)))).mean():.4f} ev {np.maximum(e,-1e3).mean():.3f} dead {(e<-1e299).sum()} {dt/n/R*1e6:.0f} us/round',flush=True)
