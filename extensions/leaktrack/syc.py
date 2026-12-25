"""Google Sycamore 2022 memory data (Zenodo 6804040, arXiv:2207.06431) behind the same functions as g72.py / s72.py.
S = 'even': fit on the even shots, test on the odd ones. S = 'odd': the other way round. Shots are reordered, so 0..24999 = fit half and 25000..49999 = test half.
Same split as Google and AlphaQubit. Detection events only."""
import os,re,sys,zipfile,pickle,io
import numpy as np,stim,g72; from lt5 import LT5
ZIP=os.environ.get('SYC_ZIP','google_qec3v5_experiment_data.zip'); RSY=list(range(1,26,2)); _z=None; _names=None
def zf():
    global _z,_names
    if _z is None: _z=zipfile.ZipFile(ZIP); _names=set(_z.namelist())
    return _z
def folder(patch,b,r): d,x,y=re.match(r'd(\d)_at_q(\d+)_(\d+)',patch).groups(); return f'surface_code_b{b}_d{d}_r{r:02d}_center_{x}_{y}'
def bits(f,name,n):
    z=zf()
    if f'{f}/{name}.b8' in _names: a=np.frombuffer(z.read(f'{f}/{name}.b8'),np.uint8).reshape(-1,(n+7)//8); return np.unpackbits(a,axis=1,bitorder='little')[:,:n]
    t=np.frombuffer(z.read(f'{f}/{name}.01'),np.uint8); t=t[(t==48)|(t==49)]-48; return t.reshape(-1,n)
def order(S,n=50000): i=np.arange(n); return np.concatenate([i[i%2==(0 if S=='even' else 1)],i[i%2==(1 if S=='even' else 0)]])
_c={}
def circuit(patch,b,r,kind='noisy'): return stim.Circuit(zf().read(f'{folder(patch,b,r)}/circuit_{kind}.stim').decode())
def shots(S,patch,b,r,lo=0,hi=25000):
    k=(patch,b,r)
    if k not in _c: f=folder(patch,b,r); nd=circuit(patch,b,r,'ideal').num_detectors; _c[k]=(np.packbits(bits(f,'detection_events',nd).astype(np.uint8),axis=1),nd,bits(f,'obs_flips_actual',1)[:,0].astype(bool))
    D,nd,O=_c[k]; ix=order(S)[lo:hi]; return np.unpackbits(D[ix],axis=1)[:,:nd],O[ix]
def data(S,patch,b,r,lo=0,hi=25000): D,O=shots(S,patch,b,r,lo,hi); return D,O,None
def model(patch,b,r):
    f=f'gcache/syc_{patch}_{b}_r{r:02d}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    m=g72.make(circuit(patch,b,r)); m.__class__=LT5; m.prep5(); m.nmeas=0; pickle.dump(m,open(f,'wb')); return m
def google(patch,b,r):
    """{decoder: predicted flips} shipped with the data, in file order"""
    f=folder(patch,b,r); zf(); return {m[1]:bits(f,m[0],1)[:,0].astype(bool) for m in (re.match(re.escape(f)+r'/(obs_flips_predicted_by_(\w+))\.(01|b8)$',n) and (re.match(re.escape(f)+r'/(obs_flips_predicted_by_(\w+))\.(01|b8)$',n)[1],re.match(re.escape(f)+r'/(obs_flips_predicted_by_(\w+))\.(01|b8)$',n)[2]) for n in sorted(_names)) if m}
def ler(E,n,rounds=RSY,rmin=3):
    """error per round, weighted straight line through log(1-2E) from round 3 on. gives the published tensor network numbers (note 11)"""
    r=np.array(rounds); k=r>=rmin; E=np.array(E,float)[k]; n=np.broadcast_to(np.array(n,float),r.shape)[k]; F=1-2*E; w=F*np.sqrt(n)/np.sqrt(E*(1-E)); return .5*(1-np.exp(np.polyfit(r[k],np.log(F),1,w=w)[0]))
PATCHES3=['d3_at_q3_5','d3_at_q5_3','d3_at_q5_7','d3_at_q7_5']; PATCH5='d5_at_q5_5'
if __name__=='__main__':
    zf(); fs=sorted({n.split('/')[0] for n in _names if n.startswith('surface_code')}); print(len(fs),fs[:4]); print(sorted(n for n in _names if n.startswith(fs[0]+'/')))
