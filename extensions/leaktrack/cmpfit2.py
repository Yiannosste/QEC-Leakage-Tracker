"""Paired comparison of fits on validation shots: evidence and failures. cmpfit2.py lo hi rounds fitA.pkl fitB.pkl ...   (first fit = reference)"""
import sys; from gev import *
lo,hi=int(sys.argv[1]),int(sys.argv[2]); rs=eval(sys.argv[3]); FS=sys.argv[4:]; C=json.load(open('FROZEN_google.json'))['d5']; R={}
from multiprocessing import Pool
def one(a):
    f,r=a; w=os.path.basename(f)[:-4].split('_'); S,p,b,mode='_'.join(w[:2]),'_'.join(w[2:6]),w[6],w[7]; l,e,O,u=decode(S,p,b,mode,pickle.load(open(f,'rb')),[r],lo,hi,C)[r]; return (f,r),(l,e,O,(pred(S,p,b,r,DECS['ha_rl'],lo,hi)!=O) if 'ha_rl' in DECS else O*0)
if __name__=='__main__':
    with Pool(int(os.environ.get('NP','3'))) as P: R=dict(P.map(one,[(f,r) for r in rs for f in FS],chunksize=1))
    for f in FS:
        k=[R[f,r] for r in rs]; k0=[R[FS[0],r] for r in rs]; F=np.concatenate([(x[0]>0)!=x[2] for x in k]); F0=np.concatenate([(x[0]>0)!=x[2] for x in k0]); d=[x[1]-y[1] for x,y in zip(k,k0)]; print('%-52s'%os.path.basename(f),'failures',int(F.sum()),'(only here %d, only reference %d)'%((F&~F0).sum(),(F0&~F).sum()),'claimed %.0f'%sum((1/(1+np.exp(np.abs(x[0])))).sum() for x in k),'evidence gain per shot',' '.join('r%d %+.3f+-%.3f'%(r,v.mean(),v.std()/np.sqrt(len(v))) for r,v in zip(rs,d)),'Google',int(sum(x[3].sum() for x in k)),flush=True)
