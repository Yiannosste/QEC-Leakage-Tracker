"""Willow d = 5, final test: the final version against version 1 on the same shots (25000..34999, 10 to 110 rounds), and the cut against Libra at 10 and 30 rounds.
w5compare.py out.json      runs only when all 104 files of the final test exist (wlong.py scores the main result first)"""
import sys,os,re,glob,json; out=sys.argv[1]; sys.argv=['x']; assert len(glob.glob('w5test/*.npz'))==104,'the test is not complete'
from wilpipe import *; from scipy.stats import binomtest
PS=['d5_at_q4_7','d5_at_q6_5','d5_at_q6_9','d5_at_q8_7']; RS=[10,30,50,70,90,110]; J={'rows':{}}; T=dict(n=0,v1=0,final=0,li=0,only_v1=0,only_final=0)
for r in RS:
    q=dict(n=0,v1=0,final=0,li=0,only_v1=0,only_final=0)
    for p in PS:
        for b in 'XZ':
            z=np.load(f'w5test/wil_{p}_{b}_offline_r{r}.npz'); lo=int(z['first']); n=len(z['llr']); assert lo==25000 and n==10000; O=g72.shots('wil',p,b,r,lo,lo+n)[1].ravel().astype(bool)
            e=(z['llr']>0)!=O; f=(np.load(f'wtest/wil_{p}_{b}_leak_r{r}.npz')['llr'][:n]>0)!=O; l=pred('wil',p,b,r,ev72.DECS['li'],lo,lo+n)!=O
            for k,v in dict(n=n,v1=f.sum(),final=e.sum(),li=l.sum(),only_v1=(f&~e).sum(),only_final=(e&~f).sum()).items(): q[k]+=int(v)
    J['rows'][r]=q; print(r,'rounds:',q,'final / version 1 %+.1f %%, final / Libra %+.1f %%'%(100*q['final']/q['v1']-100,100*q['final']/q['li']-100))
    for k in T: T[k]+=q[k]
J['total']=T; J['p_final_against_v1']=float(binomtest(T['only_final'],T['only_final']+T['only_v1']).pvalue); J['change_against_v1']=T['final']/T['v1']-1
print('10 to 110 rounds:',T,'change %+.2f %%, p %.1e'%(100*J['change_against_v1'],J['p_final_against_v1']))
c=[0,0.,0]
for f in sorted(glob.glob('w5test/*.npz')):
    p,b,r=re.match(r'.*wil_(d5_at_q\d+_\d+)_([XZ])_offline_r(\d+)\.npz',f).groups()
    z=np.load(f); l=z['llr']; O=g72.shots('wil',p,b,int(r),int(z['first']),int(z['first'])+len(l))[1].ravel().astype(bool); c[0]+=len(l); c[1]+=float((1/(1+np.exp(np.abs(l.astype(float))))).sum()); c[2]+=int(((l>0)!=O).sum())
J['calibration, all 104 files']=dict(shots=c[0],failures=c[2],expected_by_the_decoder=round(c[1],1)); print(J['calibration, all 104 files']); json.dump(J,open(out,'w'),indent=1)
