"""Google 72Q, d=5: failure probability against rounds, without and with leakage removal on the chip. fig_g72.py [google72_test.json] [out.png]"""
import sys; from figstyle import *
R=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'google72_test.json')); out=sys.argv[2] if len(sys.argv)>2 else 'fig/g72.png'; G=R['groups']; T=R['rounds']
S=[x for x in ('sample_11_d5','sample_07_d5') if x in G]; ti={'sample_11_d5':'no leakage removal on the chip','sample_07_d5':'with leakage removal on the chip'}
f,ax=plt.subplots(1,len(S),figsize=(4.7*len(S)+.4,3.9),sharey=True,squeeze=False)
for a,s in zip(ax[0],S):
    g=G[s]; n=g['n']/len(T); b=g['best_google']
    for k,c,l,m in ((b,C['ref'],"Google's best decoder",'^'),('blind_ev',C['blind'],'mine, without leak tracking','s'),('leak_ev',C['ours'],'mine, with leak tracking','o')):
        if k not in g['per_round']: continue
        y=np.array([g['per_round'][k][str(t)] if str(t) in g['per_round'][k] else g['per_round'][k][t] for t in T])/n; e=np.sqrt(y*(1-y)/n); a.errorbar(T,y*100,yerr=e*100,color=c,marker=m,ms=6.5,mec='white',mew=1,label=l,zorder=3,elinewidth=1)
    a.set_title(ti[s]); a.set_xlabel('rounds'); a.set_xticks([10,20,30,40,50]); a.set_xlim(2,53); a.set_ylim(0,None)
ax[0][0].set_ylabel('logical failure probability (%)'); ax[0][0].legend(loc='upper left',fontsize=9); f.tight_layout(); f.savefig(out)
