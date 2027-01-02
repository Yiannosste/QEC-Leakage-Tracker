"""Willow: error per round over 10 to 250 rounds, my decoder next to Google's decoders on the same shots and AlphaQubit as published. fig_wil.py out.png results.json .. (one panel per file of wlong.py)"""
import sys; from figstyle import *
out,fs=sys.argv[1],sys.argv[2:]; NM={'cm':'Google, correlated matching','ha':'Google, Harmony','li':'Google, Libra'}
f,ax=plt.subplots(1,len(fs),figsize=(5.9*len(fs),2.9),squeeze=False)
for a,x in zip(ax[0],fs):
    R=json.load(open(x)); d=R['patches'][0][1]; E=R['error per round, 1e-3']; q=R['AlphaQubit published (2408.13687, table S1)']
    rows=[(NM.get(k,k),v['both'],'ref' if k in NM else 'ours',v['ci']) for k,v in E.items()]+[('AlphaQubit (neural network, published)',q['both'],'ref',[q['both']-1.96*q['err'],q['both']+1.96*q['err']])]; rows.sort(key=lambda r:-r[1])
    for y,(n,v,c,ci) in enumerate(rows[::-1]):
        a.plot(ci,[y,y],color=C[c],lw=2,zorder=2,solid_capstyle='butt'); a.plot([v],[y],'o',color=C[c],ms=9,mec='white',mew=1.2,zorder=3); a.annotate('%.2f'%v,(max(ci[1],v),y),xytext=(8,0),textcoords='offset points',va='center',fontsize=9.5,fontweight='bold' if c=='ours' else 'normal')
    a.set_yticks(range(len(rows))); a.set_yticklabels([n for n,*_ in rows[::-1]] if a is ax[0][0] or [r[0] for r in rows]!=prev else ['']*len(rows)); prev=[r[0] for r in rows]; a.set_ylim(-.6,len(rows)-.4); lo=min(r[3][0] for r in rows); hi=max(r[1] for r in rows); a.set_xlim(lo-.08*(hi-lo),hi+.17*(hi-lo)); a.set_xlabel('logical errors per 1000 rounds, d = '+d); a.grid(axis='y',visible=False)
f.tight_layout(); f.savefig(out)
