"""Sycamore 2022: error per round, my decoder next to Google's decoders and AlphaQubit. fig_syc.py [sycamore_test.json] [out.png]"""
import sys; from figstyle import *
R=json.load(open(sys.argv[1] if len(sys.argv)>1 else '../results/leaktrack_sycamore_test.json')); out=sys.argv[2] if len(sys.argv)>2 else 'fig/syc.png'
NM={'pm':"Google, plain matching",'cm':"Google, correlated matching",'bm':"Google, belief matching",'tn':"Google, tensor network",'blind_free':'mine, without leak tracking','leak_free':'mine, with leak tracking'}
D=[d for d in ('d5','d3') if d in R]; f,ax=plt.subplots(1,len(D),figsize=(6.6*len(D),3.5),squeeze=False)
for a,d in zip(ax[0],D):
    o=R[d]; rows=[(NM[k],v,'blind' if k=='blind_free' else 'ours' if k=='leak_free' else 'ref',o['ci'].get(k)) for k,v in o['error_per_round_percent'].items() if k in NM]; rows.append(('AlphaQubit (neural network, published)',o['published']['AlphaQubit (published)'],'ref',None)); rows.sort(key=lambda x:-x[1])
    for y,(n,v,c,ci) in enumerate(rows[::-1]):
        if ci: a.plot(ci,[y,y],color=C[c],lw=2,zorder=2,solid_capstyle='butt')
        a.plot([v],[y],'o',color=C[c],ms=9,mec='white',mew=1.2,zorder=3); a.annotate('%.2f %%'%v,(ci[1] if ci else v,y),xytext=(5 if ci else 9,0),textcoords='offset points',va='center',fontsize=9.5,fontweight='bold' if c=='ours' else 'normal')
    a.set_yticks(range(len(rows))); a.set_yticklabels([n for n,*_ in rows[::-1]]); a.set_ylim(-.6,len(rows)-.4); lo=min(v for _,v,*_ in rows); hi=max(v for _,v,*_ in rows); a.set_xlim(lo-.12*(hi-lo),hi+.16*(hi-lo)); a.set_xlabel('logical error per round (%), d = '+d[1]); a.grid(axis='y',visible=False)
f.tight_layout(); f.savefig(out)
