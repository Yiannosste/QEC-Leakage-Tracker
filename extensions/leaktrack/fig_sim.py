from figstyle import *; import os,sys
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','')
Z=json.load(open(R+(sys.argv[1] if len(sys.argv)>1 else 'leaktrack_sim_test.json'))); f,ax=plt.subplots(1,3,figsize=(9.2,3.8),sharey=True); T=[10,20,50]
g={(r['d'],r['T'],r['pL']):r for r in Z}
for a,d in zip(ax,(3,5,7)):
    for k,c,l,m in (('bm',C['ref'],'belief matching','^'),('blind_dp',C['blind'],'mine, without leak tracking','s'),('ours',C['ours'],'mine, with leak tracking','o')):
        y=[g[d,t,.002].get(k,g[d,t,.002].get('ml')) /g[d,t,.002]['n'] for t in T]; a.plot(T,y,color=c,marker=m,ms=7,mec='white',mew=1,label=l,zorder=3)
    a.set_yscale('log'); a.set_xscale('log'); a.set_xticks(T,[str(t) for t in T]); a.minorticks_off(); a.set_title(f'd = {d}'); a.set_xlabel('rounds'); a.set_xlim(8.5,59)
ax[0].set_ylabel('logical failure probability'); ax[0].set_yticks([.01,.03,.1,.3],['1 %','3 %','10 %','30 %'])
f.tight_layout(rect=(0,0,1,.92)); f.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3,fontsize=9,bbox_to_anchor=(.5,1.0)); f.savefig('fig/sim.png')
