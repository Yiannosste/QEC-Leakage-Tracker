from figstyle import *
f,ax=plt.subplots(1,2,figsize=(8.2,3.9))
for d,c,m in ((3,C['ours'],'o'),(5,C['blind'],'s')):
    r=json.load(open(f'res/emrec_d{d}.json'))
    ax[0].scatter(r['true_rate'],r['learned_rate'],s=46,color=c,marker=m,edgecolor='white',linewidth=1,label=f'd = {d}, {len(r["true_rate"])} data qubits',zorder=3); ax[1].scatter(r['true_tau'],r['learned_tau'],s=46,color=c,marker=m,edgecolor='white',linewidth=1,zorder=3)
for a,t,l in zip(ax,('Leak rate per round','Leak time (rounds)'),((7e-5,7e-3),(2.5,60))):
    a.plot(l,l,color=C['grey'],lw=1,ls=(0,(4,3)),zorder=1); a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(l); a.set_ylim(l); a.set_title(t); a.set_xlabel('true value'); a.set_aspect('equal')
ax[0].set_ylabel('learned from the syndrome'); ax[1].set_xticks([3,5,10,20,50],['3','5','10','20','50']); ax[1].set_yticks([3,5,10,20,50],['3','5','10','20','50']); ax[1].minorticks_off(); ax[0].legend(loc='upper left',fontsize=9,handletextpad=.3); ax[1].text(4.1,3.6,'equal',color=C['ink2'],fontsize=9,rotation=45,ha='center',va='center')
f.tight_layout(); f.savefig('fig/rates.png')
