"""Figure: the gates that leak, learned from the syndrome alone. fig_gates.py out.png
left: map of the chip, every gate coloured by its learned leak rate. right: the rate of every gate side in two independent data sets (X and Z runs)."""
from figstyle import *; import sys,pickle,stim
from g72 import path
from scipy.stats import spearmanr,pearsonr
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap,LogNorm
def load(S,b,f):
    z=pickle.load(open(f,'rb')); co={q:tuple(int(v) for v in a) for q,a in stim.Circuit.from_file(path(S,'d5_at_q5_5',b,10)+'/circuit_ideal.stim').get_final_qubit_coordinates().items()}; n=len(z['b'])-len(z['ev']); return {(co[g[0]],co[g[1]],g[2]):(z['b'][n+i],z['h'][i]) for i,g in enumerate(z['ev'])}
def main(out):
    x,z=load('sample_11','X','innov/g_x1.pkl'),load('sample_11','Z','innov/g_z1.pkl'); k=[g for g in x if g in z]; a=np.array([x[g][0] for g in k]); b=np.array([z[g][0] for g in k]); data=np.array([sum(g[0])%2==0 for g in k])
    c=stim.Circuit.from_file(path('sample_11','d5_at_q5_5','X',10)+'/circuit_ideal.stim'); co={q:tuple(int(v) for v in u) for q,u in c.get_final_qubit_coordinates().items()}; pairs=sorted({tuple(sorted((co[t[0].value],co[t[1].value]))) for ins in c.flattened() if ins.name=='CZ' for t in ins.target_groups()})
    fig,ax=plt.subplots(1,2,figsize=(10.8,4.9),gridspec_kw=dict(width_ratios=[1,.94],wspace=.3)); A=ax[0]; A.set_anchor('N')
    rate={p:max([(x[g][0]*z[g][0])**.5 for g in k if tuple(sorted(g[:2]))==p] or [0]) for p in pairs}; cm=LinearSegmentedColormap.from_list('b',['#e4e4e4','#a9cdf6','#257de0','#0b3c78']); nm=LogNorm(1e-5,2e-2); seen=[p for p in pairs if rate[p]>0]
    for p in sorted(pairs,key=lambda p:rate[p]): A.plot(*zip(*p),color=cm(nm(max(rate[p],1e-5))),lw=1.6+3.4*max(0,np.log10(max(rate[p],1e-5)/1e-5))/3.3,solid_capstyle='butt',zorder=1+rate[p])
    q=sorted(set(co.values())); D=np.array([v for v in q if sum(v)%2==0]); K=np.array([v for v in q if sum(v)%2]); A.scatter(*D.T,s=70,color=C['ink'],zorder=4,label='data qubit'); A.scatter(*K.T,s=52,color='white',edgecolor=C['ink'],linewidth=1.1,marker='s',zorder=4,label='check qubit')
    A.annotate('(7,5) leaks in the\ngate with (7,4):\n1.6 % per round',(7.12,4.45),xytext=(8.15,2.1),fontsize=9,ha='left',va='center',arrowprops=dict(arrowstyle='-',color=C['ink2'],lw=.9))
    A.set(aspect='equal',xlim=(.3,11.2),ylim=(.3,9.7),title='Every gate, coloured by its leak rate'); A.axis('off'); A.legend(loc='lower left',ncol=1,handletextpad=.2,borderaxespad=0,fontsize=9)
    s=plt.cm.ScalarMappable(norm=nm,cmap=cm); cb=fig.colorbar(s,cax=A.inset_axes([.03,-.045,.9,.028]),orientation='horizontal'); cb.outline.set_visible(False); cb.set_ticks([1e-5,1e-4,1e-3,1e-2],labels=['0.001 %','0.01 %','0.1 %','1 %']); cb.set_label('learned leak rate per round')
    B=ax[1]; lim=(3e-7,4e-2); B.plot(lim,lim,color='#c9c9c9',lw=1,zorder=1)
    for t,cl,mk,l in ((data,C['ours'],'o','data qubit leaks'),(~data,C['blind'],'s','check qubit leaks')): B.scatter(a[t],b[t],s=34,color=cl,marker=mk,edgecolor='white',linewidth=.8,label=l,zorder=3)
    B.set(xscale='log',yscale='log',xlim=lim,ylim=lim,xlabel='learned from the X runs',ylabel='learned from the Z runs',title='Two independent data sets agree'); tk=[1e-6,1e-5,1e-4,1e-3,1e-2]; B.set_xticks(tk,['0.0001 %','0.001 %','0.01 %','0.1 %','1 %']); B.set_yticks(tk,['0.0001 %','0.001 %','0.01 %','0.1 %','1 %']); B.minorticks_off()
    i=k.index(((7,5),(7,4),2)); B.annotate('(7,5) with (7,4)',(a[i],b[i]),xytext=(-9,-3),textcoords='offset points',ha='right',fontsize=9,color=C['ink2']); B.legend(loc='upper left',handletextpad=.3,borderaxespad=.2)
    print('gate sides',len(k),'gates seen',len(seen),'of',len(pairs),'rank corr %.2f p %.1g'%spearmanr(a,b),'corr of logs %.2f'%pearsonr(np.log(a),np.log(b))[0]); fig.savefig(out)
if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else 'gates.png')
