"""Figure: the errors that the decoder found by itself on Willow. fig_stray.py stray.json out.png
left: neighbouring check qubits that answer wrong in the same round more often than by chance, d = 7. right: the same two qubits, learned once from the d = 7 code and once from a separate d = 5 code."""
from figstyle import *; import sys,json
def main(f,out):
    J=json.load(open(f)); P=J['points']; d7=J['d7 q6_7']; N=J['all neighbour pairs, d7']
    fig,ax=plt.subplots(1,2,figsize=(10.8,4.9),gridspec_kw=dict(width_ratios=[1,.94],wspace=.3)); A=ax[0]; A.set_anchor('N')
    K=np.array(sorted({tuple(c) for p in N for c in p['checks']})); x0,x1=d7['x_range']; y0,y1=d7['y_range']
    D=np.array([(x,y) for x in range(x0,x1+1) for y in range(y0,y1+1) if (x+y)%2 and sum(1 for k in K if abs(k[0]-x)+abs(k[1]-y)==1)>=2])
    for x,y in D:
        for k in K:
            if abs(k[0]-x)+abs(k[1]-y)==1: A.plot([x,k[0]],[y,k[1]],color='#ececec',lw=1.1,zorder=1)
    for p in N:
        if p['rate']>1e-5: (a,b),(c,d)=p['checks']; A.plot([a,c],[b,d],color=C['ours'],lw=.8+5.2*p['rate']/1e-3,solid_capstyle='round',zorder=3,alpha=.95)
    A.scatter(*D.T,s=26,color='#b5b5b5',zorder=2,label='data qubit'); A.scatter(*K.T,s=46,color='white',edgecolor=C['ink'],linewidth=1.1,marker='s',zorder=4,label='check qubit')
    for r in (1e-4,5e-4): A.plot([],[],color=C['ours'],lw=.8+5.2*r/1e-3,label='both answer wrong in the same round, %g %% of the rounds'%(r*100))
    A.set(aspect='equal',title='Willow, d = 7: check qubits that fail together'); A.axis('off'); A.legend(loc='upper left',bbox_to_anchor=(.0,.0),ncol=1,handletextpad=.6,borderaxespad=0,fontsize=9)
    B=ax[1]; B.set_anchor('N'); u=np.array([(p['d7'],p['d5']) for p in P if p['d7']>1e-5 and p['d5']>1e-5]); lim=(1.1e-5,2.3e-3); B.plot(lim,lim,color='#c9c9c9',lw=1,zorder=1); B.scatter(*u.T,s=34,color=C['ours'],edgecolor='white',linewidth=.8,zorder=3)
    B.set(xscale='log',yscale='log',xlim=lim,ylim=lim,xlabel='chance per round, learned from the d = 7 code',ylabel='chance per round, learned from a d = 5 code',title='The same two qubits in two different codes'); tk=[1e-5*2,1e-4,1e-3]; lb=['0.002 %','0.01 %','0.1 %']; B.set_xticks(tk,lb); B.set_yticks(tk,lb); B.minorticks_off(); B.set_aspect('equal'); print(len(u),'pairs, outside the frame:',int(((u<lim[0])|(u>lim[1])).any(1).sum()),'min max',u.min(0),u.max(0))
    fig.savefig(out)
if __name__=='__main__': main(*sys.argv[1:3])
