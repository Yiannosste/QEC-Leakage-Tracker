"""Figure: what the decoder found on its own on the 72-qubit chip (run with leakage removal). fig_groups.py out.png
left: map of the chip with the pairs of data qubits that swap and the data qubits that leak for one round. right: the two kinds of error that a swap makes are equally frequent."""
from figstyle import *; import sys,os,stim
from g72 import path
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','')
J=json.load(open(R+'leaktrack_found_groups_d5.json'))
def swaps(S): # both kinds above 4e-4 per round in both data sets and within a factor 1.4 of each other
    o=[]
    for s in J['swaps'][S]:
        a,b=[np.array(s['rate_1e4'][k])*1e-4 for k in s['kinds']]
        if min(a.min(),b.min())>4e-4 and max(a.mean(),b.mean())/min(a.mean(),b.mean())<1.4: o.append((tuple(s['qubits'][0]),tuple(s['qubits'][1]),s['kinds'],a,b))
    return o
def main(out):
    fig,ax=plt.subplots(1,2,figsize=(10.8,4.9),gridspec_kw=dict(width_ratios=[1,.94],wspace=.3)); A=ax[0]; A.set_anchor('N')
    c=stim.Circuit.from_file(path('sample_11','d5_at_q5_5','X',10)+'/circuit_ideal.stim'); co=[tuple(int(v) for v in u) for u in c.get_final_qubit_coordinates().values()]; D=np.array(sorted(v for v in co if sum(v)%2==0)); K=np.array(sorted(v for v in co if sum(v)%2))
    ck={tuple(v) for v in K}
    for x,y in D:
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            if (x+dx,y+dy) in ck: A.plot([x,x+dx],[y,y+dy],color='#e4e4e4',lw=1.4,zorder=1)
    W=swaps('sample_07'); SG={((7,3),(7,5)):-1}; LB={((4,6),(4,8)):(3.02,7.55),((5,7),(5,9)):(4.02,8.7),((5,5),(7,5)):(6.52,5.63),((7,3),(7,5)):(8.03,4.47),((5,3),(6,4)):(6.18,3.42)}
    for i,(p,q,k,a,b) in enumerate(W):
        s=a.mean()+b.mean(); m=((p[0]+q[0])/2,(p[1]+q[1])/2); n=np.array([-(q[1]-p[1]),q[0]-p[0]],float); n*=SG.get((p,q),1)/np.hypot(*n); bend=.38 if abs(p[0]-q[0])+abs(p[1]-q[1])==2 and (p[0]==q[0] or p[1]==q[1]) else 0.; t=np.linspace(0,1,40)[:,None]; P0,P1,P2=np.array(p,float),np.array(m)+2*bend*n,np.array(q,float); B=(1-t)**2*P0+2*t*(1-t)*P1+t**2*P2
        A.plot(*B.T,color=C['ours'],lw=1.8+2.4*np.log10(s/1e-3+1),solid_capstyle='round',zorder=3); A.annotate('%.2g %%'%(s*100),LB[p,q],ha='center',va='center',fontsize=9,color=C['ink'],zorder=6,bbox=dict(facecolor='white',edgecolor='none',pad=1.2))
    for g in J['sample_07']['second_count']['around_one_data_qubit']['qubits']:
        if g['largest_z']>5: A.scatter(*g['qubit'],s=330,facecolor='none',edgecolor=C['blind'],linewidth=2.2,zorder=5)
    A.scatter(*D.T,s=70,color=C['ink'],zorder=4,label='data qubit'); A.scatter(*K.T,s=52,color='white',edgecolor=C['ink'],linewidth=1.1,marker='s',zorder=4,label='check qubit')
    A.plot([],[],color=C['ours'],lw=3,label='two data qubits that swap, chance per round'); A.scatter([],[],s=170,facecolor='none',edgecolor=C['blind'],linewidth=2.2,label='its four checks flip together in one round,\nas after a short leak')
    A.set(aspect='equal',xlim=(.3,10.2),ylim=(.3,9.7),title='What the decoder found by itself'); A.axis('off'); A.legend(loc='upper left',bbox_to_anchor=(.0,.0),ncol=1,handletextpad=.6,borderaxespad=0,fontsize=9)
    B=ax[1]; B.set_anchor('N'); lim=(2.6e-4,1.2e-2); B.plot(lim,lim,color='#c9c9c9',lw=1,zorder=1)
    for S,cl,l in (('sample_07',C['ours'],'run with leakage removal'),('sample_11',C['ref'],'run without')):
        w=swaps(S)
        for j,(mk,n) in enumerate((('o','X runs'),('s','Z runs'))): B.scatter([a[j] for *_,a,b in w],[b[j] for *_,a,b in w],s=42,color=cl,marker=mk,edgecolor='white',linewidth=.8,label=f'{l}, {n}',zorder=3)
        print(S,[(p,q,k,(a*1e4).round(1).tolist(),(b*1e4).round(1).tolist()) for p,q,k,a,b in w])
    B.set(xscale='log',yscale='log',xlim=lim,ylim=lim,xlabel='chance per round of the first kind of error',ylabel='chance per round of the second kind',title='A swap makes two errors equally often'); tk=[3e-4,1e-3,3e-3,1e-2]; lb=['0.03 %','0.1 %','0.3 %','1 %']; B.set_xticks(tk,lb); B.set_yticks(tk,lb); B.minorticks_off(); B.set_aspect('equal'); B.legend(loc='upper left',handletextpad=.3,borderaxespad=.2,fontsize=9)
    fig.savefig(out)
if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else 'groups.png')
