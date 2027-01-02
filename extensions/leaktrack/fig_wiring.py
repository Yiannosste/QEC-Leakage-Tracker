"""Figure: check qubits far apart that answer wrong in the same round lie on one diagonal of the chip.
fig_wiring.py map.json out.png numbers.json label=file.json ..
Only raw detection events, no model and no labels. All files come from fardir.py, the first one gives the map"""
from figstyle import *; import sys,json
def main(f,out,js,rows):
    R=json.load(open(f)); ch=np.array(R['checks']); N=len(ch); d=np.hypot(*(ch[:,None]-ch[None]).transpose(2,0,1)); S=np.array(R['same']); z=S/np.array(R['error'])
    L=np.argwhere((np.triu(np.ones((N,N)),1)>0)&(d>4.1)&(z>6)); a1=np.array([abs((ch[j]-ch[i]).sum()) for i,j in L]); a2=np.array([abs((ch[j]-ch[i])[0]-(ch[j]-ch[i])[1]) for i,j in L]); far={k:[(z[i,j]>3) for i in range(N) for j in range(i+1,N) if d[i,j]>4.1 and (ch[j]-ch[i])[0]==sg*(ch[j]-ch[i])[1]] for k,sg in (('one_diagonal',-1),('other_diagonal',1))}; cnt=dict(total=len(L),same_x_plus_y=int((a1==0).sum()),same_x_minus_y=int((a2==0).sum()),closer_to_x_plus_y=int((a1<a2).sum())); print('pairs more than 4.1 sites apart with z > 6:',cnt)
    fig,ax=plt.subplots(1,2,figsize=(10.8,4.6),gridspec_kw=dict(width_ratios=[1,.86],wspace=.5)); A=ax[0]; A.set_anchor('N')
    x0,y0=ch.min(0); x1,y1=ch.max(0); D=np.array([(x,y) for x in range(x0,x1+1) for y in range(y0,y1+1) if (x+y)%2 and sum(1 for k in ch if abs(k[0]-x)+abs(k[1]-y)==1)>=2]); A.scatter(*D.T,s=14,color='#d4d4d4',zorder=1)
    for k in np.argsort(-a1):
        i,j=L[k]; a,b=ch[i],ch[j]; on=a1[k]==0; A.plot([a[0],b[0]],[a[1],b[1]],color=C['ours'] if on else '#b9b9b9',lw=3.2 if on else 1.3,solid_capstyle='round',zorder=3 if on else 2)
    A.scatter(*ch.T,s=42,color='white',edgecolor=C['ink'],linewidth=1.1,marker='s',zorder=4); A.plot([],[],color=C['ours'],lw=3.2,label='on the same diagonal (%d pairs)'%cnt['same_x_plus_y']); A.plot([],[],color='#b9b9b9',lw=1.3,label='other pairs (%d), none on the other diagonal'%(len(L)-cnt['same_x_plus_y']))
    A.set(aspect='equal',title='Willow, d = 7: checks more than 4 sites\napart that fire together too often'); A.axis('off'); A.legend(loc='upper left',bbox_to_anchor=(0,.01),fontsize=9,borderaxespad=0,handletextpad=.6)
    B=ax[1]; B.set_anchor('N'); J=[]
    for name,g in rows:
        G={(x['dx'],x['dy']):x for x in json.load(open(g))['by_displacement']}; v={sg:(1e5*G[3,sg*3]['same'],1e5*G[3,sg*3]['se']) for sg in (-1,1)}
        J.append(dict(data=name,one_diagonal=[round(x,2) for x in v[-1]],other_diagonal=[round(x,2) for x in v[1]])); print(J[-1])
    y=np.arange(len(J))[::-1]
    for k,u in zip(y,J): B.plot([u['other_diagonal'][0],u['one_diagonal'][0]],[k,k],color='#dcdcdc',lw=2,zorder=1)
    for key,col,mk,lb in (('one_diagonal',C['ours'],'o','along one diagonal'),('other_diagonal',C['blind'],'s','along the other diagonal')):
        v=np.array([u[key] for u in J]); B.errorbar(v[:,0],y,xerr=v[:,1],fmt=mk,color=col,ms=7.5,mec='white',mew=.8,elinewidth=1.3,capsize=0,zorder=3,label=lb)
    B.set_yticks(y,[u['data'] for u in J]); B.tick_params(axis='y',length=0,labelcolor=C['ink']); B.grid(axis='y',visible=False); B.axvline(0,color='#c9c9c9',lw=1,zorder=0); B.set_ylim(-.6,len(J)-.4); B.set(xlabel='extra coincidences per pair and 100 000 rounds',title='Two checks 4.2 sites apart:\nthe same direction in every data set'); B.legend(loc='upper right',bbox_to_anchor=(1,.9),fontsize=9)
    fig.savefig(out); json.dump(dict(note='coincidences of detections of two check qubits in the same round above chance, minus the same count four rounds apart (slow drift). three steps along a diagonal = 4.2 sites. raw detection events only',three_steps=J,willow_d7_pairs_beyond_4_sites_z6=cnt,willow_d7_pairs_beyond_4_sites_z3={k:dict(pairs=len(v),z_above_3=int(sum(v))) for k,v in far.items()}),open(js,'w'),indent=1)
if __name__=='__main__': a=sys.argv[1:]; main(a[0],a[1],a[2],[tuple(x.rsplit('=',1)) for x in a[3:]])
