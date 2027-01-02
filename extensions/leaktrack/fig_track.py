from figstyle import *; import pickle,sys
z=pickle.load(open('track1.pkl','rb')); s=next(x for x in z['shots'] if x['i']==int(sys.argv[1] if len(sys.argv)>1 else 151)); X=z['X']; q=np.array(z['co'][s['q']]); R=len(s['truth'])
sp=sorted({(a,b) for a,b,_ in X},key=lambda v:(np.hypot(v[0]-q[0],v[1]-q[1]),v)); near=[v for v in sp if np.hypot(v[0]-q[0],v[1]-q[1])<1.5]; y={v:i for i,v in enumerate(sp)}
f,ax=plt.subplots(2,1,figsize=(8.2,5.4),sharex=True,gridspec_kw=dict(height_ratios=[2.6,1],hspace=.12)); t=np.nonzero(s['truth'])[0]
for a in ax: a.axvspan(t[0]-.5,t[-1]+.5,color='#257de0',alpha=.10,lw=0,zorder=0)
on=np.nonzero(s['det'])[0]; P=np.array([(X[i][2],y[tuple(X[i][:2])],tuple(X[i][:2]) in near) for i in on],float); k=P[:,2]>0
ax[0].scatter(P[~k,0],P[~k,1],s=20,color='#b5b5b5',zorder=3,label='detection event, other checks'); ax[0].scatter(P[k,0],P[k,1],s=34,color=C['blind'],zorder=3,label='detection event, checks next to the qubit')
ax[0].axhline(len(near)-.5,color='#c9c9c9',lw=.8); ax[0].invert_yaxis(); ax[0].set_ylabel('checks, nearest first'); ax[0].set_yticks([]); ax[0].grid(False); ax[0].legend(loc='upper center',bbox_to_anchor=(.5,1.13),ncol=2,fontsize=9,handletextpad=.2)
ax[1].plot(range(R),s['post'],color=C['ours'],zorder=3); ax[1].set_ylim(-.05,1.08); ax[1].set_yticks([0,.5,1],['0','50 %','100 %']); ax[1].set_ylabel('P(leaked),\nfrom the syndrome'); ax[1].set_xlabel('round'); ax[1].set_xlim(-1,R+.5); ax[1].text((t[0]+t[-1])/2,.42,'the qubit is really leaked',ha='center',color=C['ink2'],fontsize=9)
f.savefig('fig/track.png'); print(s['q'],t[0],t[-1],s['llr'],s['llr0'],s['label'])
