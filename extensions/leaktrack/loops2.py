import sys,pickle,numpy as np
z=pickle.load(open(sys.argv[1],'rb')); mech=z['mech']; ck=z['ck']; xyz=z['xyz']; t=z['t']; n=z['n']; mp=z['mp']
pos=np.array([[round(q[0]),round(q[1])] for q in xyz]).astype(int); nd=np.array([len(x[0]) for x in mech]); T0=np.array([min(t[d] for d in x[0]) for x in mech]); T1=np.array([max(t[d] for d in x[0]) for x in mech])
def kind(j):
    d=mech[j][0]; ty={pos[i,0]%2 for i in d}; 
    if ck[j][0]=='x' : return 'pair'
    if len(d)==1: return 'one'
    if len(d)==2 and len(ty)==1: return 'time' if (pos[d[0]]==pos[d[1]]).all() else ('space' if t[d[0]]==t[d[1]] else 'diag')
    if len(d)==2: return 'mix2'
    return '%d'%len(d)
kd=np.array([kind(j) for j in range(len(mech))]); H={}
for w,rec in z['res'].items():
    A=[]
    for i,l,f,e,cnt,ix,pv,br in rec:
        p=[dict(zip(a,b)) for a,b in zip(ix,pv)]; u=set(p[0])|set(p[1]); s=[j for j in u if abs(p[0].get(j,0)-p[1].get(j,0))>.4]; n0=sum(p[0].get(j,0)>p[1].get(j,0) for j in s); n1=len(s)-n0
        if not s: A.append((i,l,f,e,cnt,0,0,0,0,{} ,[],np.nan)); continue
        a,b=min(T0[j] for j in s),max(T1[j] for j in s); K={}
        for j in s: K[kd[j]]=K.get(kd[j],0)+1
        A.append((i,l,f,e,cnt,n0,n1,b-a+1,a,K,s,sum(p[0].values())))
    H[w]=A
for w,A in H.items():
    A1=[a for a in A if a[5]+a[6]>0]; print(w,'hard',len(A),'with a clear chain',len(A1),'| events in chain',np.bincount([a[5]+a[6] for a in A1],minlength=12)[:12],'| rounds covered',np.bincount([a[7] for a in A1],minlength=11)[:11],'| start round',np.bincount([a[8] for a in A1],minlength=11)[:11],'| detections %.1f'%np.mean([a[4] for a in A]))
def cmp(f,name):
    c={}
    for w,A in H.items():
        for a in A:
            for k in f(a): c.setdefault(k,{'real':0,'model':0})[w]+=1
    print(name); 
    for k,v in sorted(c.items(),key=lambda x:-(x[1]['real']+x[1]['model']))[:40]: print('   ',k,v['real'],v['model'],'ratio %.2f +- %.2f'%(v['real']/max(v['model'],1),v['real']/max(v['model'],1)*np.sqrt(1/max(v['real'],1)+1/max(v['model'],1))))
cmp(lambda a:[(min(a[5],a[6]),max(a[5],a[6]))],'events in the two halves of the chain')
cmp(lambda a:[a[7]],'rounds covered'); cmp(lambda a:[k for k,v in a[9].items() for _ in range(v)],'kinds of events in the chain')
cmp(lambda a:['%s'%(sorted(a[9].items()))],'composition')
