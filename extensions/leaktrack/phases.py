"""The learned chance that a leaked data qubit flips its neighbour check, X against Z runs (independent shots). phases.py x.pkl z.pkl [min leaked share]"""
import json
import sys; from absent import *
def table(S,b,f,rs=(10,20)):
    fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); z=pickle.load(open(f,'rb')); pv,M,cl=loadA(S,b,list(rs),z,fit,'absent'); pr=pv.o; co={q:tuple(int(v) for v in a) for q,a in circ(S,b,rs[0]).get_final_qubit_coordinates().items()}; o={}
    for k,s in cl.items():
        i=pr.ki.get(k)
        if i is None or k[1][0]!='b' or all(x[0] for x in s): continue
        q=k[0]; sh=pr.b[q]/(pr.b[q]+pr.d[q]); par=[pv.h[e]*pr.b[pv.nu+e]/pr.d[q] for e,g in enumerate(z['ev']) if M[rs[0]].ids[q]==g[0]]; o[co[int(M[rs[0]].ids[q])],tuple(int(round(v)) for v in k[2:])]=(float(pr.t[i].mean()) if 0 else float((pr.t[i][0,0]*0+pr.t[i][:, :].mean())),sh+sum(par))
    return o
if __name__=='__main__':
    A,B=table('sample_11','X',sys.argv[1]),table('sample_11','Z',sys.argv[2]); mn=float(sys.argv[3]) if len(sys.argv)>3 else .004; k=[x for x in A if x in B and min(A[x][1],B[x][1])>mn]; a,b=np.array([A[x][0] for x in k]),np.array([B[x][0] for x in k]); from scipy.stats import pearsonr
    print('chances',len(k),'correlation X against Z',pearsonr(a,b),'rms difference %.3f'%np.sqrt(((a-b)**2).mean()))
    for x in sorted(k,key=lambda x:-A[x][1]): print(x[0],'check',x[1],'X %.2f Z %.2f'%(A[x][0],B[x][0]),'leaked share %.3f'%A[x][1],'phase/pi if sin^2(phase/2): %.2f'%(2/np.pi*np.arcsin(np.sqrt((A[x][0]+B[x][0])/2))))
    json.dump([[list(x[0]),list(x[1]),A[x][0],B[x][0],A[x][1],B[x][1]] for x in k],open('innov/phases.json','w'))
