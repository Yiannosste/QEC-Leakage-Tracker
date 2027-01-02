"""Everything the decoder learned about leaking gates and leaked qubits on the 72-qubit chip, d=5, in one file. gatejson.py out.json"""
import sys,json; from fig_gates import *
def main(out):
    A,B=load('sample_11','X','innov/g_x1.pkl'),load('sample_11','Z','innov/g_z1.pkl'); C7,D7=load('sample_07','X','innov/g_x7.pkl'),load('sample_07','Z','innov/g_z7.pkl'); f=lambda v:float('%.3g'%v)
    row=lambda g,U,V:dict(leaking_qubit=list(g[0]),partner=list(g[1]),gate_layer=int(g[2]),rate_X=f(U[g][0]),rate_Z=f(V[g][0]),stays_leaked_X=f(U[g][1]),stays_leaked_Z=f(V[g][1]))
    k=sorted([g for g in A if g in B],key=lambda g:-A[g][0]*B[g][0]); k7=sorted([g for g in C7 if g in D7],key=lambda g:-C7[g][0]*D7[g][0]); a=np.array([A[g][0] for g in k]); b=np.array([B[g][0] for g in k]); m=(a>1e-5)|(b>1e-5)
    o=dict(note='72-qubit chip, patch d5_at_q5_5, learned without labels from detection events of shots 0..19999, runs with 10, 20, 30 and 50 rounds. rate = chance per round that the gate leaves the first qubit leaked. All 112 candidates start at 1e-4. Data qubits have x+y even',
      no_leakage_removal=dict(run='sample_11',candidates=len(k),rank_correlation_X_Z=round(float(spearmanr(a,b)[0]),3),rank_correlation_above_1e5=round(float(spearmanr(a[m],b[m])[0]),3),candidates_above_1e5=int(m.sum()),share_of_top_gate=[round(float(a.max()/a.sum()),3),round(float(b.max()/b.sum()),3)],gates=[row(g,A,B) for g in k]),
      with_leakage_removal=dict(run='sample_07',candidates_left_after_screening=len(k7),gates=[row(g,C7,D7) for g in k7]),
      flip_chance_of_a_neighbour_check_while_the_data_qubit_is_leaked=[dict(data_qubit=q,check=[int(v) for v in c[:2]],X=round(x,3),Z=round(z,3),share_of_time_leaked_X=round(sx,4),share_of_time_leaked_Z=round(sz,4)) for q,c,x,z,sx,sz in json.load(open('innov/phases.json'))])
    json.dump(o,open(out,'w'),indent=1); print({k:v for k,v in o['no_leakage_removal'].items() if k!='gates'}); print(o['no_leakage_removal']['gates'][:3]); print(o['with_leakage_removal']['gates'][:3])
if __name__=='__main__': main(sys.argv[1])
