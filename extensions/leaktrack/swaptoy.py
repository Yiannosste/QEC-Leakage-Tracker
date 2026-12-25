"""Toy model of the clock: two data qubits with a weak stray exchange and slightly different frequencies. In every round both get the same X pulses at regular times (echo).
Which double errors appear, and how does their rate depend on the round? Exact 4x4 matrices, no fit.   swaptoy.py"""
import numpy as np
from scipy.linalg import expm
P={'I':np.eye(2,dtype=complex),'X':np.array([[0,1],[1,0]],complex),'Y':np.array([[0,-1j],[1j,0]]),'Z':np.diag([1.+0j,-1])}
XX=np.kron(P['X'],P['X']); N=[a+b for a in 'IXYZ' for b in 'IXYZ']; Q=np.array([np.kron(P[a[0]],P[a[1]]) for a in N])
up=np.array([[0,1],[0,0]],complex); S=np.kron(up,up.conj().T)                                   # moves one excitation from qubit 2 to qubit 1
def rounds(D,g,pulses,on=(0.,1.),n=40,m=400):
    """error probabilities per round (rounds x 16). D: frequency difference in turns per round, g: coupling, pulses: times of the X pulses inside a round, on: when the coupling acts"""
    R=np.zeros((n,16)); t=(np.arange(m)+.5)/m; w=(t>=on[0])&(t<on[1])
    for r in range(n):
        U=np.eye(4,dtype=complex); F=np.eye(4,dtype=complex); k=0; ps=sorted(pulses)
        for i in range(m):
            while k<len(ps) and ps[k]<=t[i]: U=XX@U; F=XX@F; k+=1
            if w[i]: h=np.exp(2j*np.pi*D*(r+t[i]))*S; U=expm(-1j*g*(h+h.conj().T)/m)@U
        E=F.conj().T@U; R[r]=np.abs(np.einsum('kij,ji->k',Q,E)/4)**2                                 # error left after the wanted pulses are taken out
    return R
def show(name,R):
    a={x:100*R[:,N.index(x)] for x in ('XX','YY','XY','YX','ZZ')}; A=a['XX']+a['YY']; B=a['XY']+a['YX']; big=A if A.mean()>B.mean() else B; f=np.fft.rfft(big-big.mean(),4096); k=np.argmax(np.abs(f)); 
    print(f"{name}: mean % per round "+' '.join(f'{x} {a[x].mean():.4f}' for x in a)+f" | larger family: min {big.min():.4f} max {big.max():.4f}, main period {4096/k:.2f} rounds, families {max(A.mean(),B.mean())/max(1e-9,min(A.mean(),B.mean())):.1f} : 1")
if __name__=='__main__':
    T=lambda D:1/(abs(2*D-round(2*D)) or 1e-9)
    for D in (37.16,120.03):
        print(f'\nfrequency difference {D} turns per round, so 2D gives a period of {T(D):.2f} rounds')
        show('no pulses, coupling on for a short moment',rounds(D,3.,[],on=(.5,.502)))
        show('no pulses, coupling always on',rounds(D,6.,[]))
        show('one echo in the middle, always on',rounds(D,6.,[.5]))
        for k in (8,16): show(f'{k} regular pulses, always on',rounds(D,6.,(np.arange(k)+.5)/k))
    D=37.16; k=74                                                                                 # pulses at twice the frequency difference: every pulse flips the sign just when the phase does
    print('\npulse spacing that fits the frequency difference'); show('74 regular pulses',rounds(D,.2,(np.arange(k)+.5)/k,m=1480))
