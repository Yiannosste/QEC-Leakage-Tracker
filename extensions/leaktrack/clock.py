"""Errors that follow a clock. A stray swap of two qubits depends on the phase between them, and this phase turns by the same angle in every round.
So the rate of such an error goes up and down with the round number, in the same way in every shot. Here every error class gets one factor per round, next to its mean rate.
The factors are learned without labels: count how often the class happens in every round (posterior counts of the sweep) and shrink the profile towards flat, as much as the counting noise asks for."""
import numpy as np
def bulk(k): return k if k[0]=='x' else (('b',0),)+tuple(k[1:])
def when(m):
    if not hasattr(m,'_when'): m._when=np.array([int(m.xyz[list(d),2].min()) for d,o,p in m.mech])
    return m._when
def factor(m,table):
    """one factor per mechanism of the model m. The first three rounds have their own classes, so they keep factor 1"""
    f=np.ones(len(m.mech)); t=when(m)
    for j,k in enumerate(m.ck):
        if k[0]!='x' and k[0][0]=='s': continue
        x=table.get(bulk(k))
        if x is not None and t[j]<len(x): f[j]=x[t[j]]
    return f
def wrap(pv,table):
    """from now on pv.args returns the rates with the clock"""
    if not hasattr(pv,'_args0'): pv._args0=pv.args
    pv.table=table; C={}
    def args(m,r):
        a=pv._args0(m,r)
        if id(m) not in C: C[id(m)]=factor(m,table)
        f=C[id(m)][:len(a['mp'])]
        for k in ('mp','mp1'): a[k]=np.clip(a[k]*f,1e-9,.45)
        return a
    pv.args=args; return pv
def shrink(N,E,strict=2.):
    """N: counts per round, E: expected counts with a flat rate. Empirical Bayes: how much does the rate really vary beyond the counting noise?"""
    g=E>0; N,E=N[g],E[g]; s2=(E**2).sum(); V=((N-E)**2-N).sum()/s2; sd=np.sqrt((2*E**2+E).sum())/s2; v=max(0.,V-strict*sd); M=np.ones(len(g))
    if v>0: k=1/v; M[g]=(N+k)/(E+k); M[g]/=(M[g]*E).sum()/E.sum()
    return M,v,V/sd
