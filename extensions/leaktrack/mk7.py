"""lt7.cpp = lt6.cpp plus births in the middle of a round: a helper qubit c (parent p) carries the kicks of the rest of that round, and p is leaked from the next round on (H[c][p] = 1)."""
s=open('lt6.cpp').read()
def rep(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
rep('const int *ms,*ps; const uint8_t*raw;','const int *ms,*ps,*par; const uint8_t*raw;')
rep('M.ms=ip[k++];M.ps=ip[k++];','M.ms=ip[k++];M.ps=ip[k++];M.par=ip[k++]; // par[q] = parent of a helper qubit, -1 otherwise')
rep('std::vector<double> QF(nq*F),QL(nq*(R+1));','std::vector<double> QF(nq*F),QL(nq*(R+1)),Q0(nq*(R+1));')
rep('for(int q=0;q<nq;q++){ double l=1; const int last=R-1;','for(int q=0;q<nq;q++){ if(M.par[q]>=0)continue; double l=1; const int last=R-1;')
rep('if(C.lag<0){ QL[q*(R+1)+last]=1; for(int r=last-1;r>=0;r--){l=bk(r+1,l);QL[q*(R+1)+r]=std::pow(l,C.alpha);} }','if(C.lag<0){ QL[q*(R+1)+last]=Q0[q*(R+1)+last]=1; for(int r=last-1;r>=0;r--){l=bk(r+1,l);Q0[q*(R+1)+r]=l;QL[q*(R+1)+r]=std::pow(l,C.alpha);} }')
rep('''l=bk(k,l);QL[q*(R+1)+r]=std::pow(l,C.alpha);} }
''','''l=bk(k,l);QL[q*(R+1)+r]=std::pow(l,C.alpha);} }
        for(int c=0;c<nq;c++){ const int q=M.par[c]; if(q<0)continue; const int last=R-1; auto em=[&](int r){double e=1;int a=q*R+r;for(int x=M.gptr[a];x<M.gptr[a+1];x++)if(M.gnew[x])e*=ratio(x);return e;}; auto bk=[&](int r,double l){double t=M.pD[q*R+r];return clampd((1-t)*em(r)*l+t,1e-3,1e6);};
          for(int r=0;r<R;r++){ double l=1; if(r<last&&C.lag!=0){ if(C.lag<0)l=Q0[q*(R+1)+r+1]; else for(int k=std::min(last,r+C.lag);k>r+1;k--)l=bk(k,l); l=clampd(em(r+1)*l,1e-3,1e6); } QL[c*(R+1)+r]=std::pow(l,C.alpha); } }
''')
rep('if(L)tp.open(BIRTH,k,n);','if(L)tp.open(BIRTH,k,n); bool zero=false;')
rep('B.w[x]=w0*st; B.s[x]=s0*st; }','B.w[x]=w0*st; B.s[x]=s0*st; if(!(st>0))zero=true; }')
rep('if(L)tp.close(); shrink(); }\n        for(int m=M.mptr[i]','if(L)tp.close(); if(zero){keep(0,false);B.index(B.n);} shrink(); }\n        for(int m=M.mptr[i]')
s=s.replace('void lt6(','void lt7('); open('lt7.cpp','w').write(s)
p=open('lt6.py').read()
def r2(a,b,n=1):
    global p
    assert p.count(a)==n,(p.count(a),a); p=p.replace(a,b)
r2("lib('lt6')","lib('lt7')",2); r2('class LT6(LT3)','class LT7(LT3)'); r2('L5.lt6(','L5.lt7('); r2('I=s.ip3+[s.ms,s.ps]','I=s.ip3+[s.ms,s.ps,s.par]'); r2('wrapper around lt6.cpp: beam','wrapper around lt7.cpp: leak births in the middle of a round, beam')
open('lt7.py','w').write(p)
# builder: decision and forget steps that respect parent and helper
q=open('lt2.py').read(); a='''            F=1; byq={}
            for (q,r),L in lead.items(): byq.setdefault(q,{})[r]=L
'''
assert q.count(a)==1
if 'parent' not in q:
    q=q.replace('def __init__(s, nd, mech, grp, nq, R, lay, pL, tau, compat=False):','def __init__(s, nd, mech, grp, nq, R, lay, pL, tau, compat=False, parent=None):')
    q=q.replace(a,a+'''            if parent: # helper c of parent p: p decides round r before c does, c decides round r before p decides round r+1
                fst={}; 
                for q,d in byq.items():
                    b={}; nx=nd
                    for r in range(R-1,-1,-1):
                        if d.get(r): nx=min(nx,d[r][0])
                        if nx<nd: b[r]=nx
                    fst[q]=b
                kids={}; [kids.setdefault(p,[]).append(c) for c,p in parent.items()]
                for p,cs in kids.items():
                    nx=nd
                    for r in range(R-1,-1,-1):
                        nx=min([nx]+[fst[x][r] for x in [p]+cs if r in fst.get(x,{})]); 
                        if nx<nd: fst[p][r]=nx
                    for c in cs:
                        for r in list(fst[c]): fst[c][r]=min(fst[c][r],fst[p].get(r+1,nd))
                for q,d in byq.items():
                    b=fst[q]; bp=fst[parent[q]] if q in parent else {}; e={r:max((d.get(r) or [0])+[b[r],b.get(r+1,0),bp.get(r+1,0)]) for r in b}
                    for r in b: birth[b[r]].append((q,r)); exp[e[r]].append((q,r)); F=max(F,1+sum(1 for x in b if x>r and b[x]<=e[r]))
                byq={}
''')
    open('lt2.py','w').write(q)
