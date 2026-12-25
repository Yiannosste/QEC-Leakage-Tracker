// Leak-tracking decoder, fast version. Forward sum over (open parities, logical bit, leaked qubits), kept to the best K states.
// W = number of 64-bit words of the residual (last bit = logical). The beam is a structure of arrays and is updated in place:
// a mechanism with odds o adds o*w(x) to state x^m, so only the flipped copies that pass the threshold touch the hash table.
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <omp.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
typedef uint64_t u64; typedef unsigned __int128 u128;
struct Model{ int nd,nm,nq,R,F; // steps = detectors in elimination order; F = rounds of leak flags kept per qubit
  const int *slot,*mptr,*dptr,*dlist,*mobs;            // mechanisms grouped by their first step
  const int *bptr,*bq,*br;                             // leak birth / survival decisions (qubit, round) taken at each step
  const int *pptr,*pq,*pr,*vptr,*vlist,*vobs;          // pivots: kick vectors whose leading detector is this step
  const int *eptr,*eq,*er;                             // leak flags (qubit, round) that can be forgotten after each step
  const int *optr,*olist;                              // detectors that open at each step
  const int *tptr,*tlist;                              // mechanisms touching each detector, ascending
  const int *uptr,*uj,*ut;                             // look-ahead updates: detector uj, last used entry ut of tlist (-1 = none)
  const int *lay;                                      // layer of each step
  const int *gptr,*glist,*gnew; const int *dpos;                        // leads of each (q,r) group; gnew = 1 if the lead is not a lead of (q,r-1)
  const double *mp,*pL,*tau; };
struct Cfg{ int K,la,maxleak,guide,lag,sched; double delta,kappa,alpha,alpha2,dcut; };
static inline double clampd(double x,double a,double b){return x<a?a:(x>b?b:x);}
static u64 sm(u64&x){u64 z=(x+=0x9E3779B97F4A7C15ULL);z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;return z^(z>>31);}
template<int W> struct Beam{
  int n=0,cap=0; std::vector<u64> A[W],P[W],h; std::vector<double> w,s; std::vector<u128> lk; std::vector<int> idx; u64 mask=0;
  void reserve(int c){ c+=8; if(c<=cap)return; cap=std::max(c,cap*2); for(int k=0;k<W;k++){A[k].resize(cap);P[k].resize(cap);} h.resize(cap);w.resize(cap);s.resize(cap);lk.resize(cap); }
  void index(int m){ u64 c=256; while(c<(u64)m*4)c*=2; if(idx.size()<c)idx.resize(c); mask=c-1; std::memset(idx.data(),0xff,c*sizeof(int)); for(int i=0;i<n;i++)put(i); }
  inline void put(int i){u64 p=h[i]&mask;while(idx[p]>=0)p=(p+1)&mask;idx[p]=i;}
  inline int find(u64 k)const{u64 p=k&mask;while(idx[p]>=0){if(h[idx[p]]==k)return idx[p];p=(p+1)&mask;}return -1;}
  inline void room(int extra){ reserve(n+extra+8); if((u64)(n+extra)*2>mask+1)index(n+extra); }
  inline int push(const Beam&B,int i){ int j=n++; for(int k=0;k<W;k++){A[k][j]=B.A[k][i];P[k][j]=B.P[k][i];} h[j]=B.h[i];w[j]=B.w[i];s[j]=B.s[i];lk[j]=B.lk[i]; return j; }
};
static inline int nl(u128 l){int n=0;while(l){n++;l>>=16;}return n;}   // entries of 16 bits: (q+1)<<F | flags, sorted by q
static inline u128 lput(u128 l,int e,int F){u128 out=0;int sh=0;bool done=false;while(l){int x=(int)(l&0xffff);l>>=16;if(!done&&(e>>F)<(x>>F)){out|=(u128)e<<sh;sh+=16;done=true;}out|=(u128)x<<sh;sh+=16;}if(!done)out|=(u128)e<<sh;return out;}

template<int W> static void run(const Model&M,const Cfg&C,int nshots,const uint8_t*syn,const float*gl,double*llr,double*logev,double*work,int threads){
  const int nd=M.nd,nm=M.nm,nq=M.nq,F=M.F,R=M.R,K=C.K,LB=64*W-1; const int np=M.pptr[nd];
  std::vector<double> odds(nm); double lz=0; for(int m=0;m<nm;m++){odds[m]=M.mp[m]/(1-M.mp[m]);lz+=std::log1p(-M.mp[m]);}
  for(int k=0;k<M.bptr[nd];k++)if(M.pL[M.bq[k]]>0)lz+=std::log1p(-M.pL[M.bq[k]]);
  u64 sd=12345; std::vector<u64> zs(64*W),zl(nq*F); for(auto&x:zs)x=sm(sd); for(auto&x:zl)x=sm(sd);
  std::vector<u64> mm(nm*W),zm(nm),vm(std::max(np,1)*W),zv(std::max(np,1));
  auto mk=[&](const int*l,int n,int obs,u64*a,u64&z){for(int k=0;k<W;k++)a[k]=0;z=0;for(int k=0;k<n;k++){int sl=M.slot[l[k]];a[sl>>6]^=1ULL<<(sl&63);z^=zs[sl];}if(obs){a[W-1]^=1ULL<<63;z^=zs[LB];}};
  for(int m=0;m<nm;m++)mk(M.dlist+M.dptr[m],M.dptr[m+1]-M.dptr[m],M.mobs[m],&mm[m*W],zm[m]);
  for(int p=0;p<np;p++)mk(M.vlist+M.vptr[p],M.vptr[p+1]-M.vptr[p],M.vobs[p],&vm[p*W],zv[p]);
  bool anyleak=false; for(int q=0;q<nq;q++)anyleak|=M.pL[q]>0;
  const int fm=(1<<F)-1;
  #pragma omp parallel num_threads(threads)
  { Beam<W> B,N; std::vector<double> f(nd),g(nd),gg(nd),gi(nd),sfx(M.tptr[nd]+1),tot0(nd),term(M.dptr[nm]),sc; std::vector<int> out,par; std::vector<double> val,dw;
    std::vector<double> QF(nq*F),QL(nq*(R+1)); std::vector<u64> QM(nq*F*W); std::vector<int> dec(nq); std::vector<char> isopen(nd); double fs[64*W],fi[64*W];
    // position of each (mechanism, detector) pair inside tlist, to turn per mechanism products into per detector suffix sums
    #pragma omp for schedule(dynamic,4)
    for(int sh=0;sh<nshots;sh++){ const uint8_t*s=syn+(size_t)sh*nd; const float*G=gl?gl+(size_t)sh*nq*R:nullptr; double nwork=0;
      // look-ahead odds f[i]: chance that some mechanism flips i, given the observed neighbours (damped fixed point)
      for(int i=0;i<nd;i++){double q=0;for(int t=M.tptr[i];t<M.tptr[i+1];t++)q+=odds[M.tlist[t]];f[i]=std::min(q,0.5);}
      auto prod=[&](){ for(int i=0;i<nd;i++){gg[i]=s[i]?1.0/std::max(f[i],1e-4):f[i];gi[i]=1.0/gg[i];} for(int m=0;m<nm;m++){double w=odds[m];for(int k=M.dptr[m];k<M.dptr[m+1];k++)w*=gg[M.dlist[k]];term[m]=w;} };
      for(int it=0;it<C.la;it++){ prod(); for(int i=0;i<nd;i++){double q=0;for(int t=M.tptr[i];t<M.tptr[i+1];t++)q+=term[M.tlist[t]];g[i]=clampd(q*gi[i],1e-5,0.9);} for(int i=0;i<nd;i++)f[i]=std::sqrt(f[i]*g[i]); }
      prod(); for(int i=0;i<nd;i++){double q=0;for(int t=M.tptr[i+1]-1;t>=M.tptr[i];t--){sfx[t]=q*gi[i];q+=term[M.tlist[t]];}tot0[i]=q*gi[i];}
      // leak guide: odds of the next rounds given "leaked" against "not leaked" (backward recursion per qubit)
      const bool g1=C.guide==1&&anyleak;
      if(g1){ for(int q=0;q<nq;q++){ double t=1/M.tau[q],L=1; int last=R-1;
          auto em=[&](int r,bool onlynew){double e=1;int a=q*R+r;for(int x=M.gptr[a];x<M.gptr[a+1];x++){if(onlynew&&!M.gnew[x])continue;int j=M.glist[x];e*=0.5/(s[j]?clampd(f[j],1e-3,0.9):1.0);}return e;};
          if(C.lag<0){ QL[q*(R+1)+last]=1; for(int r=last-1;r>=0;r--){L=(1-t)*em(r+1,true)*L+t;L=clampd(L,1e-3,1e6);QL[q*(R+1)+r]=std::pow(L,C.alpha);} }
          else for(int r=0;r<R;r++){L=1;for(int k=std::min(last,r+C.lag);k>r;k--)L=clampd((1-t)*em(k,true)*L+t,1e-3,1e6);QL[q*(R+1)+r]=std::pow(L,C.alpha);} }
        std::fill(QF.begin(),QF.end(),1.0);std::fill(QM.begin(),QM.end(),0);std::fill(dec.begin(),dec.end(),-1); std::fill(isopen.begin(),isopen.end(),0); }
      B.reserve(8*K+64); N.reserve(8*K+64); B.n=1; for(int k=0;k<W;k++){B.A[k][0]=0;B.P[k][0]=0;} B.h[0]=0;B.lk[0]=0;B.w[0]=1;B.s[0]=1; B.index(1);
      u64 O[W]; for(int k=0;k<W;k++)O[k]=0; for(int k=0;k<64*W;k++)fs[k]=fi[k]=1; double lev=0; int curr=0; bool dead=false;
      auto setQ=[&](int q,int r,int step){ int a=q*F+r%F; double e=1; for(int k=0;k<W;k++)QM[a*W+k]=0; for(int x=M.gptr[q*R+r];x<M.gptr[q*R+r+1];x++){int j=M.glist[x]; if(j<step)continue; if(isopen[j]){int sl=M.slot[j];QM[a*W+(sl>>6)]|=1ULL<<(sl&63);} else e*=0.5/(s[j]?clampd(f[j],1e-3,0.9):1.0);} QF[a]=C.alpha2==1?e:std::pow(e,C.alpha2); };
      auto look=[&](Beam<W>&X,int i)->double{ double r=1; u128 l=X.lk[i];
        if(l){ if(g1){ u64 pm[W]; for(int k=0;k<W;k++)pm[k]=0; while(l){int e=(int)(l&0xffff);l>>=16;int q=(e>>F)-1;for(int b=0;b<F;b++)if(e>>b&1){int a=q*F+b;r*=QF[a];for(int k=0;k<W;k++)pm[k]|=QM[a*W+k];} if(dec[q]>=0&&(e>>(dec[q]%F)&1))r*=QL[q*(R+1)+dec[q]];}
              for(int k=0;k<W;k++){X.P[k][i]=pm[k];int c=__builtin_popcountll(pm[k]);if(c)r*=std::ldexp(1.0,-c);} }
          else if(G)while(l){int e=(int)(l&0xffff);l>>=16;if(e>>(curr%F)&1)r*=G[((e>>F)-1)*R+std::min(curr,R-1)];} }
        for(int k=0;k<W;k++){u64 x=(X.A[k][i]^O[k])&~X.P[k][i]; if(k==W-1)x&=~(1ULL<<63); while(x){int b=__builtin_ctzll(x);x&=x-1;r*=fs[64*k+b];}} return r; };
      auto shrink=[&](){ if(B.n<=4*K)return; sc.assign(B.s.begin(),B.s.begin()+B.n); std::nth_element(sc.begin(),sc.begin()+2*K,sc.end(),std::greater<double>()); double c=sc[2*K]; int j=0; for(int i=0;i<B.n;i++)if(B.s[i]>c){ if(j!=i){for(int k=0;k<W;k++){B.A[k][j]=B.A[k][i];B.P[k][j]=B.P[k][i];}B.h[j]=B.h[i];B.w[j]=B.w[i];B.s[j]=B.s[i];B.lk[j]=B.lk[i];} j++; } B.n=j; B.index(j); };
      auto scale=[&](int sl,double rt){ const int n=B.n; const int k=sl>>6; const u64 bit=1ULL<<(sl&63),o=O[k]; const u64*a=B.A[k].data(),*p=B.P[k].data(); double*S=B.s.data();
        for(int i=0;i<n;i++){ u64 x=(a[i]^o)&~p[i]&bit; S[i]*= x?rt:1.0; } };
      for(int i=0;i<nd&&!dead;i++){
        const int si=M.slot[i];
        for(int x=M.optr[i];x<M.optr[i+1];x++){int j=M.olist[x],sl=M.slot[j]; if(s[j])O[sl>>6]|=1ULL<<(sl&63); fs[sl]=fi[sl]=1; if(g1){isopen[j]=1;for(int p=M.pptr[j];p<M.pptr[j+1];p++)if(M.pr[p]<=dec[M.pq[p]]&&M.pr[p]>dec[M.pq[p]]-F)setQ(M.pq[p],M.pr[p],i);} }
        if(C.sched)for(int x=M.optr[i];x<M.optr[i+1];x++){int j=M.olist[x],sl=M.slot[j]; double v=clampd(tot0[j],1e-6,0.9); if(s[j])scale(sl,v); fs[sl]=v;fi[sl]=1/v;}
        else for(int x=M.uptr[i];x<M.uptr[i+1];x++){int j=M.uj[x],t=M.ut[x],sl=M.slot[j]; double v=j==i?1.0:clampd(t<0?tot0[j]:sfx[t],1e-6,0.9); if(v!=fs[sl]){scale(sl,v/fs[sl]);fs[sl]=v;fi[sl]=1/v;}}
        if(g1)for(int x=0;x<B.n;x++)if(B.lk[x])B.s[x]=B.w[x]*look(B,x);
        double best=0; for(int x=0;x<B.n;x++)best=std::max(best,B.s[x]); double thr=best*C.delta;
        if(C.kappa>0&&B.n>=K){ double mn=best; for(int x=0;x<B.n;x++)mn=std::min(mn,B.s[x]); thr=std::max(thr,C.kappa*mn); }
        for(int k=M.bptr[i];k<M.bptr[i+1];k++){ int q=M.bq[k],r=M.br[k]; double pl=M.pL[q]; if(pl<=0)continue; double o=pl/(1-pl),sv=(1-1/M.tau[q])/(1-pl),rt=(1/M.tau[q])/(1-pl); int cb=r%F,pb=(r+F-1)%F; u64 zc=zl[q*F+cb]; const int n=B.n; B.room(n+8);
          thr/=(1-pl); double gq=1,ub=1; nwork+=n;
          if(g1){ dec[q]=r;setQ(q,r,i); int a=q*F+cb; ub=QF[a]*QL[q*(R+1)+r]; for(int k2=0;k2<W;k2++){u64 y=QM[a*W+k2]; while(y){int b=__builtin_ctzll(y);y&=y-1;ub*=std::max(1.0,0.5*fi[64*k2+b]);}} } else if(G)gq=G[q*R+std::min(curr,R-1)];
          for(int x=0;x<n;x++){ u128 l=B.lk[x]; int e=0,shf=0; if(l){u128 t=l;while(t){if((int)((t&0xffff)>>F)==q+1){e=(int)(t&0xffff);break;}t>>=16;shf+=16;}}
            bool was=r>0&&(e>>pb&1); u128 l2; double c;
            if(!was){ c=o; if(e)l2=l|((u128)1<<(shf+cb)); else { if(nl(l)>=C.maxleak)continue; l2=lput(l,((q+1)<<F)|(1<<cb),F);} } else { c=sv; l2=l|((u128)1<<(shf+cb)); }
            double w0=B.w[x],s0=B.s[x]; if(was){ B.w[x]=w0*rt; B.s[x]=g1?B.w[x]*look(B,x):s0*rt; if(!C.sched&&B.s[x]<thr)B.w[x]=B.s[x]=0; }
            if(!g1&&s0*c*gq<thr)continue; if(g1&&!was&&s0*c*ub<thr)continue;
            int j=B.n; for(int a=0;a<W;a++){B.A[a][j]=B.A[a][x];B.P[a][j]=B.P[a][x];} B.h[j]=B.h[x]^zc; B.lk[j]=l2; B.w[j]=w0*c; B.s[j]=g1?B.w[j]*look(B,j):s0*c*gq; if(B.s[j]<thr)continue; B.n++; B.put(j); }
          shrink(); }
        for(int m=M.mptr[i];m<M.mptr[i+1];m++){ const int n=B.n,k=M.dptr[m+1]-M.dptr[m]; const int*dl=M.dlist+M.dptr[m]; double o=odds[m]; thr/=(1-M.mp[m]); nwork+=n;
          if((int)out.size()<n+16){out.resize(2*n+16);val.resize(2*n+16);par.resize(2*n+16);dw.resize(2*n+16);} int c=0;
          double fo[16],fn[16],rt2[16]; int sll[16]; for(int a=0;a<k;a++){int sl=sll[a]=M.slot[dl[a]]; fo[a]=fi[sl]; if(C.sched){double v=clampd(sfx[M.dpos[M.dptr[m]+a]],1e-6,0.9);rt2[a]=v*fi[sl];fn[a]=v;fs[sl]=v;fi[sl]=1/v;}else{fn[a]=fs[sl];rt2[a]=1;} }
#ifdef __AVX512F__
          { __m512i bv[16],ov[16]; __m512d f0[16],f1[16],f2[16]; int wd[16]; for(int a=0;a<k;a++){int sl=sll[a];wd[a]=sl>>6;bv[a]=_mm512_set1_epi64(1ULL<<(sl&63));ov[a]=_mm512_set1_epi64(O[sl>>6]);f0[a]=_mm512_set1_pd(fn[a]);f1[a]=_mm512_set1_pd(fo[a]);f2[a]=_mm512_set1_pd(rt2[a]);}
            __m512d vo=_mm512_set1_pd(o),vt=_mm512_set1_pd(thr); __m256i id=_mm256_setr_epi32(0,1,2,3,4,5,6,7),i8=_mm256_set1_epi32(8); const bool sch=C.sched;
            for(int x=0;x<n;x+=8,id=_mm256_add_epi32(id,i8)){ __mmask8 lv=n-x>=8?0xff:(__mmask8)((1<<(n-x))-1); __m512d S=_mm512_loadu_pd(&B.s[x]),t=_mm512_mul_pd(S,vo);
              for(int a=0;a<k;a++){ __m512i y=_mm512_loadu_si512(&B.A[wd[a]][x]); __mmask8 u=_mm512_test_epi64_mask(_mm512_xor_si512(y,ov[a]),bv[a]); __m512d fa=_mm512_mask_blend_pd(u,f0[a],f1[a]);
                if(g1){__mmask8 fr=_mm512_testn_epi64_mask(_mm512_loadu_si512(&B.P[wd[a]][x]),bv[a]);t=_mm512_mask_mul_pd(t,fr,t,fa);u&=fr;} else t=_mm512_mul_pd(t,fa); if(sch)S=_mm512_mask_mul_pd(S,u,S,f2[a]); }
              if(sch)_mm512_storeu_pd(&B.s[x],S);
              __mmask8 ok=_mm512_mask_cmp_pd_mask(lv,t,vt,_CMP_GE_OQ); if(ok){_mm512_mask_compressstoreu_pd(&val[c],ok,t);_mm256_mask_compressstoreu_epi32(&out[c],ok,id);c+=__builtin_popcount(ok);} } }
#else
          for(int x=0;x<n;x++){ double S=B.s[x],t=S*o; for(int a=0;a<k;a++){int sl=sll[a],wd=sl>>6;u64 b=1ULL<<(sl&63); if(B.P[wd][x]&b)continue; if((B.A[wd][x]^O[wd])&b){t*=fo[a];S*=rt2[a];}else t*=fn[a];} B.s[x]=S; if(t>=thr){val[c]=t;out[c]=x;c++;} }
#endif
          if(!c)continue; B.room(c+8); const u64*ma=&mm[m*W]; const u64 z=zm[m];
          for(int e=0;e<c;e++){ int x=out[e]; dw[e]=B.w[x]*o; u64 hh=B.h[x]^z; int j=B.find(hh); if(j<0){ j=B.n++; for(int a=0;a<W;a++){B.A[a][j]=B.A[a][x]^ma[a];B.P[a][j]=B.P[a][x];} B.h[j]=hh;B.lk[j]=B.lk[x];B.w[j]=0;B.s[j]=0;B.put(j);} par[e]=j; }
          for(int e=0;e<c;e++){B.w[par[e]]+=dw[e];B.s[par[e]]+=val[e];}
          nwork+=c; shrink(); }
        // close detector i: a leaked qubit with a kick vector led by i fixes its parity for a factor 1/2; the others must already match
        const int wi=si>>6; const u64 bi=1ULL<<(si&63); N.n=0; N.reserve(B.n+16); const int p0=M.pptr[i],p1=M.pptr[i+1]; bool pv=anyleak&&p1>p0; std::vector<int>&pivd=par; int npv=0;
        for(int x=0;x<B.n;x++){ bool uns=((B.A[wi][x]^O[wi])&bi)!=0; u128 l=B.lk[x];
          if(pv&&l){ int act[32],na=0; for(int p=p0;p<p1&&na<32;p++){int q=M.pq[p],b=M.pr[p]%F;u128 t=l;while(t){int e=(int)(t&0xffff);if((e>>F)==q+1){if(e>>b&1)act[na++]=p;break;}t>>=16;}}
            if(na){ if((int)pivd.size()<npv+1)pivd.resize(2*npv+64); pivd[npv++]=x; continue; } }
          if(uns)continue; if(!C.sched&&pv&&l&&B.s[x]<thr)continue; N.push(B,x); }
        if(npv){ // merge only among the pivoted states
          int base=N.n; u64 c2=256; size_t need=0; for(int e=0;e<npv;e++)need+=1; (void)base;
          std::vector<int> list(pivd.begin(),pivd.begin()+npv);
          // expand
          while(c2<need*8)c2*=2; if(N.idx.size()<c2)N.idx.resize(c2); N.mask=c2-1; std::memset(N.idx.data(),0xff,c2*sizeof(int));
          if(g1)for(int p=p0;p<p1;p++){int a=M.pq[p]*F+M.pr[p]%F; if(M.pr[p]<=dec[M.pq[p]]&&M.pr[p]>dec[M.pq[p]]-F)QM[a*W+wi]&=~bi;}
          for(int x:list){ u128 l=B.lk[x]; int act[32],na=0; for(int p=p0;p<p1&&na<32;p++){int q=M.pq[p],b=M.pr[p]%F;u128 t=l;while(t){int e=(int)(t&0xffff);if((e>>F)==q+1){if(e>>b&1)act[na++]=p;break;}t>>=16;}}
            if(na>7)na=7; int nb=1<<(na-1); double wt=B.w[x]*std::ldexp(1.0,-na);
            for(int c=0;c<nb;c++){ u64 a[W],hh=B.h[x]; for(int k=0;k<W;k++)a[k]=B.A[k][x]; for(int y=0;y<na-1;y++)if(c>>y&1){int p=act[y+1];for(int k=0;k<W;k++)a[k]^=vm[p*W+k];hh^=zv[p];}
              if((a[wi]^O[wi])&bi){int p=act[0];for(int k=0;k<W;k++)a[k]^=vm[p*W+k];hh^=zv[p];}
              int j=N.find(hh); if(j>=0){double lk1=N.s[j]/N.w[j]; if(!C.sched&&wt*lk1<thr)continue; N.w[j]+=wt; N.s[j]+=wt*lk1; continue;}
              N.reserve(N.n+2); j=N.n; for(int k=0;k<W;k++){N.A[k][j]=a[k];N.P[k][j]=0;} N.h[j]=hh;N.lk[j]=l;N.w[j]=wt; N.s[j]=wt*look(N,j); if(!g1&&N.s[j]<thr)continue; N.n++; if((u64)(N.n-base)*2>N.mask){ // grow the small index
                u64 c3=(N.mask+1)*2; if(N.idx.size()<c3)N.idx.resize(c3); N.mask=c3-1; std::memset(N.idx.data(),0xff,c3*sizeof(int)); for(int y=base;y<N.n;y++)N.put(y);} else N.put(j); } } }
        std::swap(B,N);
        O[wi]&=~bi; fs[si]=fi[si]=1; for(int x=0;x<B.n;x++)B.A[wi][x]&=~bi; for(int x=0;x<B.n;x++)B.h[x]^=0; // slot i is free again
        if(s[i]){ for(int x=0;x<B.n;x++)B.h[x]^=zs[si]; } // the closed bit equals the observed one in every kept state
        // forget old leak flags
        bool ex=anyleak&&M.eptr[i+1]>M.eptr[i]; bool mergefirst=g1;
        auto forget=[&](){ int n=B.n; u128 msk[1]; (void)msk; bool any=false; for(int x=0;x<n&&!any;x++)any=B.lk[x]!=0; if(!any)return false;
          static thread_local std::vector<unsigned char> kill; kill.assign(nq,0); for(int k=M.eptr[i];k<M.eptr[i+1];k++)kill[M.eq[k]]|=1<<(M.er[k]%F);
          N.n=0; N.reserve(n+16); N.index(n); N.mask=N.mask;
          for(int x=0;x<n;x++){ u128 l=B.lk[x],o=0; u64 hh=B.h[x]; int sh2=0; while(l){int e=(int)(l&0xffff);l>>=16;int q=(e>>F)-1;int kl=kill[q]&e&fm; if(kl){for(int b=0;b<F;b++)if(kl>>b&1)hh^=zl[q*F+b]; e&=~kl;} if(e&fm){o|=(u128)e<<sh2;sh2+=16;}}
            int j=N.find(hh); if(j>=0){N.w[j]+=B.w[x];N.s[j]+=B.s[x];continue;} j=N.push(B,x); N.h[j]=hh;N.lk[j]=o; N.put(j); }
          std::swap(B,N); return true; };
        if(ex&&mergefirst)forget();
        // keep the best K
        if(B.n>K||C.dcut>0){ double cut=0; if(B.n>K){sc.assign(B.s.begin(),B.s.begin()+B.n); std::nth_element(sc.begin(),sc.begin()+K,sc.end(),std::greater<double>()); cut=sc[K];}
          if(C.dcut>0){double bs=0;for(int x=0;x<B.n;x++)bs=std::max(bs,B.s[x]);cut=std::max(cut,bs*C.dcut);}
          int j=0; for(int x=0;x<B.n;x++)if(B.s[x]>=cut){ if(j!=x){for(int k=0;k<W;k++){B.A[k][j]=B.A[k][x];B.P[k][j]=B.P[k][x];}B.h[j]=B.h[x];B.w[j]=B.w[x];B.s[j]=B.s[x];B.lk[j]=B.lk[x];} j++; } B.n=j; }
        if(ex&&!mergefirst)forget();
        if(i==nd-1||M.lay[i+1]!=M.lay[i])curr=M.lay[i]+1;
        if(!g1&&G&&(i==nd-1||M.lay[i+1]!=M.lay[i]))for(int x=0;x<B.n;x++)if(B.lk[x]||ex)B.s[x]=B.w[x]*look(B,x);
        double tot=0; for(int x=0;x<B.n;x++)tot+=B.w[x]; if(!(tot>0)){dead=true;break;}
        if(tot<1e-60){ double t=1/tot; for(int x=0;x<B.n;x++){B.w[x]*=t;B.s[x]*=t;} lev+=std::log(tot); }
        B.index(B.n); nwork+=B.n;
      }
      double q0=0,q1=0; if(!dead)for(int x=0;x<B.n;x++)((B.A[W-1][x]>>63)?q1:q0)+=B.w[x];
      llr[sh]=dead?0:std::log(std::max(q1,1e-300))-std::log(std::max(q0,1e-300)); logev[sh]=dead?-1e300:lev+std::log(q0+q1)+lz; if(work)work[sh]=nwork;
    } }
}
extern "C" void lt2(const int*dim,const int*const*ip,const double*const*dp,const int*ci,const double*cd,int nshots,const uint8_t*syn,const float*gl,double*llr,double*logev,double*work,int threads){
  Model M; M.nd=dim[0];M.nm=dim[1];M.nq=dim[2];M.R=dim[3];M.F=dim[4]; int W=dim[5],k=0;
  M.slot=ip[k++];M.mptr=ip[k++];M.dptr=ip[k++];M.dlist=ip[k++];M.mobs=ip[k++];M.bptr=ip[k++];M.bq=ip[k++];M.br=ip[k++];M.pptr=ip[k++];M.pq=ip[k++];M.pr=ip[k++];M.vptr=ip[k++];M.vlist=ip[k++];M.vobs=ip[k++];
  M.eptr=ip[k++];M.eq=ip[k++];M.er=ip[k++];M.optr=ip[k++];M.olist=ip[k++];M.tptr=ip[k++];M.tlist=ip[k++];M.uptr=ip[k++];M.uj=ip[k++];M.ut=ip[k++];M.lay=ip[k++];M.gptr=ip[k++];M.glist=ip[k++];M.gnew=ip[k++];M.dpos=ip[k++];
  M.mp=dp[0];M.pL=dp[1];M.tau=dp[2]; Cfg C; C.K=ci[0];C.la=ci[1];C.maxleak=std::min(ci[2],8);C.guide=ci[3];C.lag=ci[4];C.sched=ci[5];C.delta=cd[0];C.kappa=cd[1];C.alpha=cd[2];C.alpha2=cd[3];C.dcut=cd[4];
  if(W==1)run<1>(M,C,nshots,syn,gl,llr,logev,work,threads); else if(W==2)run<2>(M,C,nshots,syn,gl,llr,logev,work,threads); else if(W==3)run<3>(M,C,nshots,syn,gl,llr,logev,work,threads); else run<4>(M,C,nshots,syn,gl,llr,logev,work,threads);
}
