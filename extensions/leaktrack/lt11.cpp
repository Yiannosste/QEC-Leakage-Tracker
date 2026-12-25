// Leak-tracking decoder with a backward pass.
// Forward: sum over (open parities, logical bit, leaked qubits), kept to the best K states (beam).
// Backward: runs over the recorded beam and returns, for every shot, how likely each error, leak, return and kick was given the syndrome.
// Side information: a raw measured bit can choose between two rates of a mechanism and between two channels of a pivot (a measured 0 is more often a decayed 1).
// lt11: same sums as lt10.cpp, weak classes are tested 16 at a time (made by mk_lt11.py).
// lt10: same sums as lt9.cpp, faster with many weak error classes (made by mk_lt10.py). Weak classes first, parities packed in windows, and a bound that skips most weak classes.
// Same sums as lt6.cpp, about twice as fast. Scores are tested 8 or 16 at a time before any state is touched, mechanisms that cannot matter are skipped, and the few parities of one step are packed into 31 bits. The scores that steer the search are single precision there, the probabilities stay double.
// W = number of 64-bit words of the parity vector (last bit = logical). A mechanism with odds o adds o*w(x) to state x^m, in place.
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <omp.h>
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && defined(__BMI2__)
#include <immintrin.h>
#define V8 1
#else
typedef unsigned short __mmask16;   // without AVX-512 the plain loops below are used
#endif
typedef uint64_t u64; typedef unsigned __int128 u128;
struct Model{ int nd,nm,nq,R,F;                        // steps = detectors in elimination order; F = rounds of leak flags kept per qubit
  const int *slot,*mptr,*dptr,*dlist,*mobs;            // mechanisms grouped by their first step
  const int *bptr,*bq,*br;                             // leak birth / return decisions (qubit, round) taken at each step
  const int *pptr,*pq,*pr,*vptr,*vlist,*vobs;          // pivots: kick vectors whose leading detector is this step
  const int *eptr,*eq,*er;                             // leak flags (qubit, round) that can be forgotten after each step
  const int *optr,*olist;                              // detectors that open at each step
  const int *tptr,*tlist;                              // mechanisms touching each detector, ascending
  const int *lay;                                      // layer of each step
  const int *gptr,*glist,*gnew,*gpiv;                  // leads of each (q,r) group; gnew = 1 if not already a lead of (q,r-1); pivot index
  const int *dpos;                                     // position of each (mechanism, detector) pair inside tlist
  const double *mp,*pB,*pD,*T,*H,*mp1; const int *ms,*ps; const uint8_t*raw; int nk; };                   // error rates; birth and return rate per (q,r); pivot channel T[p][parity before][parity after]; H[q'][q] = chance per round that a leak on q' also makes q leak
struct Cfg{ int K,la,maxleak,lag; double delta,alpha,alpha2,dcut,flo; }; // flo: a logical sector is cut relative to its own best state, but never deeper than flo times the best state of all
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
#ifdef V8
  static inline __mmask8 lane(int left){ return left>=8?0xff:(__mmask8)((1<<left)-1); }
  // keeps the states whose bit is set in mk (one byte per eight states), order unchanged
  void squeeze(const uint8_t*mk){ const int nb=(n+7)/8; int j=0,first=nb; for(int b=0;b<nb;b++)if(mk[b]!=lane(n-8*b)){first=b;break;} if(first==nb)return;
    auto pack=[&](u64*a){ j=8*first; for(int b=first;b<nb;b++){ _mm512_storeu_si512(a+j,_mm512_maskz_compress_epi64(mk[b],_mm512_loadu_si512(a+8*b))); j+=__builtin_popcount(mk[b]); } };
    for(int k=0;k<W;k++){pack(A[k].data());pack(P[k].data());} pack(h.data());pack((u64*)w.data());pack((u64*)s.data());
    { u64*a=(u64*)lk.data(); int t=16*first; for(int b=first;b<nb;b++){ const unsigned m=_pdep_u32(mk[b],0x5555)*3; _mm512_storeu_si512(a+t,_mm512_maskz_compress_epi64((__mmask8)m,_mm512_loadu_si512(a+16*b))); const int c=__builtin_popcount(m&0xff); const __m512i hi=_mm512_loadu_si512(a+16*b+8); _mm512_storeu_si512(a+t+c,_mm512_maskz_compress_epi64((__mmask8)(m>>8),hi)); t+=__builtin_popcount(m); } }
    n=j; }
  void append(const Beam&B){ reserve(n+B.n); const size_t c=B.n*sizeof(u64); for(int k=0;k<W;k++){std::memcpy(&A[k][n],B.A[k].data(),c);std::memcpy(&P[k][n],B.P[k].data(),c);} std::memcpy(&h[n],B.h.data(),c);std::memcpy(&w[n],B.w.data(),c);std::memcpy(&s[n],B.s.data(),c);std::memcpy(&lk[n],B.lk.data(),2*c); n+=B.n; }
#endif
  inline void move(int i,int j){ for(int k=0;k<W;k++){A[k][j]=A[k][i];P[k][j]=P[k][i];} h[j]=h[i];w[j]=w[i];s[j]=s[i];lk[j]=lk[i]; }
};
// leak set: entries of 16 bits, (q+1)<<F | flags of the last F rounds, sorted by q
static inline int nl(u128 l){int n=0;while(l){n++;l>>=16;}return n;}
static inline u128 lput(u128 l,int e,int F){u128 out=0;int sh=0;bool done=false;while(l){int x=(int)(l&0xffff);l>>=16;if(!done&&(e>>F)<(x>>F)){out|=(u128)e<<sh;sh+=16;done=true;}out|=(u128)x<<sh;sh+=16;}if(!done)out|=(u128)e<<sh;return out;}
// tape of the forward pass, read backwards by the learner
enum{MECH,BIRTH,CLOSE,MAP,SCALE};
struct Op{int type,id,n0;size_t a,b;double c;}; struct Ent{int x,j;double v;};
struct Tape{ std::vector<Op> op; std::vector<Ent> e; std::vector<int> aux,pl; std::vector<double> f; std::vector<u128> lk; void clear(){op.clear();e.clear();aux.clear();pl.clear();f.clear();lk.clear();}
  void open(int type,int id,int n0,double c=1){op.push_back({type,id,n0,e.size(),e.size(),c});} void close(){op.back().b=e.size();} };
struct Out{ double *pm,*cb,*cs,*cd,*ct,*ch; float*occ; double evw,labw; const uint8_t*lab; float*pre; };

template<int W,bool L> static void run(const Model&M,const Cfg&C,int nshots,const uint8_t*syn,double*llr,double*logev,double*work,const Out&O2,int threads){
  const int nd=M.nd,nm=M.nm,nq=M.nq,F=M.F,R=M.R,K=C.K,LB=64*W-1; const int np=M.pptr[nd];
  std::vector<char> hasH(nq,0); if(M.H)for(int a=0;a<nq;a++)for(int b=0;b<nq;b++)if(M.H[a*nq+b]>0)hasH[b]=1;
  std::vector<double> odds0(nm),ir0(nm); double lz0=0; std::vector<int> sml; for(int m=0;m<nm;m++){odds0[m]=M.mp[m]/(1-M.mp[m]); ir0[m]=1/(1-M.mp[m]); if(M.raw&&M.ms[m]>=0)sml.push_back(m); else lz0+=std::log1p(-M.mp[m]);}
  bool anyleak=false; for(int k=0;k<M.bptr[nd];k++){double p=M.pB[M.bq[k]*R+M.br[k]];if(p>0){lz0+=std::log1p(-p);anyleak=true;}}
  u64 sd=12345; std::vector<u64> zs(64*W),zl(nq*F); for(auto&x:zs)x=sm(sd); for(auto&x:zl)x=sm(sd);
  std::vector<u64> mm(nm*W),zm(nm),vm(std::max(np,1)*W),zv(std::max(np,1));
  auto mk=[&](const int*l,int n,int obs,u64*a,u64&z){for(int k=0;k<W;k++)a[k]=0;z=0;for(int k=0;k<n;k++){int sl=M.slot[l[k]];a[sl>>6]^=1ULL<<(sl&63);z^=zs[sl];}if(obs){a[W-1]^=1ULL<<63;z^=zs[LB];}};
  for(int m=0;m<nm;m++)mk(M.dlist+M.dptr[m],M.dptr[m+1]-M.dptr[m],M.mobs[m],&mm[m*W],zm[m]);
  for(int p=0;p<np;p++)mk(M.vlist+M.vptr[p],M.vptr[p+1]-M.vptr[p],M.vobs[p],&vm[p*W],zv[p]);
  // compact numbering: the mechanisms of one step touch few detectors, so their parities fit in 31 bits of one 32-bit number
  struct Win{ int a,b; u64 em[W]; int eo[W]; int blk,sl[32],det[32]; size_t last[32]; uint32_t all; }; std::vector<Win> win; std::vector<int> wptr(nd+1,0); std::vector<uint32_t> cm(nm,0); std::vector<uint8_t> ci(M.dptr[nm]+1,0);
  for(int i=0;i<nd;i++){ int m=M.mptr[i]; while(m<M.mptr[i+1]){ Win w; w.a=m; for(int k=0;k<W;k++)w.em[k]=0;
      while(m<M.mptr[i+1]){ u64 t[W]; int c=0; for(int k=0;k<W;k++){t[k]=w.em[k];} for(int x=M.dptr[m];x<M.dptr[m+1];x++){int sl=M.slot[M.dlist[x]];t[sl>>6]|=1ULL<<(sl&63);} for(int k=0;k<W;k++)c+=__builtin_popcountll(t[k]); if(c>31)break; for(int k=0;k<W;k++)w.em[k]=t[k]; m++; }
      w.b=m; int o=0; for(int k=0;k<W;k++){w.eo[k]=o;o+=__builtin_popcountll(w.em[k]);}
      for(int y=w.a;y<w.b;y++)for(int x=M.dptr[y];x<M.dptr[y+1];x++){int sl=M.slot[M.dlist[x]],c=w.eo[sl>>6]+__builtin_popcountll(w.em[sl>>6]&((1ULL<<(sl&63))-1));ci[x]=c;cm[y]|=1u<<c;}
      win.push_back(w); } wptr[i+1]=(int)win.size(); }
  // rows of 16 entries: row a of a block holds detector a of its 16 classes (bit number in the window; 31 = nothing)
  std::vector<int> bo(1,0),bcls; std::vector<uint8_t> bi; std::vector<__mmask16> bob; std::vector<size_t> ep2(M.dptr[nm]+1),epos(M.tptr[nd]+1); std::vector<float> oF(nm+16,0.f); std::vector<double> icum(nm+1,1.0);
  for(auto&w:win){ w.blk=(int)bcls.size(); w.all=0; for(int b=0;b<32;b++){w.sl[b]=0;w.det[b]=-1;w.last[b]=0;} double c=1;
    for(int m0=w.a;m0<w.b;m0+=16){ int k=0; const int e=std::min(m0+16,w.b); for(int m=m0;m<e;m++)k=std::max(k,M.dptr[m+1]-M.dptr[m]); const size_t r0=(size_t)bo.back()*16; bi.resize(r0+(size_t)k*16,31); __mmask16 ob=0;
      for(int m=m0;m<e;m++){ if(M.mobs[m])ob|=(__mmask16)(1u<<(m-m0)); c*=ir0[m]; icum[m]=c; oF[m]=(float)(odds0[m]*(1+1e-6)); for(int x=M.dptr[m];x<M.dptr[m+1];x++){ const size_t q=r0+(size_t)(x-M.dptr[m])*16+(m-m0); const int b=ci[x]; bi[q]=(uint8_t)b; ep2[x]=q; epos[M.dpos[x]]=q; w.all|=1u<<b; w.sl[b]=M.slot[M.dlist[x]]; w.det[b]=M.dlist[x]; w.last[b]=q; } }
      bcls.push_back(m0); bob.push_back(ob); bo.push_back(bo.back()+k); } } const size_t nrow=(size_t)bo.back()*16; const bool plain=sml.empty();
  std::vector<int> sl0,sp0(1,0),sd0,st0(nd+1,0),sx0; for(int m=0;m<nm;m++)if(M.mp[m]>=3e-4){sl0.push_back(m);for(int x=M.dptr[m];x<M.dptr[m+1];x++){sd0.push_back(M.dlist[x]);st0[M.dlist[x]+1]++;}sp0.push_back((int)sd0.size());}
  for(int i=0;i<nd;i++)st0[i+1]+=st0[i]; { sx0.resize(sd0.size()+1); std::vector<int> c(st0.begin(),st0.end()-1); for(int y=0;y<(int)sl0.size();y++)for(int x=sp0[y];x<sp0[y+1];x++)sx0[c[sd0[x]]++]=y; } const int ns0=(int)sl0.size();
  std::vector<double> fst(nd); for(int i=0;i<nd;i++){double q=0;for(int t=M.tptr[i];t<M.tptr[i+1];t++)q+=odds0[M.tlist[t]];fst[i]=std::min(q,0.5);}
  #pragma omp parallel num_threads(threads)
  { Beam<W> B,N; std::vector<double> f(nd),g(nd),gg(nd),gi(nd),tot0(nd),sc,cov(nd); std::vector<float> bv(nrow+16,1.f),term(nm+32),tS(sl0.size()+16),gf(nd+16); std::vector<int> out,par; std::vector<double> val,dw;
    std::vector<double> QF(nq*F),QL(nq*(R+1)); std::vector<u64> QM(nq*F*W); std::vector<int> dec(nq); std::vector<char> isopen(nd),chq(nq); double fs[64*W],fi[64*W],cs2[64*W];
    std::vector<unsigned char> kill(nq); std::vector<uint8_t> mk; std::vector<u64> am; std::vector<uint32_t> Uc,Vc; std::vector<float> Sf,vf;
#ifdef V8
    const unsigned csr=_mm_getcsr(); _mm_setcsr(csr|0x8040); // tiny single-precision scores count as zero
#endif
    std::vector<double> odds(odds0),ir(ir0),rt(M.mp,M.mp+nm),TT(4*std::max(np,1)),cn(O2.pre?nd:0); std::vector<char> mb(nm,0),qb(std::max(np,1),0); Tape tp; std::vector<double> A1,A2,tmp,pm,cb,cs,cd,ct,ch; if(L){ch.assign(2*nq*nq,0);pm.assign(2*nm,0);cb.assign(nq*R,0);cs.assign(nq*R,0);cd.assign(nq*R,0);ct.assign(8*std::max(np,1),0);}
    #pragma omp for schedule(dynamic,4)
    for(int sh=0;sh<nshots;sh++){ const uint8_t*s=syn+(size_t)sh*nd; double nwork=0; if(L)tp.clear(); double lz=lz0; const uint8_t*rw=M.raw?M.raw+(size_t)sh*M.nk:nullptr;
      for(int m:sml){ mb[m]=rw[M.ms[m]]; const double p=mb[m]?M.mp1[m]:M.mp[m]; rt[m]=p; odds[m]=p/(1-p); ir[m]=1/(1-p); lz+=std::log1p(-p); }
      if(anyleak)for(int p=0;p<np;p++){ qb[p]=rw&&M.ps[p]>=0?rw[M.ps[p]]:0; std::memcpy(&TT[4*p],M.T+8*p+4*qb[p],4*sizeof(double)); }
      if(O2.pre){ double a=0; for(int i=0;i<nd;i++){ for(int m=M.mptr[i];m<M.mptr[i+1];m++)a+=std::log1p(-rt[m]); for(int k=M.bptr[i];k<M.bptr[i+1];k++)a+=std::log1p(-M.pB[M.bq[k]*R+M.br[k]]); cn[i]=a; } }
      // look-ahead odds f[i]: chance that some mechanism flips i, given the observed neighbours (damped fixed point)
      for(int i=0;i<nd;i++)f[i]=fst[i];
      auto gset=[&](){ for(int i=0;i<nd;i++){gg[i]=s[i]?1.0/std::max(f[i],1e-4):f[i];gi[i]=1.0/gg[i];gf[i]=(float)gg[i];} };
      for(int it=0;it<C.la;it++){ gset(); for(int y=0;y<ns0;y++){float w=(float)odds[sl0[y]];for(int x=sp0[y];x<sp0[y+1];x++)w*=gf[sd0[x]];tS[y]=w;} for(int i=0;i<nd;i++){float q=0;for(int t=st0[i];t<st0[i+1];t++)q+=tS[sx0[t]];g[i]=clampd(q*gi[i],1e-5,0.9);} for(int i=0;i<nd;i++)f[i]=std::sqrt(f[i]*g[i]); }
      gset();
#ifdef V8
      if(plain)for(const Win&w:win){ alignas(64) float G[32]; for(int b=0;b<32;b++)G[b]=w.det[b]>=0?gf[w.det[b]]:1.f; const __m512 g0=_mm512_load_ps(G),g1=_mm512_load_ps(G+16); // the 16 classes of a block side by side
        for(int q=w.blk,m0=w.a;m0<w.b;q++,m0+=16){ alignas(64) float o[16]; const int e=std::min(16,w.b-m0); for(int y=0;y<16;y++)o[y]=y<e?(float)odds[m0+y]:0.f; __m512 t=_mm512_load_ps(o); for(int r=bo[q];r<bo[q+1];r++)t=_mm512_mul_ps(t,_mm512_permutex2var_ps(g0,_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)&bi[(size_t)r*16])),g1)); _mm512_mask_storeu_ps(&term[m0],(__mmask16)((1u<<e)-1),t); } }
      else
#endif
      for(int m=0;m<nm;m++){float w=(float)odds[m];for(int x=M.dptr[m];x<M.dptr[m+1];x++)w*=gf[M.dlist[x]];term[m]=w;}
      { const float lo=1e-6f,hi=0.9f; auto cl=[&](float x){return x<lo?lo:(x>hi?hi:x);}; int i=0; const int*tl=M.tlist;
        for(;i+4<=nd;i+=4){ int t[4],e[4],n=1<<30; float q[4]={0,0,0,0},h[4]; for(int y=0;y<4;y++){e[y]=M.tptr[i+y];t[y]=M.tptr[i+y+1]-1;h[y]=(float)gi[i+y];n=std::min(n,t[y]-e[y]+1);} // four running sums side by side
          int t0=t[0],t1=t[1],t2=t[2],t3=t[3]; float q0=0,q1=0,q2=0,q3=0; const float h0=h[0],h1=h[1],h2=h[2],h3=h[3]; for(int z=0;z<n;z++){ bv[epos[t0]]=cl(q0*h0);q0+=term[tl[t0--]]; bv[epos[t1]]=cl(q1*h1);q1+=term[tl[t1--]]; bv[epos[t2]]=cl(q2*h2);q2+=term[tl[t2--]]; bv[epos[t3]]=cl(q3*h3);q3+=term[tl[t3--]]; }
          t[0]=t0;t[1]=t1;t[2]=t2;t[3]=t3;q[0]=q0;q[1]=q1;q[2]=q2;q[3]=q3; for(int y=0;y<4;y++){ float qq=q[y]; for(int z=t[y];z>=e[y];z--){bv[epos[z]]=cl(qq*h[y]);qq+=term[tl[z]];} tot0[i+y]=qq*gi[i+y]; } }
        for(;i<nd;i++){ float q=0; const float h=(float)gi[i]; for(int z=M.tptr[i+1]-1;z>=M.tptr[i];z--){bv[epos[z]]=cl(q*h);q+=term[tl[z]];} tot0[i]=q*gi[i]; } }
      auto vat=[&](int x)->double{ return bv[ep2[x]]; }; // what later classes can still explain, after class number m, for its detector x
      // leak guide: odds of the next rounds given "leaked" against "not leaked" (backward recursion per qubit)
      auto pobs=[&](int p,int j){ double u=clampd(f[j],1e-5,0.5); return (1-u)*TT[4*p+s[j]]+u*TT[4*p+2+s[j]]; };
      auto ratio=[&](int x){ int j=M.glist[x]; return pobs(M.gpiv[x],j)/(s[j]?clampd(f[j],1e-3,0.9):1.0); };
      if(anyleak){ for(int i=0;i<nd;i++){double a=0;int n=M.pptr[i+1]-M.pptr[i];for(int p=M.pptr[i];p<M.pptr[i+1];p++)a+=pobs(p,i);cov[i]=n?a/n:0.5;}
        for(int q=0;q<nq;q++){ double l=1; const int last=R-1;
          auto em=[&](int r){double e=1;int a=q*R+r;for(int x=M.gptr[a];x<M.gptr[a+1];x++)if(M.gnew[x])e*=ratio(x);return e;};
          auto bk=[&](int r,double l){double t=M.pD[q*R+r];return clampd((1-t)*em(r)*l+t,1e-3,1e6);};
          if(C.lag<0){ QL[q*(R+1)+last]=1; for(int r=last-1;r>=0;r--){l=bk(r+1,l);QL[q*(R+1)+r]=std::pow(l,C.alpha);} }
          else for(int r=0;r<R;r++){l=1;for(int k=std::min(last,r+C.lag);k>r;k--)l=bk(k,l);QL[q*(R+1)+r]=std::pow(l,C.alpha);} }
        std::fill(QF.begin(),QF.end(),1.0);std::fill(QM.begin(),QM.end(),0);std::fill(dec.begin(),dec.end(),-1); std::fill(isopen.begin(),isopen.end(),0); }
      B.reserve(8*K+64); N.reserve(8*K+64); B.n=1; for(int k=0;k<W;k++){B.A[k][0]=0;B.P[k][0]=0;} B.h[0]=0;B.lk[0]=0;B.w[0]=1;B.s[0]=1; B.index(1);
      u64 O[W]; for(int k=0;k<W;k++)O[k]=0; for(int k=0;k<64*W;k++)fs[k]=fi[k]=1; double lev=0; bool dead=false;
      auto setQ=[&](int q,int r,int step){ int a=q*F+r%F; double e=1; for(int k=0;k<W;k++)QM[a*W+k]=0; for(int x=M.gptr[q*R+r];x<M.gptr[q*R+r+1];x++){int j=M.glist[x]; if(j<step)continue; if(isopen[j]){int sl=M.slot[j];QM[a*W+(sl>>6)]|=1ULL<<(sl&63);} else e*=ratio(x);} QF[a]=C.alpha2==1?e:std::pow(e,C.alpha2); };
      struct Memo{ u128 l; double r; u64 pm[W]; }; static thread_local Memo memo[64]; // score of a leaked set, kept while the guides do not change
      auto freshmemo=[&](){ for(auto&x:memo)x.l=0; };
      auto look=[&](Beam<W>&X,int i,bool keepit=false)->double{ double r=1; u128 l=X.lk[i];
        if(l&&keepit){ const u64 lo=(u64)l,hi=(u64)(l>>64); Memo&c=memo[((lo^hi*0x9E3779B97F4A7C15ULL)*0xBF58476D1CE4E5B9ULL)>>58];
          if(c.l!=l){ c.l=l; for(int k=0;k<W;k++)c.pm[k]=0; while(l){int e=(int)(l&0xffff);l>>=16;int q=(e>>F)-1;for(int b=0;b<F;b++)if(e>>b&1){int a=q*F+b;r*=QF[a];for(int k=0;k<W;k++)c.pm[k]|=QM[a*W+k];} if(dec[q]>=0&&(e>>(dec[q]%F)&1))r*=QL[q*(R+1)+dec[q]];}
            for(int k=0;k<W;k++){u64 y=c.pm[k];while(y){int b=__builtin_ctzll(y);y&=y-1;r*=cs2[64*k+b];}} c.r=r; }
          r=c.r; for(int k=0;k<W;k++)X.P[k][i]=c.pm[k]; }
        else
        if(l){ u64 pm[W]; for(int k=0;k<W;k++)pm[k]=0; while(l){int e=(int)(l&0xffff);l>>=16;int q=(e>>F)-1;for(int b=0;b<F;b++)if(e>>b&1){int a=q*F+b;r*=QF[a];for(int k=0;k<W;k++)pm[k]|=QM[a*W+k];} if(dec[q]>=0&&(e>>(dec[q]%F)&1))r*=QL[q*(R+1)+dec[q]];}
          for(int k=0;k<W;k++){X.P[k][i]=pm[k];u64 y=pm[k];while(y){int b=__builtin_ctzll(y);y&=y-1;r*=cs2[64*k+b];}} }
        for(int k=0;k<W;k++){u64 x=(X.A[k][i]^O[k])&~X.P[k][i]; if(k==W-1)x&=~(1ULL<<63); while(x){int b=__builtin_ctzll(x);x&=x-1;r*=fs[64*k+b];}} return r; };
      double sb[2]={1,1}; // best score of each logical sector (after the floor)
      auto bests=[&](){ double b0=0,b1=0;
#ifdef V8
        { __m512d m0=_mm512_setzero_pd(),m1=m0; const int n=B.n; for(int x=0;x<n;x+=8){ const __mmask8 lv=B.lane(n-x),hi=_mm512_movepi64_mask(_mm512_loadu_si512(&B.A[W-1][x])); const __m512d S=_mm512_loadu_pd(&B.s[x]); m0=_mm512_mask_max_pd(m0,(__mmask8)(lv&~hi),m0,S); m1=_mm512_mask_max_pd(m1,(__mmask8)(lv&hi),m1,S); } b0=_mm512_reduce_max_pd(m0); b1=_mm512_reduce_max_pd(m1); }
#else
        for(int x=0;x<B.n;x++){ const double v=B.s[x]; if(B.A[W-1][x]>>63)b1=std::max(b1,v); else b0=std::max(b0,v); }
#endif
        const double b=std::max(b0,b1); sb[0]=std::max(b0,C.flo*b); sb[1]=std::max(b1,C.flo*b); return b; };
      auto keep=[&](double c,bool ge){ const double c2[2]={c*sb[0],c*sb[1]}; int j=0;
#ifdef V8
        if(!L){ const int n=B.n; if((int)mk.size()<n/8+2)mk.resize(n/4+64); const __m512d h0=_mm512_set1_pd(c2[0]),h1=_mm512_set1_pd(c2[1]); for(int x=0;x<n;x+=8){ const __mmask8 hi=_mm512_movepi64_mask(_mm512_loadu_si512(&B.A[W-1][x])); const __m512d S=_mm512_loadu_pd(&B.s[x]),t=_mm512_mask_blend_pd(hi,h0,h1); mk[x>>3]=(ge?_mm512_cmp_pd_mask(S,t,_CMP_GE_OQ):_mm512_cmp_pd_mask(S,t,_CMP_GT_OQ))&B.lane(n-x); } B.squeeze(mk.data()); return; }
#endif
        if(L)tp.open(MAP,0,B.n); for(int i=0;i<B.n;i++)if(ge?B.s[i]>=c2[B.A[W-1][i]>>63]:B.s[i]>c2[B.A[W-1][i]>>63]){ if(L)tp.e.push_back({i,j,1.0}); if(j!=i)B.move(i,j); j++; } if(L){tp.close(); if(j==B.n){tp.e.resize(tp.op.back().a);tp.op.pop_back();}} B.n=j; };
      auto shrink=[&](){ if(B.n<=4*K)return; bests(); sc.resize(B.n); for(int x=0;x<B.n;x++)sc[x]=B.s[x]/sb[B.A[W-1][x]>>63]; std::nth_element(sc.begin(),sc.begin()+2*K,sc.end(),std::greater<double>()); keep(sc[2*K],false); B.index(B.n); };
      auto scale=[&](int sl,double rt){ const int n=B.n; const int k=sl>>6; const u64 bit=1ULL<<(sl&63),o=O[k]; const u64*a=B.A[k].data(),*p=B.P[k].data(); double*S=B.s.data();
        for(int i=0;i<n;i++){ u64 x=(a[i]^o)&~p[i]&bit; S[i]*= x?rt:1.0; } };
      for(int i=0;i<nd&&!dead;i++){
        const int si=M.slot[i]; int nch=0;
        for(int x=M.optr[i];x<M.optr[i+1];x++){int j=M.olist[x],sl=M.slot[j]; if(s[j])O[sl>>6]|=1ULL<<(sl&63); fs[sl]=fi[sl]=1; if(anyleak){cs2[sl]=cov[j];isopen[j]=1;for(int p=M.pptr[j];p<M.pptr[j+1];p++)if(M.pr[p]<=dec[M.pq[p]]&&M.pr[p]>dec[M.pq[p]]-F){setQ(M.pq[p],M.pr[p],i);if(!chq[M.pq[p]]){chq[M.pq[p]]=1;nch++;}}} }
        for(int x=M.optr[i];x<M.optr[i+1];x++){int j=M.olist[x],sl=M.slot[j]; double v=clampd(tot0[j],1e-6,0.9); if(s[j])scale(sl,v); fs[sl]=v;fi[sl]=1/v;}
        if(nch){ for(int x=0;x<B.n;x++){u128 l=B.lk[x]; while(l){ if(chq[(int)((l&0xffff)>>F)-1]){B.s[x]=B.w[x]*look(B,x);break;} l>>=16; }} std::fill(chq.begin(),chq.end(),0); }
        bests(); double thr[2]={sb[0]*C.delta,sb[1]*C.delta};
        for(int k=M.bptr[i];k<M.bptr[i+1];k++){ int q=M.bq[k],r=M.br[k]; double pl=M.pB[q*R+r],pd=M.pD[q*R+r]; if(pl<=0)continue; double o=pl/(1-pl),sv=(1-pd)/(1-pl),rt=pd/(1-pl); int cbit=r%F,pb=(r+F-1)%F; u64 zc=zl[q*F+cbit]; const int n=B.n; B.room(n+8);
          thr[0]/=(1-pl); thr[1]/=(1-pl); nwork+=n; dec[q]=r;setQ(q,r,i); int a=q*F+cbit; double ub=QF[a]*QL[q*(R+1)+r];
          int nc=0; if((int)out.size()<n+16){out.resize(2*n+16);val.resize(2*n+16);par.resize(2*n+16);dw.resize(2*n+16);}
#ifdef V8
          const bool hq=M.H&&hasH[q]; { // score of the leaked copy of every state, eight at a time. Only copies near the cut, and states that already carry this qubit, are touched
            __m512i bb[64*W]; __m512d g0[64*W],g1[64*W]; int bw[W+1],nb=0; for(int k2=0;k2<W;k2++){ bw[k2]=nb; u64 y=QM[a*W+k2]; while(y){int b=__builtin_ctzll(y);y&=y-1; bb[nb]=_mm512_set1_epi64(1ULL<<b); g0[nb]=_mm512_set1_pd(cs2[64*k2+b]); g1[nb]=_mm512_set1_pd(cs2[64*k2+b]*fi[64*k2+b]); nb++;} } bw[W]=nb;
            const __m512d co=_mm512_set1_pd(2*o*ub),h0=_mm512_set1_pd(thr[0]),h1=_mm512_set1_pd(thr[1]); const __m512i qq=_mm512_set1_epi16((short)(q+1)); const __m128i fsh=_mm_cvtsi32_si128(F); __m256i id=_mm256_setr_epi32(0,1,2,3,4,5,6,7); const __m256i i8=_mm256_set1_epi32(8);
            for(int x=0;x<n;x+=8,id=_mm256_add_epi32(id,i8)){ __m512d t=_mm512_mul_pd(_mm512_loadu_pd(&B.s[x]),co);
              for(int k2=0;k2<W;k2++)if(bw[k2]<bw[k2+1]){ const __m512i U=_mm512_xor_si512(_mm512_loadu_si512(&B.A[k2][x]),_mm512_set1_epi64(O[k2])),V=_mm512_loadu_si512(&B.P[k2][x]); for(int e=bw[k2];e<bw[k2+1];e++)t=_mm512_mask_mul_pd(t,_mm512_testn_epi64_mask(V,bb[e]),t,_mm512_mask_blend_pd(_mm512_test_epi64_mask(U,bb[e]),g0[e],g1[e])); }
              __mmask8 ok=_mm512_cmp_pd_mask(t,_mm512_mask_blend_pd(_mm512_movepi64_mask(_mm512_loadu_si512(&B.A[W-1][x])),h0,h1),_CMP_GE_OQ);
              const __mmask32 e0=_mm512_cmpeq_epi16_mask(_mm512_srl_epi16(_mm512_loadu_si512(&B.lk[x]),fsh),qq),e1=_mm512_cmpeq_epi16_mask(_mm512_srl_epi16(_mm512_loadu_si512(&B.lk[x+4]),fsh),qq);
              if(e0|e1){ const u64 e=(u64)e1<<32|e0; for(int b=0;b<8;b++)if(e>>(8*b)&0xff)ok|=(__mmask8)(1<<b); }
              if(hq){ const __m512i a=_mm512_loadu_si512(&B.lk[x]),b=_mm512_loadu_si512(&B.lk[x+4]); const unsigned u=_mm512_test_epi64_mask(a,a),v=_mm512_test_epi64_mask(b,b); ok|=(__mmask8)(_pext_u32(u|u>>1,0x55)|_pext_u32(v|v>>1,0x55)<<4); }
              ok&=B.lane(n-x); _mm256_mask_compressstoreu_epi32(&out[nc],ok,id); nc+=__builtin_popcount(ok); }
            if(hq){ for(int k2=0;k2<W;k2++){u64 y=QM[a*W+k2]; while(y){int b=__builtin_ctzll(y);y&=y-1;ub*=std::max(1.0,cs2[64*k2+b]*fi[64*k2+b]);}} } else ub=1e300; }
#else
          { for(int k2=0;k2<W;k2++){u64 y=QM[a*W+k2]; while(y){int b=__builtin_ctzll(y);y&=y-1;ub*=std::max(1.0,cs2[64*k2+b]*fi[64*k2+b]);}} for(int x=0;x<n;x++)out[nc++]=x; }
#endif
          if(L)tp.open(BIRTH,k,n);
          for(int y=0;y<nc;y++){ const int x=out[y]; u128 l=B.lk[x]; int e=0,shf=0; if(l){u128 t=l;while(t){if((int)((t&0xffff)>>F)==q+1){e=(int)(t&0xffff);break;}t>>=16;shf+=16;}}
            bool was=r>0&&(e>>pb&1); u128 l2; double c,st=1; bool nb=false;
            if(!was&&l&&M.H&&r>0){ u128 t=l; while(t){int e2=(int)(t&0xffff);t>>=16; if(e2>>pb&1){double h=M.H[((e2>>F)-1)*nq+q]; if(h>0){st*=1-h;nb=true;}}} }
            if(!was){ c=nb?(1-(1-pl)*st)/(1-pl):o; if(e)l2=l|((u128)1<<(shf+cbit)); else { if(nl(l)>=C.maxleak){st=1;continue;} l2=lput(l,((q+1)<<F)|(1<<cbit),F);} } else { c=sv; l2=l|((u128)1<<(shf+cbit)); }
            double w0=B.w[x],s0=B.s[x]; if(was){ B.w[x]=w0*rt; B.s[x]=B.w[x]*look(B,x); } else if(nb){ B.w[x]=w0*st; B.s[x]=s0*st; }
            int j=-1;
            const double th=thr[B.A[W-1][x]>>63]; if(was||s0*c*ub>=th){ j=B.n; for(int a=0;a<W;a++){B.A[a][j]=B.A[a][x];B.P[a][j]=B.P[a][x];} B.h[j]=B.h[x]^zc; B.lk[j]=l2; B.w[j]=w0*c; B.s[j]=B.w[j]*look(B,j); if(B.s[j]<th)j=-1; else {B.n++; B.put(j);} }
            if(L&&(was||nb||j>=0)){tp.e.push_back({x,j,w0});tp.aux.push_back(was?1:nb?2:0);tp.f.push_back(was?rt:st);tp.f.push_back(c);tp.lk.push_back(nb?l:(u128)0);} }
          if(L)tp.close(); shrink(); }
#ifdef V8
        { // bit c of Uc[x]: detector c is unsatisfied in state x and not covered by a leak. Bit c of Vc[x]: covered by a leak. Bit 31 of Uc: logical bit. Scores in single precision, relative to the best
          for(int wn=wptr[i];wn<wptr[i+1];wn++){ const Win&Wn=win[wn]; const u64*em=Wn.em; const int*eo=Wn.eo; uint32_t AU=0,AP=0; double sm2[2]={0,0},down=1,up=1; alignas(64) float mxU[2][32],FO[32]; const uint32_t log31=1u<<31;
          auto grow=[&](int n){ if((int)Uc.size()<n+32){const int c=2*n+64;Uc.resize(c);Vc.resize(c);Sf.resize(c);vf.resize(c);out.resize(c);par.resize(c);dw.resize(c);val.resize(c);} };
          auto load=[&](){ const int n=B.n; grow(n); double top=0; const double*S=B.s.data(); for(int x=0;x<n;x++)top=S[x]>top?S[x]:top; int e=0; if(top>0)std::frexp(top,&e); down=std::ldexp(1.0,-e); up=std::ldexp(1.0,e); for(int x=0;x<n;x++)Sf[x]=(float)(S[x]*down); sm2[0]=sm2[1]=0; for(int a=0;a<2;a++)for(int c=0;c<32;c++)mxU[a][c]=0;
            AU=AP=0; for(int x=0;x<n;x++){ uint32_t u=0,v=0; for(int k=0;k<W;k++)if(em[k]){ u|=(uint32_t)_pext_u64((B.A[k][x]^O[k])&~B.P[k][x],em[k])<<eo[k]; v|=(uint32_t)_pext_u64(B.P[k][x],em[k])<<eo[k]; } AU|=u; AP|=v; const uint32_t sec=(uint32_t)(B.A[W-1][x]>>63); Uc[x]=u|(sec<<31); Vc[x]=v; const double sv=Sf[x]; if(sv>sm2[sec])sm2[sec]=sv; float*mx=mxU[sec]; while(u){const int c=__builtin_ctz(u);u&=u-1;if(sv>mx[c])mx[c]=(float)sv;} } };
          auto store=[&](){ double*S=B.s.data(); for(int x=0;x<B.n;x++)S[x]=(double)Sf[x]*up; };
          load(); for(int b=0;b<32;b++)FO[b]=(float)fi[Wn.sl[b]]; const double th0=thr[0],th1=thr[1];
          // which classes of block q could still bring some state above the cut? looser than the test below, so it never loses one
          auto test=[&](int q,int m0,__mmask16 want)->__mmask16{ const __m512 one=_mm512_set1_ps(1.f),tiny=_mm512_set1_ps(1e-30f),F0=_mm512_load_ps(FO),F1=_mm512_load_ps(FO+16),X0=_mm512_load_ps(mxU[0]),X1=_mm512_load_ps(mxU[0]+16),Y0=_mm512_load_ps(mxU[1]),Y1=_mm512_load_ps(mxU[1]+16);
            const __m512i au=_mm512_set1_epi32((int)(AU&0x7fffffffu)),ap=_mm512_set1_epi32((int)(AP|0x80000000u)),i1=_mm512_set1_epi32(1); __m512 g=_mm512_maskz_loadu_ps(want,&oF[m0]),al=g,m1=_mm512_setzero_ps(),m2=m1;
            for(int r=bo[q];r<bo[q+1];r++){ const __m512i ix=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)&bi[(size_t)r*16])),bt=_mm512_sllv_epi32(i1,ix); const __mmask16 cu=_mm512_test_epi32_mask(bt,au),cp=_mm512_test_epi32_mask(bt,ap);
              const __m512 v=_mm512_mask_mov_ps(_mm512_loadu_ps(&bv[(size_t)r*16]),cp,one); g=_mm512_mul_ps(g,v); al=_mm512_max_ps(_mm512_mul_ps(al,_mm512_mask_max_ps(v,cu,v,_mm512_permutex2var_ps(F0,ix,F1))),tiny);
              m1=_mm512_mask_max_ps(m1,cu,m1,_mm512_permutex2var_ps(X0,ix,X1)); m2=_mm512_mask_max_ps(m2,cu,m2,_mm512_permutex2var_ps(Y0,ix,Y1)); }
            const double c=(q>Wn.blk?icum[m0-1]:1.0)*down*(1-3e-4); const __m512 a0=_mm512_set1_ps((float)(th0*c)),a1=_mm512_set1_ps((float)(th1*c)); const __mmask16 ob=bob[q];
            return (_mm512_cmp_ps_mask(_mm512_max_ps(_mm512_mul_ps(g,_mm512_set1_ps((float)sm2[0])),_mm512_mul_ps(al,m1)),_mm512_mask_blend_ps(ob,a0,a1),_CMP_GE_OQ)|_mm512_cmp_ps_mask(_mm512_max_ps(_mm512_mul_ps(g,_mm512_set1_ps((float)sm2[1])),_mm512_mul_ps(al,m2)),_mm512_mask_blend_ps(ob,a1,a0),_CMP_GE_OQ))&want; };
          for(int q=Wn.blk,m0=Wn.a;m0<Wn.b;q++,m0+=16){ const int cn=std::min(16,Wn.b-m0); nwork+=(double)B.n*cn; __mmask16 go=test(q,m0,(__mmask16)((1u<<cn)-1));
          while(go){ const int yy=__builtin_ctz(go),m=m0+yy; go&=(__mmask16)(go-1); const __mmask16 later=(__mmask16)(((1u<<cn)-1)&~((2u<<yy)-1)); const int n=B.n,k=M.dptr[m+1]-M.dptr[m],x0=M.dptr[m]; const int*dl=M.dlist+x0; const double o=odds[m]; if(o<=0)continue; thr[0]=th0*icum[m]; thr[1]=th1*icum[m]; const uint32_t ob=M.mobs[m]?1:0,cmk=cm[m]; const double tn[2]={thr[ob]*down,thr[1-ob]*down}; // threshold by the sector of the parent
            double fo[16],fn[16],rt2[16]; for(int a=0;a<k;a++){ const int sl=M.slot[dl[a]]; const double v=vat(x0+a); fo[a]=fi[sl]; rt2[a]=v*fi[sl]; fn[a]=v; }
            const bool hit=cmk&AU,cov=cmk&AP; int c=0;
            { double bs=o*(1+1e-4),ra[16]; int ia[16],na=0; for(int a=0;a<k;a++){ const int b=ci[x0+a]; const double g=(AP>>b&1)?1.0:fn[a]; bs*=g; if(AU>>b&1){ia[na]=b;ra[na++]=fo[a]/g;} }
              bool go=false; for(int p=0;p<2&&!go;p++){ const double t=tn[p]; if(sm2[p]*bs>=t){go=true;break;} if(!na)continue; double all=bs*sm2[p]; for(int a=0;a<na;a++)all*=ra[a]; if(all<t)continue; // even with every open detector explained at once
                  int od[16]; for(int a=0;a<na;a++){int y=a; const double v=mxU[p][ia[a]]; while(y>0&&mxU[p][ia[od[y-1]]]<v){od[y]=od[y-1];y--;} od[y]=a;}
                  double q=bs; for(int a=0;a<na;a++){ q*=ra[od[a]]; if(mxU[p][ia[od[a]]]*q>=t){go=true;break;} } }
              if(!go)continue; } // no state can reach the cut with this class
            for(int a=0;a<k;a++){ const int sl=M.slot[dl[a]],b=ci[x0+a]; fs[sl]=fn[a]; fi[sl]=1/fn[a]; FO[b]=(float)fi[sl]; const float z=(float)std::min(1.0,rt2[a]*(1+1e-6)); mxU[0][b]*=z; mxU[1][b]*=z; }
            __m512i bv[16]; __m512 f0[16],f1[16],f2[16]; for(int a=0;a<k;a++){bv[a]=_mm512_set1_epi32(1u<<ci[x0+a]);f0[a]=_mm512_set1_ps((float)fn[a]);f1[a]=_mm512_set1_ps((float)fo[a]);f2[a]=_mm512_set1_ps((float)rt2[a]);}
            const __m512 vo=_mm512_set1_ps((float)o),vt=_mm512_set1_ps((float)tn[0]),vt1=_mm512_set1_ps((float)tn[1]); __m512i id=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15); const __m512i i16=_mm512_set1_epi32(16);
            for(int x=0;x<n;x+=16,id=_mm512_add_epi32(id,i16)){ const __mmask16 lv=n-x>=16?0xffff:(__mmask16)((1u<<(n-x))-1); const __m512i U=_mm512_loadu_si512(&Uc[x]); __m512 S=_mm512_loadu_ps(&Sf[x]),t=_mm512_mul_ps(S,vo);
              if(cov){ const __m512i V=_mm512_loadu_si512(&Vc[x]); for(int a=0;a<k;a++){ const __mmask16 u=_mm512_test_epi32_mask(U,bv[a]); t=_mm512_mask_mul_ps(t,_mm512_testn_epi32_mask(V,bv[a]),t,_mm512_mask_blend_ps(u,f0[a],f1[a])); S=_mm512_mask_mul_ps(S,u,S,f2[a]); } }
              else for(int a=0;a<k;a++){ const __mmask16 u=_mm512_test_epi32_mask(U,bv[a]); t=_mm512_mul_ps(t,_mm512_mask_blend_ps(u,f0[a],f1[a])); S=_mm512_mask_mul_ps(S,u,S,f2[a]); }
              if(hit)_mm512_storeu_ps(&Sf[x],S);
              const __mmask16 ok=_mm512_mask_cmp_ps_mask(lv,t,_mm512_mask_blend_ps(_mm512_movepi32_mask(U),vt,vt1),_CMP_GE_OQ); if(ok){_mm512_mask_compressstoreu_ps(&vf[c],ok,t);_mm512_mask_compressstoreu_epi32(&out[c],ok,id);c+=__builtin_popcount(ok);} }
            if(!c){ if(later)go=test(q,m0,later); continue; } B.room(c+8); grow(n+c); const u64*ma=&mm[m*W]; const u64 z=zm[m]; if(L)tp.open(MECH,m,n);
            for(int e=0;e<c;e++){ int x=out[e]; dw[e]=B.w[x]*o; u64 hh=B.h[x]^z; int j=B.find(hh); if(j<0){ j=B.n++; for(int a=0;a<W;a++){B.A[a][j]=B.A[a][x]^ma[a];B.P[a][j]=B.P[a][x];} const uint32_t u=Uc[x]^(cmk&~Vc[x])^(ob<<31); Uc[j]=u; Vc[j]=Vc[x]; Sf[j]=0; AU|=u&~log31; B.h[j]=hh;B.lk[j]=B.lk[x];B.w[j]=0;B.put(j);} par[e]=j; if(L)tp.e.push_back({x,j,dw[e]}); }
            if(L)tp.close();
            for(int e=0;e<c;e++){const int j=par[e];B.w[j]+=dw[e];const double v=Sf[j]+=vf[e]; uint32_t u=Uc[j]; const int sec=u>>31; if(v>sm2[sec])sm2[sec]=v; u&=~log31; float*mx=mxU[sec]; while(u){const int b=__builtin_ctz(u);u&=u-1;if(v>mx[b])mx[b]=(float)v;} }
            nwork+=c; if(B.n>4*K){ store(); shrink(); load(); for(int b=0;b<32;b++)FO[b]=(float)fi[Wn.sl[b]]; } if(later)go=test(q,m0,later); } }
          thr[0]=th0*icum[Wn.b-1]; thr[1]=th1*icum[Wn.b-1];
          { uint32_t y=Wn.all&AU; while(y){ const int b=__builtin_ctz(y); y&=y-1; const int sl=Wn.sl[b]; const double vb=bv[Wn.last[b]],z=vb*fi[sl]; if(z>=0.97)continue; // the skipped classes together took away part of what could explain this detector
              const __m512i bb=_mm512_set1_epi32(1u<<b); const __m512 zz=_mm512_set1_ps((float)z); const int n=B.n; for(int x=0;x<n;x+=16){ const __m512 S=_mm512_loadu_ps(&Sf[x]); _mm512_storeu_ps(&Sf[x],_mm512_mask_mul_ps(S,_mm512_test_epi32_mask(_mm512_loadu_si512(&Uc[x]),bb),S,zz)); } fs[sl]=vb; fi[sl]=1/vb; } }
          store(); } }
#else
        {
        // open detectors that are unsatisfied, or covered by a leak, in some state, and the best score: a mechanism whose detectors are satisfied everywhere is often skipped
        u64 AU[W],AP[W]; double smx=0; const u64 nolog=~(1ULL<<63);
        { for(int k=0;k<W;k++){ u64 au=0,ap=0; const u64*a=B.A[k].data(),*p=B.P[k].data(); const u64 o=O[k]; for(int x=0;x<B.n;x++){au|=(a[x]^o)&~p[x];ap|=p[x];} AU[k]=au;AP[k]=ap; } AU[W-1]&=nolog; const double*S=B.s.data(); for(int x=0;x<B.n;x++)smx=S[x]>smx?S[x]:smx; }
        for(int m=M.mptr[i];m<M.mptr[i+1];m++){ const int n=B.n,k=M.dptr[m+1]-M.dptr[m]; const int*dl=M.dlist+M.dptr[m]; double o=odds[m]; if(o<=0)continue; thr[0]*=ir[m]; thr[1]*=ir[m]; nwork+=n; const int ob=M.mobs[m]?1:0; const double tn[2]={thr[ob],thr[1-ob]}; // threshold by the sector of the parent
          if((int)out.size()<n+16){out.resize(2*n+16);val.resize(2*n+16);par.resize(2*n+16);dw.resize(2*n+16);} int c=0;
          double fo[16],fn[16],rt2[16]; int sll[16]; for(int a=0;a<k;a++){int sl=sll[a]=M.slot[dl[a]]; fo[a]=fi[sl]; const double v=vat(M.dptr[m]+a);rt2[a]=v*fi[sl];fn[a]=v;fs[sl]=v;fi[sl]=1/v; }
          { const u64*ma=&mm[m*W]; u64 hit=0; for(int a=0;a<W;a++)hit|=ma[a]&AU[a]; if(!hit){ double bd=smx*o; for(int a=0;a<k;a++)if(!(AP[sll[a]>>6]>>(sll[a]&63)&1))bd*=fn[a]; if(bd<std::min(tn[0],tn[1]))continue; } }
          for(int x=0;x<n;x++){ double S=B.s[x],t=S*o; for(int a=0;a<k;a++){int sl=sll[a],wd=sl>>6;u64 b=1ULL<<(sl&63); if(B.P[wd][x]&b)continue; if((B.A[wd][x]^O[wd])&b){t*=fo[a];S*=rt2[a];}else t*=fn[a];} B.s[x]=S; if(t>=tn[B.A[W-1][x]>>63]){val[c]=t;out[c]=x;c++;} }
          if(!c)continue; B.room(c+8); const u64*ma=&mm[m*W]; const u64 z=zm[m]; if(L)tp.open(MECH,m,n);
          for(int e=0;e<c;e++){ int x=out[e]; dw[e]=B.w[x]*o; u64 hh=B.h[x]^z; int j=B.find(hh); if(j<0){ j=B.n++; for(int a=0;a<W;a++){B.A[a][j]=B.A[a][x]^ma[a];B.P[a][j]=B.P[a][x];AU[a]|=(B.A[a][j]^O[a])&~B.P[a][j];} AU[W-1]&=nolog; B.h[j]=hh;B.lk[j]=B.lk[x];B.w[j]=0;B.s[j]=0;B.put(j);} par[e]=j; if(L)tp.e.push_back({x,j,dw[e]}); }
          if(L)tp.close();
          for(int e=0;e<c;e++){const int j=par[e];B.w[j]+=dw[e];const double v=B.s[j]+=val[e];if(v>smx)smx=v;}
          nwork+=c; shrink(); } }
#endif
        // close detector i: a leaked qubit with a kick vector led by i fixes its parity through its channel T; the others must already match
        const int wi=si>>6; const u64 bi=1ULL<<(si&63); N.n=0; N.reserve(B.n+16); const int p0=M.pptr[i],p1=M.pptr[i+1]; bool pv=anyleak&&p1>p0; int npv=0; if((int)par.size()<B.n+1)par.resize(2*B.n+16);
        if((int)am.size()<B.n+8)am.resize(2*B.n+64);
        auto active=[&](u128 l,int*act){int na=0;for(int p=p0;p<p1&&na<32;p++){int q=M.pq[p],b=M.pr[p]%F;u128 t=l;while(t){int e=(int)(t&0xffff);if((e>>F)==q+1){if(e>>b&1)act[na++]=p;break;}t>>=16;}}return na;};
        bool fast=false; // the active pivots of every state are already in am
        auto pivots=[&](){ // merge only among the pivoted states
          int base=N.n; u64 c2=256; while(c2<(u64)npv*8)c2*=2; if(N.idx.size()<c2)N.idx.resize(c2); N.mask=c2-1; std::memset(N.idx.data(),0xff,c2*sizeof(int));
          for(int p=p0;p<p1;p++){int a=M.pq[p]*F+M.pr[p]%F; if(M.pr[p]<=dec[M.pq[p]]&&M.pr[p]>dec[M.pq[p]]-F)QM[a*W+wi]&=~bi;}
          freshmemo();
          for(int y0=0;y0<npv;y0++){ int x=par[y0]; u128 l=B.lk[x]; int act[32],na=0; if(L||!fast)na=active(l,act); else { u64 y=am[x]; while(y&&na<32){act[na++]=p0+__builtin_ctzll(y);y&=y-1;} } na=std::min(na,7); const int nb=1<<(na-1);
            for(int c=0;c<nb;c++){ u64 a[W],hh=B.h[x]; for(int k=0;k<W;k++)a[k]=B.A[k][x]; int cur=(a[wi]&bi)?1:0; double fac=1; int code[8];
              for(int y=1;y<=na;y++){ int p=act[y%na],ap=y<na?(c>>(y-1)&1):(cur!=s[i]); code[y-1]=4*p+2*cur+(cur^ap); fac*=TT[code[y-1]]; if(ap){for(int k=0;k<W;k++)a[k]^=vm[p*W+k];hh^=zv[p];cur^=1;} }
              if(!(fac>0))continue; double wt=B.w[x]*fac; int j=N.find(hh);
              if(j>=0){double lk1=N.s[j]/N.w[j]; N.w[j]+=wt; N.s[j]+=wt*lk1;}
              else { N.reserve(N.n+2); j=N.n++; for(int k=0;k<W;k++){N.A[k][j]=a[k];N.P[k][j]=0;} N.h[j]=hh;N.lk[j]=l;N.w[j]=wt; N.s[j]=wt*look(N,j,true);
                if((u64)(N.n-base)*2>N.mask){ u64 c3=(N.mask+1)*2; if(N.idx.size()<c3)N.idx.resize(c3); N.mask=c3-1; std::memset(N.idx.data(),0xff,c3*sizeof(int)); for(int y=base;y<N.n;y++)N.put(y);} else N.put(j); }
              if(L){tp.e.push_back({x,j,wt});tp.f.push_back(fac);tp.aux.push_back((int)tp.pl.size());tp.pl.push_back(na);for(int y=0;y<na;y++)tp.pl.push_back(code[y]);} } } };
#ifdef V8
        if(!L){ const int n=B.n; if((int)mk.size()<n/8+2)mk.resize(n/4+64); const __m512i vb=_mm512_set1_epi64(bi),vo=_mm512_set1_epi64(O[wi]); for(int x=0;x<n;x+=8)mk[x>>3]=_mm512_testn_epi64_mask(_mm512_xor_si512(_mm512_loadu_si512(&B.A[wi][x]),vo),vb)&B.lane(n-x);
          if(pv&&p1-p0<=64){ fast=true; const int nb4=(n+3)/4; std::fill(am.begin(),am.begin()+n,0); u64 any=0; const u64 fm=(1u<<F)-1;
            for(int p=p0;p<p1;p++){ const int f=1<<(M.pr[p]%F),e=((M.pq[p]+1)<<F)|f; const __m512i va=_mm512_set1_epi16((short)(~fm|f)),ve=_mm512_set1_epi16((short)e); const u64 bp=1ULL<<(p-p0);
              for(int z=0;z<nb4;z++){ const __mmask32 h=_mm512_cmpeq_epi16_mask(_mm512_and_si512(_mm512_loadu_si512(&B.lk[4*z]),va),ve); if(h)for(int y=0;y<4;y++)if(h>>(8*y)&0xff){am[4*z+y]|=bp;any=1;} } }
            if(any)for(int x=0;x<n;x++)if(am[x]){ par[npv++]=x; mk[x>>3]&=~(1<<(x&7)); } }
          else if(pv)for(int x=0;x<n;x++){ u128 l=B.lk[x]; int act[32]; if(l&&active(l,act)){ par[npv++]=x; mk[x>>3]&=~(1<<(x&7)); } }
          if(npv)pivots(); B.squeeze(mk.data()); if(npv)B.append(N); }
        else
#endif
        { if(L)tp.open(CLOSE,i,B.n);
          for(int x=0;x<B.n;x++){ bool uns=((B.A[wi][x]^O[wi])&bi)!=0; u128 l=B.lk[x]; int act[32];
          if(pv&&l&&active(l,act)){ par[npv++]=x; continue; }
          if(uns)continue; int j=N.push(B,x); if(L){tp.e.push_back({x,j,B.w[x]});tp.f.push_back(1.0);tp.aux.push_back(-1);} }
          if(npv)pivots();
          if(L)tp.close();
          std::swap(B,N); }
        O[wi]&=~bi; fs[si]=fi[si]=1; for(int x=0;x<B.n;x++)B.A[wi][x]&=~bi; if(s[i])for(int x=0;x<B.n;x++)B.h[x]^=zs[si]; // slot i is free again
        // forget old leak flags and merge the states that become equal
        if(anyleak&&M.eptr[i+1]>M.eptr[i]){ bool any=false; for(int x=0;x<B.n&&!any;x++)any=B.lk[x]!=0;
          if(any){ std::fill(kill.begin(),kill.end(),0); for(int k=M.eptr[i];k<M.eptr[i+1];k++)kill[M.eq[k]]|=1<<(M.er[k]%F);
            any=false; for(int x=0;x<B.n&&!any;x++){ u128 l=B.lk[x]; while(l){int e=(int)(l&0xffff);l>>=16;if(kill[(e>>F)-1]&e&((1<<F)-1)){any=true;break;}} } }
          if(any){
            const int n=B.n; N.n=0; N.reserve(n+16); N.index(n); if(L)tp.open(MAP,0,n);
            for(int x=0;x<n;x++){ u128 l=B.lk[x],o=0; u64 hh=B.h[x]; int sh2=0; while(l){int e=(int)(l&0xffff);l>>=16;int q=(e>>F)-1;int kl=kill[q]&e&((1<<F)-1); if(kl){for(int b=0;b<F;b++)if(kl>>b&1)hh^=zl[q*F+b]; e&=~kl;} if(e&((1<<F)-1)){o|=(u128)e<<sh2;sh2+=16;}}
              int j=N.find(hh); if(j>=0){N.w[j]+=B.w[x];N.s[j]+=B.s[x];} else {j=N.push(B,x); N.h[j]=hh;N.lk[j]=o; N.put(j);} if(L)tp.e.push_back({x,j,1.0}); }
            if(L)tp.close(); std::swap(B,N); } }
        // keep the best K and everything above dcut times the best
        if(B.n>K||C.dcut>0){ double cut=0; bests(); if(B.n>K){sc.resize(B.n); for(int x=0;x<B.n;x++)sc[x]=B.s[x]/sb[B.A[W-1][x]>>63]; std::nth_element(sc.begin(),sc.begin()+K,sc.end(),std::greater<double>()); cut=sc[K];}
          cut=std::max(cut,C.dcut); keep(cut,true); }
        double tot=0; for(int x=0;x<B.n;x++)tot+=B.w[x]; if(!(tot>0)){dead=true;break;} if(O2.pre)O2.pre[(size_t)sh*nd+i]=(float)(lev+std::log(tot)+cn[i]);
        if(tot<1e-60){ double t=1/tot; for(int x=0;x<B.n;x++){B.w[x]*=t;B.s[x]*=t;} lev+=std::log(tot); if(L){tp.open(SCALE,0,B.n,t);tp.close();} }
        B.index(B.n); nwork+=B.n;
      }
      double q[2]={0,0}; if(!dead)for(int x=0;x<B.n;x++)q[B.A[W-1][x]>>63]+=B.w[x];
      llr[sh]=dead?0:std::log(std::max(q[1],1e-300))-std::log(std::max(q[0],1e-300)); logev[sh]=dead?-1e300:lev+std::log(q[0]+q[1])+lz; if(work)work[sh]=nwork;
      if(L&&!dead){ // backward pass
        const double Z=q[0]+q[1]; const int lb=O2.lab?O2.lab[sh]:0; const double lw=q[lb]>1e-6*Z?O2.labw:0; // a label that the beam gave up on carries no usable gradient
        if((int)A1.size()<B.n)A1.resize(B.n); 
        for(int x=0;x<B.n;x++){ int o=(int)(B.A[W-1][x]>>63); A1[x]=(O2.evw-lw)/Z+(lw!=0&&o==lb?lw/q[lb]:0); }
        size_t aux=tp.aux.size(),fp=tp.f.size(),lp=tp.lk.size();
        for(size_t t=tp.op.size();t-->0;){ const Op&op=tp.op[t]; const Ent*e=tp.e.data()+op.a; const size_t n=op.b-op.a;
          if(op.type==MECH){ const double o=odds[op.id]; if(tmp.size()<n)tmp.resize(2*n); double a=0; for(size_t k=0;k<n;k++){double d=A1[e[k].j];a+=d*e[k].v;tmp[k]=o*d;} pm[2*op.id+mb[op.id]]+=a; for(size_t k=0;k<n;k++)A1[e[k].x]+=tmp[k]; }
          else if(op.type==BIRTH){ const int q=M.bq[op.id],r=M.br[op.id],g=q*R+r,pb=(r+F-1)%F; const double pl=M.pB[g]; aux-=n; fp-=2*n; lp-=n; double occ=0;
            for(size_t k=0;k<n;k++){ const double fa=tp.f[fp+2*k],fc=tp.f[fp+2*k+1],w=e[k].v,a=A1[e[k].x]*fa,h=e[k].j>=0?A1[e[k].j]*fc:0; A1[e[k].x]=a+h; occ+=h*w; const int ty=tp.aux[aux+k];
              if(ty==1){cs[g]+=h*w;cd[g]+=a*w;} else if(ty==0)cb[g]+=h*w;
              else { double tot=pl; u128 t=tp.lk[lp+k]; while(t){int e2=(int)(t&0xffff);t>>=16;if(e2>>pb&1)tot+=M.H[((e2>>F)-1)*nq+q];} cb[g]+=h*w*pl/tot;
                t=tp.lk[lp+k]; while(t){int e2=(int)(t&0xffff);t>>=16;if(e2>>pb&1){int z=((e2>>F)-1)*nq+q;ch[2*z]+=h*w*M.H[z]/tot;ch[2*z+1]+=(a+h)*w;}} } }
            if(O2.occ)O2.occ[(size_t)sh*nq*R+g]=(float)occ; }
          else if(op.type==SCALE){ for(int x=0;x<op.n0;x++)A1[x]*=op.c; }
          else { if((int)A2.size()<op.n0)A2.resize(op.n0+op.n0/2+16); std::fill(A2.begin(),A2.begin()+op.n0,0.0);
            if(op.type==MAP)for(size_t k=0;k<n;k++)A2[e[k].x]+=A1[e[k].j];
            else { aux-=n; fp-=n; for(size_t k=0;k<n;k++){ double a=A1[e[k].j]; A2[e[k].x]+=tp.f[fp+k]*a; int c=tp.aux[aux+k]; if(c>=0){double d=a*e[k].v;int na=tp.pl[c];for(int y=1;y<=na;y++)ct[8*(tp.pl[c+y]>>2)+4*qb[tp.pl[c+y]>>2]+(tp.pl[c+y]&3)]+=d;} } }
            std::swap(A1,A2); }
        } }
    }
#ifdef V8
    _mm_setcsr(csr);
#endif
    if(L){
      #pragma omp critical
      { for(int m=0;m<2*nm;m++)O2.pm[m]+=pm[m]; for(int k=0;k<nq*R;k++){O2.cb[k]+=cb[k];O2.cs[k]+=cs[k];O2.cd[k]+=cd[k];} for(int k=0;k<8*np;k++)O2.ct[k]+=ct[k]; for(int k=0;k<2*nq*nq;k++)O2.ch[k]+=ch[k]; } }
  }
}
// weak classes first, strong ones last, grouped so that every window touches at most 31 detectors
struct Perm{ std::vector<int> old,dptr,dlist,mobs,tlist,dpos,ms; std::vector<double> mp,mp1; };
static void reorder(const Model&M,Model&Q,Perm&P,int W){ const int nm=M.nm,nd=M.nd; P.old.clear(); P.old.reserve(nm);
  for(int i=0;i<nd;i++){ const int a=M.mptr[i],b=M.mptr[i+1],n=b-a; std::vector<std::vector<u64>> v(n,std::vector<u64>(W,0)); for(int m=a;m<b;m++)for(int x=M.dptr[m];x<M.dptr[m+1];x++){int sl=M.slot[M.dlist[x]];v[m-a][sl>>6]|=1ULL<<(sl&63);}
    std::vector<int> left,group; std::vector<std::vector<int>> wins; std::vector<u64> cur(W,0); for(int m=0;m<n;m++)if(M.mp[a+m]>=3e-4)group.push_back(m); else left.push_back(m);
    auto cnt=[&](const std::vector<u64>&t){int c=0;for(u64 x:t)c+=__builtin_popcountll(x);return c;}; for(int m:group)for(int k=0;k<W;k++)cur[k]|=v[m][k];
    while(true){ while(!left.empty()){ int best=-1,bc=99; for(int y=0;y<(int)left.size();y++){ int c=0; for(int k=0;k<W;k++)c+=__builtin_popcountll(v[left[y]][k]&~cur[k]); if(c<bc){bc=c;best=y;if(!c)break;} } if(cnt(cur)+bc>31)break; for(int k=0;k<W;k++)cur[k]|=v[left[best]][k]; group.push_back(left[best]); left[best]=left.back(); left.pop_back(); }
      std::sort(group.begin(),group.end(),[&](int x,int y){return M.mp[a+x]!=M.mp[a+y]?M.mp[a+x]<M.mp[a+y]:x<y;}); wins.push_back(group); group.clear(); std::fill(cur.begin(),cur.end(),0); if(left.empty())break; }
    for(size_t w=wins.size();w-->0;)for(int m:wins[w])P.old.push_back(a+m); }
  Q=M; P.dptr.assign(nm+1,0); P.mobs.resize(nm); P.mp.resize(nm); P.ms.resize(nm); P.mp1.resize(nm); P.dlist.clear(); P.tlist.assign(M.tptr[nd]+1,0); std::vector<int> seen(nd,0); P.dpos.clear();
  for(int m=0;m<nm;m++){ const int o=P.old[m]; for(int x=M.dptr[o];x<M.dptr[o+1];x++){const int d=M.dlist[x]; P.dlist.push_back(d); const int t=M.tptr[d]+seen[d]++; P.tlist[t]=m; P.dpos.push_back(t);} P.dptr[m+1]=(int)P.dlist.size(); P.mobs[m]=M.mobs[o]; P.mp[m]=M.mp[o]; P.ms[m]=M.ms?M.ms[o]:-1; P.mp1[m]=M.mp1?M.mp1[o]:M.mp[o]; }
  Q.dptr=P.dptr.data();Q.dlist=P.dlist.data();Q.mobs=P.mobs.data();Q.mp=P.mp.data();Q.ms=P.ms.data();Q.mp1=P.mp1.data();Q.tlist=P.tlist.data();Q.dpos=P.dpos.data(); }
extern "C" void lt11(const int*dim,const int*const*ip,const double*const*dp,const int*ci,const double*cd,int nshots,const uint8_t*syn,double*llr,double*logev,double*work,
                    int learn,double evw,double labw,const uint8_t*lab,double*const*op,float*occ,float*pre,int threads,const uint8_t*raw,int nk){
  Model M; M.raw=raw;M.nk=nk; M.nd=dim[0];M.nm=dim[1];M.nq=dim[2];M.R=dim[3];M.F=dim[4]; int W=dim[5],k=0;
  M.slot=ip[k++];M.mptr=ip[k++];M.dptr=ip[k++];M.dlist=ip[k++];M.mobs=ip[k++];M.bptr=ip[k++];M.bq=ip[k++];M.br=ip[k++];M.pptr=ip[k++];M.pq=ip[k++];M.pr=ip[k++];M.vptr=ip[k++];M.vlist=ip[k++];M.vobs=ip[k++];
  M.eptr=ip[k++];M.eq=ip[k++];M.er=ip[k++];M.optr=ip[k++];M.olist=ip[k++];M.tptr=ip[k++];M.tlist=ip[k++];M.lay=ip[k++];M.gptr=ip[k++];M.glist=ip[k++];M.gnew=ip[k++];M.gpiv=ip[k++];M.dpos=ip[k++];M.ms=ip[k++];M.ps=ip[k++];
  M.mp=dp[0];M.pB=dp[1];M.pD=dp[2];M.T=dp[3];M.H=dp[4];M.mp1=dp[5]; Cfg C; C.K=ci[0];C.la=ci[1];C.maxleak=std::min(ci[2],8);C.lag=ci[3];C.delta=cd[0];C.alpha=cd[1];C.alpha2=cd[2];C.dcut=cd[3];C.flo=cd[4];
  Out O; std::memset(&O,0,sizeof(O)); O.pre=pre; if(learn){O.pm=op[0];O.cb=op[1];O.cs=op[2];O.cd=op[3];O.ct=op[4];O.ch=op[5];O.occ=occ;O.evw=evw;O.labw=labw;O.lab=lab;}
  Model Q; Perm P; reorder(M,Q,P,W); std::vector<double> pmt; double*pmo=O.pm; if(learn){pmt.assign(2*M.nm,0);O.pm=pmt.data();}
  #define GO(w) if(W==w){ if(learn)run<w,true>(Q,C,nshots,syn,llr,logev,work,O,threads); else run<w,false>(Q,C,nshots,syn,llr,logev,work,O,threads); }
  GO(1) GO(2) GO(3) GO(4)
  if(learn)for(int m=0;m<M.nm;m++){pmo[2*P.old[m]]+=pmt[2*m];pmo[2*P.old[m]+1]+=pmt[2*m+1];}
}
