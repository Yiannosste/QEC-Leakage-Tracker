// Leak-tracking decoder with a backward pass.
// Forward: sum over (open parities, logical bit, leaked qubits), kept to the best K states (beam).
// Backward: runs over the recorded beam and returns, for every shot, how likely each error, leak, return and kick was given the syndrome.
// Side information: a raw measured bit can choose between two rates of a mechanism and between two channels of a pivot (a measured 0 is more often a decayed 1).
// W = number of 64-bit words of the parity vector (last bit = logical). A mechanism with odds o adds o*w(x) to state x^m, in place.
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
struct Cfg{ int K,la,maxleak,lag; double delta,alpha,alpha2,dcut; };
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
struct Out{ double *pm,*cb,*cs,*cd,*ct,*ch; float*occ; double evw,labw; const uint8_t*lab; float*pre; int ns,mf,mode; int*ids; double*lps; };

template<int W,bool L> static void run(const Model&M,const Cfg&C,int nshots,const uint8_t*syn,double*llr,double*logev,double*work,const Out&O2,int threads){
  const int nd=M.nd,nm=M.nm,nq=M.nq,F=M.F,R=M.R,K=C.K,LB=64*W-1; const int np=M.pptr[nd];
  std::vector<double> odds0(nm); double lz0=0; std::vector<int> sml; for(int m=0;m<nm;m++){odds0[m]=M.mp[m]/(1-M.mp[m]); if(M.raw&&M.ms[m]>=0)sml.push_back(m); else lz0+=std::log1p(-M.mp[m]);}
  bool anyleak=false; for(int k=0;k<M.bptr[nd];k++){double p=M.pB[M.bq[k]*R+M.br[k]];if(p>0){lz0+=std::log1p(-p);anyleak=true;}}
  u64 sd=12345; std::vector<u64> zs(64*W),zl(nq*F); for(auto&x:zs)x=sm(sd); for(auto&x:zl)x=sm(sd);
  std::vector<u64> mm(nm*W),zm(nm),vm(std::max(np,1)*W),zv(std::max(np,1));
  auto mk=[&](const int*l,int n,int obs,u64*a,u64&z){for(int k=0;k<W;k++)a[k]=0;z=0;for(int k=0;k<n;k++){int sl=M.slot[l[k]];a[sl>>6]^=1ULL<<(sl&63);z^=zs[sl];}if(obs){a[W-1]^=1ULL<<63;z^=zs[LB];}};
  for(int m=0;m<nm;m++)mk(M.dlist+M.dptr[m],M.dptr[m+1]-M.dptr[m],M.mobs[m],&mm[m*W],zm[m]);
  for(int p=0;p<np;p++)mk(M.vlist+M.vptr[p],M.vptr[p+1]-M.vptr[p],M.vobs[p],&vm[p*W],zv[p]);
  #pragma omp parallel num_threads(threads)
  { Beam<W> B,N; std::vector<double> f(nd),g(nd),gg(nd),gi(nd),sfx(M.tptr[nd]+1),tot0(nd),term(M.dptr[nm]),sc,cov(nd); std::vector<int> out,par; std::vector<double> val,dw;
    std::vector<double> QF(nq*F),QL(nq*(R+1)); std::vector<u64> QM(nq*F*W); std::vector<int> dec(nq); std::vector<char> isopen(nd),chq(nq); double fs[64*W],fi[64*W],cs2[64*W];
    std::vector<unsigned char> kill(nq); std::vector<double> odds(odds0),rt(M.mp,M.mp+nm),TT(4*std::max(np,1)),cn(O2.pre?nd:0); std::vector<char> mb(nm,0),qb(std::max(np,1),0); Tape tp; std::vector<double> A1,A2,tmp,pm,cb,cs,cd,ct,ch; if(L){ch.assign(2*nq*nq,0);pm.assign(2*nm,0);cb.assign(nq*R,0);cs.assign(nq*R,0);cd.assign(nq*R,0);ct.assign(8*std::max(np,1),0);}
    #pragma omp for schedule(dynamic,4)
    for(int sh=0;sh<nshots;sh++){ const uint8_t*s=syn+(size_t)sh*nd; double nwork=0; if(L)tp.clear(); double lz=lz0; const uint8_t*rw=M.raw?M.raw+(size_t)sh*M.nk:nullptr;
      for(int m:sml){ mb[m]=rw[M.ms[m]]; const double p=mb[m]?M.mp1[m]:M.mp[m]; rt[m]=p; odds[m]=p/(1-p); lz+=std::log1p(-p); }
      if(anyleak)for(int p=0;p<np;p++){ qb[p]=rw&&M.ps[p]>=0?rw[M.ps[p]]:0; std::memcpy(&TT[4*p],M.T+8*p+4*qb[p],4*sizeof(double)); }
      if(O2.pre){ double a=0; for(int i=0;i<nd;i++){ for(int m=M.mptr[i];m<M.mptr[i+1];m++)a+=std::log1p(-rt[m]); for(int k=M.bptr[i];k<M.bptr[i+1];k++)a+=std::log1p(-M.pB[M.bq[k]*R+M.br[k]]); cn[i]=a; } }
      // look-ahead odds f[i]: chance that some mechanism flips i, given the observed neighbours (damped fixed point)
      for(int i=0;i<nd;i++){double q=0;for(int t=M.tptr[i];t<M.tptr[i+1];t++)q+=odds[M.tlist[t]];f[i]=std::min(q,0.5);}
      auto prod=[&](){ for(int i=0;i<nd;i++){gg[i]=s[i]?1.0/std::max(f[i],1e-4):f[i];gi[i]=1.0/gg[i];} for(int m=0;m<nm;m++){double w=odds[m];for(int k=M.dptr[m];k<M.dptr[m+1];k++)w*=gg[M.dlist[k]];term[m]=w;} };
      for(int it=0;it<C.la;it++){ prod(); for(int i=0;i<nd;i++){double q=0;for(int t=M.tptr[i];t<M.tptr[i+1];t++)q+=term[M.tlist[t]];g[i]=clampd(q*gi[i],1e-5,0.9);} for(int i=0;i<nd;i++)f[i]=std::sqrt(f[i]*g[i]); }
      prod(); for(int i=0;i<nd;i++){double q=0;for(int t=M.tptr[i+1]-1;t>=M.tptr[i];t--){sfx[t]=q*gi[i];q+=term[M.tlist[t]];}tot0[i]=q*gi[i];}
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
      auto look=[&](Beam<W>&X,int i)->double{ double r=1; u128 l=X.lk[i];
        if(l){ u64 pm[W]; for(int k=0;k<W;k++)pm[k]=0; while(l){int e=(int)(l&0xffff);l>>=16;int q=(e>>F)-1;for(int b=0;b<F;b++)if(e>>b&1){int a=q*F+b;r*=QF[a];for(int k=0;k<W;k++)pm[k]|=QM[a*W+k];} if(dec[q]>=0&&(e>>(dec[q]%F)&1))r*=QL[q*(R+1)+dec[q]];}
          for(int k=0;k<W;k++){X.P[k][i]=pm[k];u64 y=pm[k];while(y){int b=__builtin_ctzll(y);y&=y-1;r*=cs2[64*k+b];}} }
        for(int k=0;k<W;k++){u64 x=(X.A[k][i]^O[k])&~X.P[k][i]; if(k==W-1)x&=~(1ULL<<63); while(x){int b=__builtin_ctzll(x);x&=x-1;r*=fs[64*k+b];}} return r; };
      auto keep=[&](double c,bool ge){ int j=0; if(L)tp.open(MAP,0,B.n); for(int i=0;i<B.n;i++)if(ge?B.s[i]>=c:B.s[i]>c){ if(L)tp.e.push_back({i,j,1.0}); if(j!=i)B.move(i,j); j++; } if(L){tp.close(); if(j==B.n){tp.e.resize(tp.op.back().a);tp.op.pop_back();}} B.n=j; };
      auto shrink=[&](){ if(B.n<=4*K)return; sc.assign(B.s.begin(),B.s.begin()+B.n); std::nth_element(sc.begin(),sc.begin()+2*K,sc.end(),std::greater<double>()); keep(sc[2*K],false); B.index(B.n); };
      auto scale=[&](int sl,double rt){ const int n=B.n; const int k=sl>>6; const u64 bit=1ULL<<(sl&63),o=O[k]; const u64*a=B.A[k].data(),*p=B.P[k].data(); double*S=B.s.data();
        for(int i=0;i<n;i++){ u64 x=(a[i]^o)&~p[i]&bit; S[i]*= x?rt:1.0; } };
      for(int i=0;i<nd&&!dead;i++){
        const int si=M.slot[i]; int nch=0;
        for(int x=M.optr[i];x<M.optr[i+1];x++){int j=M.olist[x],sl=M.slot[j]; if(s[j])O[sl>>6]|=1ULL<<(sl&63); fs[sl]=fi[sl]=1; if(anyleak){cs2[sl]=cov[j];isopen[j]=1;for(int p=M.pptr[j];p<M.pptr[j+1];p++)if(M.pr[p]<=dec[M.pq[p]]&&M.pr[p]>dec[M.pq[p]]-F){setQ(M.pq[p],M.pr[p],i);if(!chq[M.pq[p]]){chq[M.pq[p]]=1;nch++;}}} }
        for(int x=M.optr[i];x<M.optr[i+1];x++){int j=M.olist[x],sl=M.slot[j]; double v=clampd(tot0[j],1e-6,0.9); if(s[j])scale(sl,v); fs[sl]=v;fi[sl]=1/v;}
        if(nch){ for(int x=0;x<B.n;x++){u128 l=B.lk[x]; while(l){ if(chq[(int)((l&0xffff)>>F)-1]){B.s[x]=B.w[x]*look(B,x);break;} l>>=16; }} std::fill(chq.begin(),chq.end(),0); }
        double best=0; for(int x=0;x<B.n;x++)best=std::max(best,B.s[x]); double thr=best*C.delta;
        for(int k=M.bptr[i];k<M.bptr[i+1];k++){ int q=M.bq[k],r=M.br[k]; double pl=M.pB[q*R+r],pd=M.pD[q*R+r]; if(pl<=0)continue; double o=pl/(1-pl),sv=(1-pd)/(1-pl),rt=pd/(1-pl); int cbit=r%F,pb=(r+F-1)%F; u64 zc=zl[q*F+cbit]; const int n=B.n; B.room(n+8);
          thr/=(1-pl); nwork+=n; dec[q]=r;setQ(q,r,i); int a=q*F+cbit; double ub=QF[a]*QL[q*(R+1)+r]; for(int k2=0;k2<W;k2++){u64 y=QM[a*W+k2]; while(y){int b=__builtin_ctzll(y);y&=y-1;ub*=std::max(1.0,cs2[64*k2+b]*fi[64*k2+b]);}}
          if(L)tp.open(BIRTH,k,n);
          for(int x=0;x<n;x++){ u128 l=B.lk[x]; int e=0,shf=0; if(l){u128 t=l;while(t){if((int)((t&0xffff)>>F)==q+1){e=(int)(t&0xffff);break;}t>>=16;shf+=16;}}
            bool was=r>0&&(e>>pb&1); u128 l2; double c,st=1; bool nb=false;
            if(!was&&l&&M.H&&r>0){ u128 t=l; while(t){int e2=(int)(t&0xffff);t>>=16; if(e2>>pb&1){double h=M.H[((e2>>F)-1)*nq+q]; if(h>0){st*=1-h;nb=true;}}} }
            if(!was){ c=nb?(1-(1-pl)*st)/(1-pl):o; if(e)l2=l|((u128)1<<(shf+cbit)); else { if(nl(l)>=C.maxleak){st=1;continue;} l2=lput(l,((q+1)<<F)|(1<<cbit),F);} } else { c=sv; l2=l|((u128)1<<(shf+cbit)); }
            double w0=B.w[x],s0=B.s[x]; if(was){ B.w[x]=w0*rt; B.s[x]=B.w[x]*look(B,x); } else if(nb){ B.w[x]=w0*st; B.s[x]=s0*st; }
            int j=-1;
            if(was||s0*c*ub>=thr){ j=B.n; for(int a=0;a<W;a++){B.A[a][j]=B.A[a][x];B.P[a][j]=B.P[a][x];} B.h[j]=B.h[x]^zc; B.lk[j]=l2; B.w[j]=w0*c; B.s[j]=B.w[j]*look(B,j); if(B.s[j]<thr)j=-1; else {B.n++; B.put(j);} }
            if(L&&(was||nb||j>=0)){tp.e.push_back({x,j,w0});tp.aux.push_back(was?1:nb?2:0);tp.f.push_back(was?rt:st);tp.f.push_back(c);tp.lk.push_back(nb?l:(u128)0);} }
          if(L)tp.close(); shrink(); }
        for(int m=M.mptr[i];m<M.mptr[i+1];m++){ const int n=B.n,k=M.dptr[m+1]-M.dptr[m]; const int*dl=M.dlist+M.dptr[m]; double o=odds[m]; if(o<=0)continue; thr/=(1-rt[m]); nwork+=n;
          if((int)out.size()<n+16){out.resize(2*n+16);val.resize(2*n+16);par.resize(2*n+16);dw.resize(2*n+16);} int c=0;
          double fo[16],fn[16],rt2[16]; int sll[16]; for(int a=0;a<k;a++){int sl=sll[a]=M.slot[dl[a]]; fo[a]=fi[sl]; double v=clampd(sfx[M.dpos[M.dptr[m]+a]],1e-6,0.9);rt2[a]=v*fi[sl];fn[a]=v;fs[sl]=v;fi[sl]=1/v; }
#ifdef __AVX512F__
          { __m512i bv[16],ov[16]; __m512d f0[16],f1[16],f2[16]; int wd[16]; for(int a=0;a<k;a++){int sl=sll[a];wd[a]=sl>>6;bv[a]=_mm512_set1_epi64(1ULL<<(sl&63));ov[a]=_mm512_set1_epi64(O[sl>>6]);f0[a]=_mm512_set1_pd(fn[a]);f1[a]=_mm512_set1_pd(fo[a]);f2[a]=_mm512_set1_pd(rt2[a]);}
            __m512d vo=_mm512_set1_pd(o),vt=_mm512_set1_pd(thr); __m256i id=_mm256_setr_epi32(0,1,2,3,4,5,6,7),i8=_mm256_set1_epi32(8);
            for(int x=0;x<n;x+=8,id=_mm256_add_epi32(id,i8)){ __mmask8 lv=n-x>=8?0xff:(__mmask8)((1<<(n-x))-1); __m512d S=_mm512_loadu_pd(&B.s[x]),t=_mm512_mul_pd(S,vo);
              for(int a=0;a<k;a++){ __m512i y=_mm512_loadu_si512(&B.A[wd[a]][x]); __mmask8 u=_mm512_test_epi64_mask(_mm512_xor_si512(y,ov[a]),bv[a]); __m512d fa=_mm512_mask_blend_pd(u,f0[a],f1[a]);
                if(anyleak){__mmask8 fr=_mm512_testn_epi64_mask(_mm512_loadu_si512(&B.P[wd[a]][x]),bv[a]);t=_mm512_mask_mul_pd(t,fr,t,fa);u&=fr;} else t=_mm512_mul_pd(t,fa); S=_mm512_mask_mul_pd(S,u,S,f2[a]); }
              _mm512_storeu_pd(&B.s[x],S);
              __mmask8 ok=_mm512_mask_cmp_pd_mask(lv,t,vt,_CMP_GE_OQ); if(ok){_mm512_mask_compressstoreu_pd(&val[c],ok,t);_mm256_mask_compressstoreu_epi32(&out[c],ok,id);c+=__builtin_popcount(ok);} } }
#else
          for(int x=0;x<n;x++){ double S=B.s[x],t=S*o; for(int a=0;a<k;a++){int sl=sll[a],wd=sl>>6;u64 b=1ULL<<(sl&63); if(B.P[wd][x]&b)continue; if((B.A[wd][x]^O[wd])&b){t*=fo[a];S*=rt2[a];}else t*=fn[a];} B.s[x]=S; if(t>=thr){val[c]=t;out[c]=x;c++;} }
#endif
          if(!c)continue; B.room(c+8); const u64*ma=&mm[m*W]; const u64 z=zm[m]; if(L)tp.open(MECH,m,n);
          for(int e=0;e<c;e++){ int x=out[e]; dw[e]=B.w[x]*o; u64 hh=B.h[x]^z; int j=B.find(hh); if(j<0){ j=B.n++; for(int a=0;a<W;a++){B.A[a][j]=B.A[a][x]^ma[a];B.P[a][j]=B.P[a][x];} B.h[j]=hh;B.lk[j]=B.lk[x];B.w[j]=0;B.s[j]=0;B.put(j);} par[e]=j; if(L)tp.e.push_back({x,j,dw[e]}); }
          if(L)tp.close();
          for(int e=0;e<c;e++){B.w[par[e]]+=dw[e];B.s[par[e]]+=val[e];}
          nwork+=c; shrink(); }
        // close detector i: a leaked qubit with a kick vector led by i fixes its parity through its channel T; the others must already match
        const int wi=si>>6; const u64 bi=1ULL<<(si&63); N.n=0; N.reserve(B.n+16); const int p0=M.pptr[i],p1=M.pptr[i+1]; bool pv=anyleak&&p1>p0; int npv=0; if((int)par.size()<B.n+1)par.resize(2*B.n+16);
        auto active=[&](u128 l,int*act){int na=0;for(int p=p0;p<p1&&na<32;p++){int q=M.pq[p],b=M.pr[p]%F;u128 t=l;while(t){int e=(int)(t&0xffff);if((e>>F)==q+1){if(e>>b&1)act[na++]=p;break;}t>>=16;}}return na;};
        if(L)tp.open(CLOSE,i,B.n);
        for(int x=0;x<B.n;x++){ bool uns=((B.A[wi][x]^O[wi])&bi)!=0; u128 l=B.lk[x]; int act[32];
          if(pv&&l&&active(l,act)){ par[npv++]=x; continue; }
          if(uns)continue; int j=N.push(B,x); if(L){tp.e.push_back({x,j,B.w[x]});tp.f.push_back(1.0);tp.aux.push_back(-1);} }
        if(npv){ // merge only among the pivoted states
          int base=N.n; u64 c2=256; while(c2<(u64)npv*8)c2*=2; if(N.idx.size()<c2)N.idx.resize(c2); N.mask=c2-1; std::memset(N.idx.data(),0xff,c2*sizeof(int));
          for(int p=p0;p<p1;p++){int a=M.pq[p]*F+M.pr[p]%F; if(M.pr[p]<=dec[M.pq[p]]&&M.pr[p]>dec[M.pq[p]]-F)QM[a*W+wi]&=~bi;}
          for(int y0=0;y0<npv;y0++){ int x=par[y0]; u128 l=B.lk[x]; int act[32],na=std::min(active(l,act),7); const int nb=1<<(na-1);
            for(int c=0;c<nb;c++){ u64 a[W],hh=B.h[x]; for(int k=0;k<W;k++)a[k]=B.A[k][x]; int cur=(a[wi]&bi)?1:0; double fac=1; int code[8];
              for(int y=1;y<=na;y++){ int p=act[y%na],ap=y<na?(c>>(y-1)&1):(cur!=s[i]); code[y-1]=4*p+2*cur+(cur^ap); fac*=TT[code[y-1]]; if(ap){for(int k=0;k<W;k++)a[k]^=vm[p*W+k];hh^=zv[p];cur^=1;} }
              if(!(fac>0))continue; double wt=B.w[x]*fac; int j=N.find(hh);
              if(j>=0){double lk1=N.s[j]/N.w[j]; N.w[j]+=wt; N.s[j]+=wt*lk1;}
              else { N.reserve(N.n+2); j=N.n++; for(int k=0;k<W;k++){N.A[k][j]=a[k];N.P[k][j]=0;} N.h[j]=hh;N.lk[j]=l;N.w[j]=wt; N.s[j]=wt*look(N,j);
                if((u64)(N.n-base)*2>N.mask){ u64 c3=(N.mask+1)*2; if(N.idx.size()<c3)N.idx.resize(c3); N.mask=c3-1; std::memset(N.idx.data(),0xff,c3*sizeof(int)); for(int y=base;y<N.n;y++)N.put(y);} else N.put(j); }
              if(L){tp.e.push_back({x,j,wt});tp.f.push_back(fac);tp.aux.push_back((int)tp.pl.size());tp.pl.push_back(na);for(int y=0;y<na;y++)tp.pl.push_back(code[y]);} } } }
        if(L)tp.close();
        std::swap(B,N);
        O[wi]&=~bi; fs[si]=fi[si]=1; for(int x=0;x<B.n;x++)B.A[wi][x]&=~bi; if(s[i])for(int x=0;x<B.n;x++)B.h[x]^=zs[si]; // slot i is free again
        // forget old leak flags and merge the states that become equal
        if(anyleak&&M.eptr[i+1]>M.eptr[i]){ bool any=false; for(int x=0;x<B.n&&!any;x++)any=B.lk[x]!=0;
          if(any){ std::fill(kill.begin(),kill.end(),0); for(int k=M.eptr[i];k<M.eptr[i+1];k++)kill[M.eq[k]]|=1<<(M.er[k]%F);
            const int n=B.n; N.n=0; N.reserve(n+16); N.index(n); if(L)tp.open(MAP,0,n);
            for(int x=0;x<n;x++){ u128 l=B.lk[x],o=0; u64 hh=B.h[x]; int sh2=0; while(l){int e=(int)(l&0xffff);l>>=16;int q=(e>>F)-1;int kl=kill[q]&e&((1<<F)-1); if(kl){for(int b=0;b<F;b++)if(kl>>b&1)hh^=zl[q*F+b]; e&=~kl;} if(e&((1<<F)-1)){o|=(u128)e<<sh2;sh2+=16;}}
              int j=N.find(hh); if(j>=0){N.w[j]+=B.w[x];N.s[j]+=B.s[x];} else {j=N.push(B,x); N.h[j]=hh;N.lk[j]=o; N.put(j);} if(L)tp.e.push_back({x,j,1.0}); }
            if(L)tp.close(); std::swap(B,N); } }
        // keep the best K and everything above dcut times the best
        if(B.n>K||C.dcut>0){ double cut=0; if(B.n>K){sc.assign(B.s.begin(),B.s.begin()+B.n); std::nth_element(sc.begin(),sc.begin()+K,sc.end(),std::greater<double>()); cut=sc[K];}
          if(C.dcut>0){double bs=0;for(int x=0;x<B.n;x++)bs=std::max(bs,B.s[x]);cut=std::max(cut,bs*C.dcut);} keep(cut,true); }
        double tot=0; for(int x=0;x<B.n;x++)tot+=B.w[x]; if(!(tot>0)){dead=true;break;} if(O2.pre)O2.pre[(size_t)sh*nd+i]=(float)(lev+std::log(tot)+cn[i]);
        if(tot<1e-60){ double t=1/tot; for(int x=0;x<B.n;x++){B.w[x]*=t;B.s[x]*=t;} lev+=std::log(tot); if(L){tp.open(SCALE,0,B.n,t);tp.close();} }
        B.index(B.n); nwork+=B.n;
      }
      double q[2]={0,0}; if(!dead)for(int x=0;x<B.n;x++)q[B.A[W-1][x]>>63]+=B.w[x];
      llr[sh]=dead?0:std::log(std::max(q[1],1e-300))-std::log(std::max(q[0],1e-300)); logev[sh]=dead?-1e300:lev+std::log(q[0]+q[1])+lz; if(work)work[sh]=nwork;
      if(L&&!dead&&O2.ns>0){ // draw error histories from the posterior: replay the weights forward, then walk backwards
        static thread_local std::vector<double> w,w2,sv; static thread_local std::vector<size_t> so,ao,fo2; static thread_local std::vector<int> mark; w.assign(1,1.0); sv.clear(); so.resize(tp.op.size()); ao.resize(tp.op.size()); fo2.resize(tp.op.size()); size_t ax=0,fx=0,mx=1;
        for(size_t t=0;t<tp.op.size();t++){ const Op&op=tp.op[t]; const Ent*e=tp.e.data()+op.a; const size_t n=op.b-op.a; so[t]=sv.size(); ao[t]=ax; fo2[t]=fx;
          if(op.type==MECH){ size_t top=w.size(); for(size_t k=0;k<n;k++){ sv.push_back((size_t)e[k].j<w.size()?w[e[k].j]:0.0); top=std::max(top,(size_t)e[k].j+1);} w.resize(top,0.0); for(size_t k=0;k<n;k++)w[e[k].j]+=e[k].v; }
          else if(op.type==BIRTH){ for(size_t k=0;k<n;k++){ const double fa=tp.f[fx+2*k],fc=tp.f[fx+2*k+1]; w[e[k].x]=e[k].v*fa; if(e[k].j>=0){ if(w.size()<(size_t)e[k].j+1)w.resize(e[k].j+1,0.0); w[e[k].j]=e[k].v*fc; } } ax+=n; fx+=2*n; }
          else if(op.type==SCALE){ for(auto&x:w)x*=op.c; }
          else { size_t top=0; for(size_t k=0;k<n;k++)top=std::max(top,(size_t)e[k].j+1); w2.assign(top,0.0); if(op.type==MAP){for(size_t k=0;k<n;k++){sv.push_back(w[e[k].x]);w2[e[k].j]+=w[e[k].x];}} else {for(size_t k=0;k<n;k++){double v=e[k].v*tp.f[fx+k];sv.push_back(v);w2[e[k].j]+=v;} ax+=n;fx+=n;} w.swap(w2); }
          mx=std::max(mx,w.size()); }
        if(mark.size()<mx+1)mark.assign(mx+1,0); u64 rs=0x1234567ULL+(u64)sh*7919; auto U=[&](){return (double)(sm(rs)>>11)*(1.0/9007199254740992.0);};
        const int ns=O2.ns; std::vector<int> cur(ns),cnt(ns,0); std::vector<double> acc(ns),pick(ns); const int lb=O2.lab?O2.lab[sh]:0;
        for(int a=0;a<ns;a++){ int want=O2.mode==0?-1:(O2.mode==1?lb:(O2.mode==2?1-lb:a%2)); double tot=0; for(int x=0;x<B.n;x++)if(want<0||(int)(B.A[W-1][x]>>63)==want)tot+=w[x]; if(!(tot>0)){cur[a]=-1;continue;} double u=U()*tot; int c=-1; for(int x=0;x<B.n;x++)if(want<0||(int)(B.A[W-1][x]>>63)==want){c=x;u-=w[x];if(u<=0)break;} cur[a]=c; }
        int*ids=O2.ids+(size_t)sh*ns*O2.mf; auto rec=[&](int a,int v){if(cnt[a]<O2.mf)ids[a*O2.mf+cnt[a]]=v;cnt[a]++;};
        for(size_t t=tp.op.size();t-->0;){ const Op&op=tp.op[t]; const Ent*e=tp.e.data()+op.a; const size_t n=op.b-op.a; if(op.type==SCALE)continue;
          for(int a=0;a<ns;a++)if(cur[a]>=0)mark[cur[a]]=1;
          if(op.type==MECH){ for(size_t k=0;k<n;k++)if(mark[e[k].j]){ double p=e[k].v/(e[k].v+sv[so[t]+k]); for(int a=0;a<ns;a++)if(cur[a]==e[k].j&&acc[a]!=-7){ if(U()<p){pick[a]=e[k].x;acc[a]=-7;rec(a,op.id);} else {pick[a]=cur[a];acc[a]=-7;} } }
            for(int a=0;a<ns;a++)if(cur[a]>=0){ mark[cur[a]]=0; if(acc[a]==-7){} } for(int a=0;a<ns;a++){ if(acc[a]==-7)cur[a]=(int)pick[a]; acc[a]=0; } }
          else if(op.type==BIRTH){ for(size_t k=0;k<n;k++)if(e[k].j>=0&&mark[e[k].j]){ int ty=tp.aux[ao[t]+k]; for(int a=0;a<ns;a++)if(cur[a]==e[k].j&&acc[a]!=-7){pick[a]=e[k].x;acc[a]=-7; if(ty!=1)rec(a,M.nm+op.id);} } for(int a=0;a<ns;a++)if(cur[a]>=0)mark[cur[a]]=0; for(int a=0;a<ns;a++){ if(acc[a]==-7)cur[a]=(int)pick[a]; acc[a]=0; } }
          else { for(int a=0;a<ns;a++)acc[a]=0; for(size_t k=0;k<n;k++)if(mark[e[k].j])for(int a=0;a<ns;a++)if(cur[a]==e[k].j)acc[a]+=sv[so[t]+k]; for(int a=0;a<ns;a++)if(cur[a]>=0){pick[a]=U()*acc[a];acc[a]=-1;}
            for(size_t k=0;k<n;k++)if(mark[e[k].j])for(int a=0;a<ns;a++)if(cur[a]==e[k].j&&pick[a]>-1e300){acc[a]=e[k].x;pick[a]-=sv[so[t]+k];if(pick[a]<=0)pick[a]=-1e301;} for(int a=0;a<ns;a++)if(cur[a]>=0)mark[cur[a]]=0; for(int a=0;a<ns;a++){if(cur[a]>=0)cur[a]=(int)acc[a];acc[a]=0;} } }
      }
      if(L&&!dead&&O2.ns<=0){ // backward pass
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
    if(L){
      #pragma omp critical
      { for(int m=0;m<2*nm;m++)O2.pm[m]+=pm[m]; for(int k=0;k<nq*R;k++){O2.cb[k]+=cb[k];O2.cs[k]+=cs[k];O2.cd[k]+=cd[k];} for(int k=0;k<8*np;k++)O2.ct[k]+=ct[k]; for(int k=0;k<2*nq*nq;k++)O2.ch[k]+=ch[k]; } }
  }
}
extern "C" void lt5s(const int*dim,const int*const*ip,const double*const*dp,const int*ci,const double*cd,int nshots,const uint8_t*syn,double*llr,double*logev,double*work,
                    int learn,double evw,double labw,const uint8_t*lab,double*const*op,float*occ,float*pre,int threads,const uint8_t*raw,int nk,int ns,int mf,int mode,int*ids){
  Model M; M.raw=raw;M.nk=nk; M.nd=dim[0];M.nm=dim[1];M.nq=dim[2];M.R=dim[3];M.F=dim[4]; int W=dim[5],k=0;
  M.slot=ip[k++];M.mptr=ip[k++];M.dptr=ip[k++];M.dlist=ip[k++];M.mobs=ip[k++];M.bptr=ip[k++];M.bq=ip[k++];M.br=ip[k++];M.pptr=ip[k++];M.pq=ip[k++];M.pr=ip[k++];M.vptr=ip[k++];M.vlist=ip[k++];M.vobs=ip[k++];
  M.eptr=ip[k++];M.eq=ip[k++];M.er=ip[k++];M.optr=ip[k++];M.olist=ip[k++];M.tptr=ip[k++];M.tlist=ip[k++];M.lay=ip[k++];M.gptr=ip[k++];M.glist=ip[k++];M.gnew=ip[k++];M.gpiv=ip[k++];M.dpos=ip[k++];M.ms=ip[k++];M.ps=ip[k++];
  M.mp=dp[0];M.pB=dp[1];M.pD=dp[2];M.T=dp[3];M.H=dp[4];M.mp1=dp[5]; Cfg C; C.K=ci[0];C.la=ci[1];C.maxleak=std::min(ci[2],8);C.lag=ci[3];C.delta=cd[0];C.alpha=cd[1];C.alpha2=cd[2];C.dcut=cd[3];
  Out O; std::memset(&O,0,sizeof(O)); O.pre=pre; if(learn){O.pm=op[0];O.cb=op[1];O.cs=op[2];O.cd=op[3];O.ct=op[4];O.ch=op[5];O.occ=occ;O.evw=evw;O.labw=labw;O.lab=lab;} O.ns=ns;O.mf=mf;O.mode=mode;O.ids=ids; if(ns>0)O.lab=lab;
  #define GO(w) if(W==w){ if(learn)run<w,true>(M,C,nshots,syn,llr,logev,work,O,threads); else run<w,false>(M,C,nshots,syn,llr,logev,work,O,threads); }
  GO(1) GO(2) GO(3) GO(4)
}
