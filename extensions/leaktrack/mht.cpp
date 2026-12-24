// Pruned forward recursion over (open syndrome residual, logical bit, set of leaked qubits).
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <omp.h>
typedef unsigned __int128 u128; typedef uint64_t u64;
struct State{ u64 a,b; u128 lk; double w; double s; }; // a,b = 128 bit residual (bit127 = logical)
// lk: up to 12 entries of 10 bits: (q+1)<<2 | prev<<1 | cur ; sorted ascending, 0 = empty
static inline u64 mix(u64 x){x^=x>>32;x*=0xd6e8feb86659fd93ULL;x^=x>>32;x*=0xd6e8feb86659fd93ULL;x^=x>>32;return x;}
struct Table{ std::vector<int> idx; std::vector<State> st; u64 mask; 
  Table(){idx.assign(1<<12,-1);mask=(1<<12)-1;}
  static u64 h(const State&s){return mix(s.a*0x9E3779B97F4A7C15ULL ^ mix(s.b+0x1234567ULL) ^ mix((u64)s.lk*31+(u64)(s.lk>>64)*0xC2B2AE3D27D4EB4FULL+77));}
  void clear(){ if(st.size()*8<idx.size()){ for(auto&s:st){u64 p=h(s)&mask; while(idx[p]!=-1){idx[p]=-1;p=(p+1)&mask;} } std::fill(idx.begin(),idx.end(),-1);} else std::fill(idx.begin(),idx.end(),-1); st.clear(); }
  void add(const State&s){ if(st.size()*2>=idx.size()){ mask=mask*2+1; idx.assign(mask+1,-1); for(size_t i=0;i<st.size();i++){u64 p=h(st[i])&mask; while(idx[p]!=-1)p=(p+1)&mask; idx[p]=i;} }
    u64 p=h(s)&mask; while(idx[p]!=-1){State&t=st[idx[p]]; if(t.a==s.a&&t.b==s.b&&t.lk==s.lk){t.w+=s.w;t.s+=s.s;return;} p=(p+1)&mask;}
    idx[p]=st.size(); st.push_back(s);} };
static inline int nl(u128 l){int n=0;while(l){n++;l>>=10;}return n;}
static inline u128 lput(u128 l,int e){ // insert entry sorted by q
  u128 out=0;int sh=0;bool done=false; while(l){int x=(int)(l&1023);l>>=10; if(!done&&(e>>2)<(x>>2)){out|=(u128)e<<sh;sh+=10;done=true;} out|=(u128)x<<sh;sh+=10;} if(!done)out|=(u128)e<<sh; return out;}
struct Model{ int nd,nm,nq,R; // steps = detectors in elimination order
  const int *slot;           // slot of each step detector [nd]
  const int *mptr;           // [nd+1] mechanisms whose first step is i
  const int *dptr,*dlist;    // detectors (steps) of each mechanism (ascending)
  const int *mobs; const double *mp;
  const int *bptr,*blist;    // per step: births (q*R + r) resolved at this step
  const int *pptr,*pq;       // per step: pivots (q*R+r)
  const int *vptr,*vlist,*vobs; // per pivot: detector steps, obs
  const int *layer_end;      // [nd] = r if after this step round r-1 leak flags can be dropped, else -1 (round index r)
  const int *tptr,*tlist;    // per detector: mechanisms touching it
  const int *lastm;          // unused
};
static void bits(const Model&M,const int*l,int n,int obs,u64&a,u64&b){a=b=0;for(int k=0;k<n;k++){int s=M.slot[l[k]]; if(s<64)a^=1ULL<<s; else b^=1ULL<<(s-64);} if(obs)b^=1ULL<<63;}
extern "C" void decode(int nd,int nm,int nq,int R,const int*slot,const int*mptr,const int*dptr,const int*dlist,const int*mobs,const double*mp,
  const int*bptr,const int*blist,const int*pptr,const int*pq,const int*vptr,const int*vlist,const int*vobs,const int*layer_end,const int*tptr,const int*tlist,
  const double*pL /*[nq]*/,double tau,int maxleak,int K,double delta,int la_iter,int nshots,const uint8_t*syn,const float*gl,double*llr,double*logev,int threads){
  Model M{nd,nm,nq,R,slot,mptr,dptr,dlist,mobs,mp,bptr,blist,pptr,pq,vptr,vlist,vobs,layer_end,tptr,tlist,nullptr};
  std::vector<u64> ma(nm),mb(nm); std::vector<double> odds(nm); std::vector<int> mfirst(nm);
  for(int i=0;i<nd;i++)for(int m=mptr[i];m<mptr[i+1];m++)mfirst[m]=i;
  for(int m=0;m<nm;m++){bits(M,dlist+dptr[m],dptr[m+1]-dptr[m],mobs[m],ma[m],mb[m]);odds[m]=mp[m]/(1-mp[m]);}
  int np=pptr[nd]; std::vector<u64> va(np),vb(np); for(int p=0;p<np;p++)bits(M,vlist+vptr[p],vptr[p+1]-vptr[p],vobs[p],va[p],vb[p]);
  #pragma omp parallel num_threads(threads)
  { Table T,U; std::vector<double> f(nd),g(nd); std::vector<State> tmp; std::vector<double> sc;
  #pragma omp for schedule(dynamic,4)
  for(int sh=0;sh<nshots;sh++){ const uint8_t*s=syn+(size_t)sh*nd; const float*G=gl?gl+(size_t)sh*nq*R:nullptr; int curr=0;
    // static look-ahead odds: f[i] = odds that some mechanism flips i given the observed neighbours (damped fixed point)
    for(int i=0;i<nd;i++){double q=0;for(int t=tptr[i];t<tptr[i+1];t++)q+=odds[tlist[t]];f[i]=std::min(q,0.5);}
    for(int it=0;it<la_iter;it++){ for(int i=0;i<nd;i++){double q=0;for(int t=tptr[i];t<tptr[i+1];t++){int m=tlist[t];double w=odds[m];for(int k=dptr[m];k<dptr[m+1];k++){int j=dlist[k];if(j!=i)w*= s[j]?1.0/std::max(f[j],1e-4):f[j];}q+=w;}g[i]=std::min(std::max(q,1e-5),0.9);} for(int i=0;i<nd;i++)f[i]=std::sqrt(f[i]*g[i]);}
    double lev=0; T.clear(); State z; z.a=z.b=0;z.lk=0;z.w=1;z.s=1;T.st.push_back(z);
    u64 oa=0,ob=0; // observed bits of all open slots
    std::vector<int> openv; std::vector<char> isopen(nd,0); double fs[128]; for(int k=0;k<128;k++)fs[k]=0.5;
    for(int i=0;i<nd;i++){
      // open detectors reached by anything at this step
      auto op=[&](int j){ if(!isopen[j]){isopen[j]=1;openv.push_back(j);} };
      op(i); for(int m=mptr[i];m<mptr[i+1];m++)for(int k=dptr[m];k<dptr[m+1];k++)op(dlist[k]);
      for(int p=pptr[i];p<pptr[i+1];p++)for(int k=vptr[p];k<vptr[p+1];k++)op(vlist[k]);
      oa=ob=0; // look-ahead at this cut: only mechanisms starting after step i remain
      for(int j:openv){int sl=slot[j]; if(s[j]){if(sl<64)oa|=1ULL<<sl;else ob|=1ULL<<(sl-64);} 
        double q=0;for(int t=tptr[j];t<tptr[j+1];t++){int m=tlist[t];if(mfirst[m]<=i)continue;double w=odds[m];if(la_iter)for(int k=dptr[m];k<dptr[m+1];k++){int jj=dlist[k];if(jj!=j)w*=s[jj]?1.0/std::max(f[jj],1e-4):f[jj]; else continue;} q+=w;}
        fs[sl]=std::min(std::max(q,1e-6),0.9);}
      fs[slot[i]]=1.0; // decided at this step
      auto look=[&](u64 a,u64 b,u128 lk=0){ double r=1; if(G)while(lk){int e=(int)(lk&1023);lk>>=10; if(e&1)r*=G[((e>>2)-1)*R+std::min(curr,R-1)]; else r*=G[((e>>2)-1)*R+std::min(curr,R-1)]*0+1;} u64 x=a^oa; while(x){int k=__builtin_ctzll(x);x&=x-1;r*=fs[k];} x=(b^ob)&~(1ULL<<63); while(x){int k=__builtin_ctzll(x);x&=x-1;r*=fs[64+k];} return r;};
      double best=0; for(auto&t:T.st){t.s=t.w*look(t.a,t.b,t.lk);best=std::max(best,t.s);} double thr=best*delta;
      auto push=[&](Table&W,State&t){t.s=t.w*look(t.a,t.b,t.lk); if(t.s>=thr)W.add(t);};
      auto shrink=[&](){ if((int)T.st.size()<=4*K)return; sc.clear(); for(auto&t:T.st)sc.push_back(t.s); std::nth_element(sc.begin(),sc.begin()+2*K,sc.end(),std::greater<double>()); double c=sc[2*K]; U.clear(); for(auto&t:T.st)if(t.s>c)U.add(t); std::swap(T,U); };
      // leak births and survivals whose first detector is i
      for(int k=bptr[i];k<bptr[i+1];k++){int q=blist[k]/R,r=blist[k]%R; if(pL[q]<=0)continue; U.clear();
        for(auto&t:T.st){ // find q
          u128 l=t.lk; int sh2=0,found=-1; while(l){if((int)((l&1023)>>2)==q+1){found=sh2;break;}l>>=10;sh2+=10;}
          State n=t; if(found<0){ n.w=t.w*(1-pL[q]);n.s=t.s*(1-pL[q]);U.add(n); if(nl(t.lk)<maxleak){n=t;n.w=t.w*pL[q];n.lk=lput(t.lk,((q+1)<<2)|1); push(U,n);} }
          else { n.w=t.w*(1-1/tau);n.lk=t.lk|((u128)1<<found);push(U,n); n=t;n.w=t.w/tau;n.s=t.s/tau;if(n.s>=thr)U.add(n);} }
        std::swap(T,U); (void)r; shrink(); }
      for(int m=mptr[i];m<mptr[i+1];m++){ U.clear(); double p1=mp[m],p0=1-p1;
        // note: look-ahead already excludes mechanism m
        for(auto&t:T.st){State n=t;n.w*=p0;n.s*=p0;U.add(n); n=t;n.w*=p1;n.a^=ma[m];n.b^=mb[m]; push(U,n);} std::swap(T,U); shrink();}
      // leaked qubits: uniform kicks, one pivot vector per step
      u64 sbA=slot[i]<64?1ULL<<slot[i]:0, sbB=slot[i]>=64?1ULL<<(slot[i]-64):0;
      if(pptr[i+1]>pptr[i]){ U.clear(); 
        for(auto&t0:T.st){ if(!t0.lk){U.add(t0);continue;}
          tmp.clear();tmp.push_back(t0);int piv=-1;
          for(int p=pptr[i];p<pptr[i+1];p++){int q=pq[p]/R,r=pq[p]%R; // flag: cur if r is the newest round decided, else prev
            u128 l=t0.lk;int e=0;while(l){if((int)((l&1023)>>2)==q+1){e=(int)(l&3);break;}l>>=10;}
            if(!e)continue; int rn=vobs[np+p]; // 1 = use cur flag, 0 = use prev flag
            (void)r; if(!(rn?(e&1):(e&2)))continue;
            if(piv<0){piv=p;continue;}
            size_t n0=tmp.size();for(size_t x=0;x<n0;x++){State n=tmp[x];n.w*=.5;tmp[x].w*=.5;n.a^=va[p];n.b^=vb[p];tmp.push_back(n);} }
          for(auto&n:tmp){ if(piv>=0){ bool need=((n.a^oa)&sbA)||((n.b^ob)&sbB); n.w*=.5; if(need){n.a^=va[piv];n.b^=vb[piv];} } push(U,n);} }
        std::swap(T,U);}
      // close detector i
      U.clear(); double tot=0;
      sc.clear(); for(auto&t:T.st){ if(((t.a^oa)&sbA)||((t.b^ob)&sbB))continue; sc.push_back(t.w*look(t.a,t.b,t.lk)); }
      double cut=0; if((int)sc.size()>K){std::nth_element(sc.begin(),sc.begin()+K,sc.end(),std::greater<double>());cut=sc[K];}
      int le=layer_end[i];
      for(auto&t:T.st){ if(((t.a^oa)&sbA)||((t.b^ob)&sbB))continue; State n=t; n.s=t.w*look(t.a,t.b,t.lk); if(n.s<cut)continue; n.a&=~sbA;n.b&=~sbB;
        if(le>=0){u128 l=n.lk,o=0;int k2=0;while(l){int e=(int)(l&1023);l>>=10;int c=e&1;if(c){o|=(u128)((e&~3)|2)<<k2;k2+=10;}}n.lk=o;}
        tot+=n.w;U.add(n);}
      std::swap(T,U); isopen[i]=0; if(le>=0)curr=le+1; openv.erase(std::find(openv.begin(),openv.end(),i));
      if(T.st.empty()){lev=-1e300;break;} for(auto&t:T.st)t.w/=tot; lev+=std::log(tot);
    }
    double p0=0,p1=0;for(auto&t:T.st)((t.b>>63)?p1:p0)+=t.w; llr[sh]=T.st.empty()?0:std::log(std::max(p1,1e-300))-std::log(std::max(p0,1e-300)); logev[sh]=lev;
  } }
}
