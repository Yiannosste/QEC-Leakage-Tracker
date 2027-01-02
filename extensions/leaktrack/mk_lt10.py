"""builds lt10.cpp from lt9.cpp: same sums, faster when the model holds many weak error classes (the pairs the decoder found itself).
1) inside a step the weak classes go first, while the beam is still small  2) the parities of a step are packed in windows of at most 31 detectors, so wide steps keep the fast path
3) for every open detector I keep the best score among the states that leave it unexplained. It bounds what a class can reach, so most weak classes are skipped without looking at the states"""
s=open('lt9.cpp').read()
def rep(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a[:80]); s=s.replace(a,b)
rep('// Same sums as lt6.cpp, about twice as fast.','// lt10: same sums as lt9.cpp, faster with many weak error classes (made by mk_lt10.py). Weak classes first, parities packed in windows, and a bound that skips most weak classes.\n// Same sums as lt6.cpp, about twice as fast.')
# windows instead of one packing per step
a=s.index("  std::vector<u64> ext(nd*W,0);"); b=s.index("  #pragma omp parallel num_threads(threads)\n  { Beam<W> B,N;")
s=s[:a]+"""  struct Win{ int a,b; u64 em[W]; int eo[W]; }; std::vector<Win> win; std::vector<int> wptr(nd+1,0); std::vector<uint32_t> cm(nm,0); std::vector<uint8_t> ci(M.dptr[nm]+1,0);
  for(int i=0;i<nd;i++){ int m=M.mptr[i]; while(m<M.mptr[i+1]){ Win w; w.a=m; for(int k=0;k<W;k++)w.em[k]=0;
      while(m<M.mptr[i+1]){ u64 t[W]; int c=0; for(int k=0;k<W;k++){t[k]=w.em[k];} for(int x=M.dptr[m];x<M.dptr[m+1];x++){int sl=M.slot[M.dlist[x]];t[sl>>6]|=1ULL<<(sl&63);} for(int k=0;k<W;k++)c+=__builtin_popcountll(t[k]); if(c>31)break; for(int k=0;k<W;k++)w.em[k]=t[k]; m++; }
      w.b=m; int o=0; for(int k=0;k<W;k++){w.eo[k]=o;o+=__builtin_popcountll(w.em[k]);}
      for(int y=w.a;y<w.b;y++)for(int x=M.dptr[y];x<M.dptr[y+1];x++){int sl=M.slot[M.dlist[x]],c=w.eo[sl>>6]+__builtin_popcountll(w.em[sl>>6]&((1ULL<<(sl&63))-1));ci[x]=c;cm[y]|=1u<<c;}
      win.push_back(w); } wptr[i+1]=(int)win.size(); }
"""+s[b:]
rep("        if(compact){ //","        { //")
rep("const u64*em=&ext[i*W]; const int*eo=&exo[i*W]; uint32_t AU=0,AP=0; double smx=0,down=1,up=1;","for(int wn=wptr[i];wn<wptr[i+1];wn++){ const Win&Wn=win[wn]; const u64*em=Wn.em; const int*eo=Wn.eo; uint32_t AU=0,AP=0; double sm2[2]={0,0},mxU[2][32],down=1,up=1;")
rep("const double*S=B.s.data(); for(int x=0;x<n;x++)top=S[x]>top?S[x]:top; int e=0; if(top>0)std::frexp(top,&e); down=std::ldexp(1.0,-e); up=std::ldexp(1.0,e); smx=top*down; for(int x=0;x<n;x++)Sf[x]=(float)(S[x]*down);",
    "const double*S=B.s.data(); for(int x=0;x<n;x++)top=S[x]>top?S[x]:top; int e=0; if(top>0)std::frexp(top,&e); down=std::ldexp(1.0,-e); up=std::ldexp(1.0,e); for(int x=0;x<n;x++)Sf[x]=(float)(S[x]*down); sm2[0]=sm2[1]=0; for(int a=0;a<2;a++)for(int c=0;c<32;c++)mxU[a][c]=0;")
rep("AU|=u; AP|=v; Uc[x]=u|((uint32_t)(B.A[W-1][x]>>63)<<31); Vc[x]=v; } };","AU|=u; AP|=v; const uint32_t sec=(uint32_t)(B.A[W-1][x]>>63); Uc[x]=u|(sec<<31); Vc[x]=v; const double sv=Sf[x]; if(sv>sm2[sec])sm2[sec]=sv; double*mx=mxU[sec]; while(u){const int c=__builtin_ctz(u);u&=u-1;if(sv>mx[c])mx[c]=sv;} } };")
rep("          if(M.mptr[i+1]>M.mptr[i])load();\n          for(int m=M.mptr[i];m<M.mptr[i+1];m++){ const int n=B.n,k=M.dptr[m+1]-M.dptr[m],x0=M.dptr[m];","          load(); double vl[32]; uint32_t late=0; // late: detectors whose look-ahead moved while classes were skipped\n          for(int m=Wn.a;m<Wn.b;m++){ const int n=B.n,k=M.dptr[m+1]-M.dptr[m],x0=M.dptr[m];")
rep("double fo[16],fn[16],rt2[16]; for(int a=0;a<k;a++){ const int sl=M.slot[dl[a]]; const double v=vv[x0+a]; fo[a]=fi[sl]; rt2[a]=v*fi[sl]; fn[a]=v; fs[sl]=v; fi[sl]=vi[x0+a]; }\n",
"""double fo[16],fn[16],rt2[16]; for(int a=0;a<k;a++){ const int sl=M.slot[dl[a]]; const double v=vv[x0+a]; fo[a]=fi[sl]; rt2[a]=v*fi[sl]; fn[a]=v; }
""")
rep("const bool hit=cmk&AU,cov=cmk&AP; int c=0; if(!hit){ double bd=smx*o; for(int a=0;a<k;a++)if(!(AP>>ci[x0+a]&1))bd*=fn[a]; if(bd*(1+1e-5)<std::min(tn[0],tn[1]))continue; } // every state satisfies all its detectors, and flipping them is too unlikely\n",
"""const bool hit=cmk&AU,cov=cmk&AP; int c=0;
            { double bs=o*(1+1e-4),ra[16]; int ia[16],na=0; for(int a=0;a<k;a++){ const int b=ci[x0+a]; const double g=(AP>>b&1)?1.0:fn[a]; bs*=g; if(AU>>b&1){ia[na]=b;ra[na++]=fo[a]/g;} }
              bool go=false; for(int p=0;p<2&&!go;p++){ const double t=tn[p]; if(sm2[p]*bs>=t){go=true;break;} if(!na)continue; double all=bs*sm2[p]; for(int a=0;a<na;a++)all*=ra[a]; if(all<t)continue; // even with every open detector explained at once
                  int od[16]; for(int a=0;a<na;a++){int y=a; const double v=mxU[p][ia[a]]; while(y>0&&mxU[p][ia[od[y-1]]]<v){od[y]=od[y-1];y--;} od[y]=a;}
                  double q=bs; for(int a=0;a<na;a++){ q*=ra[od[a]]; if(mxU[p][ia[od[a]]]*q>=t){go=true;break;} } }
              if(!go){ for(int a=0;a<k;a++){vl[ci[x0+a]]=vv[x0+a];late|=1u<<ci[x0+a];} continue; } } // no state can reach the cut with this class
            for(int a=0;a<k;a++){ const int sl=M.slot[dl[a]],b=ci[x0+a]; fs[sl]=fn[a]; fi[sl]=vi[x0+a]; const double z=std::min(1.0,rt2[a]*(1+1e-6)); mxU[0][b]*=z; mxU[1][b]*=z; late&=~(1u<<b); }
""")
rep("for(int e=0;e<c;e++){const int j=par[e];B.w[j]+=dw[e];const float v=Sf[j]+=vf[e];if(v>smx)smx=v;}\n            nwork+=c;","for(int e=0;e<c;e++){const int j=par[e];B.w[j]+=dw[e];const double v=Sf[j]+=vf[e]; uint32_t u=Uc[j]; const int sec=u>>31; if(v>sm2[sec])sm2[sec]=v; u&=~log31; double*mx=mxU[sec]; while(u){const int b=__builtin_ctz(u);u&=u-1;if(v>mx[b])mx[b]=v;} }\n            nwork+=c;")
rep("          if(M.mptr[i+1]>M.mptr[i])store(); }\n        else\n#endif\n        {","""          { uint32_t y=late&AU; while(y){ const int b=__builtin_ctz(y); y&=y-1; int k=W-1; while(eo[k]>b)k--; const int sl=64*k+__builtin_ctzll(_pdep_u64(1ULL<<(b-eo[k]),em[k])); const double z=vl[b]*fi[sl]; if(z>=0.97)continue; // the skipped classes together took away part of what could explain this detector
              const __m512i bb=_mm512_set1_epi32(1u<<b); const __m512 zz=_mm512_set1_ps((float)z); const int n=B.n; for(int x=0;x<n;x+=16){ const __m512 S=_mm512_loadu_ps(&Sf[x]); _mm512_storeu_ps(&Sf[x],_mm512_mask_mul_ps(S,_mm512_test_epi32_mask(_mm512_loadu_si512(&Uc[x]),bb),S,zz)); } fs[sl]=vl[b]; fi[sl]=1/vl[b]; } }
          store(); } }
#else
        {""")
rep('          nwork+=c; shrink(); } }\n        // close detector i','          nwork+=c; shrink(); } }\n#endif\n        // close detector i')
# the order of the classes inside a step
rep('extern "C" void lt9(','''// weak classes first, strong ones last, grouped so that every window touches at most 31 detectors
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
extern "C" void lt9(''')
rep("if(learn)run<w,true>(M,C,nshots,syn,llr,logev,work,O,threads); else run<w,false>(M,C,nshots,syn,llr,logev,work,O,threads);","if(learn)run<w,true>(Q,C,nshots,syn,llr,logev,work,O,threads); else run<w,false>(Q,C,nshots,syn,llr,logev,work,O,threads);")
rep("  #define GO(w)","  Model Q; Perm P; reorder(M,Q,P,W); std::vector<double> pmt; double*pmo=O.pm; if(learn){pmt.assign(2*M.nm,0);O.pm=pmt.data();}\n  #define GO(w)")
rep("  GO(1) GO(2) GO(3) GO(4)\n","  GO(1) GO(2) GO(3) GO(4)\n  if(learn)for(int m=0;m<M.nm;m++){pmo[2*P.old[m]]+=pmt[2*m];pmo[2*P.old[m]+1]+=pmt[2*m+1];}\n")
rep('extern "C" void lt9(','extern "C" void lt10(')

# look-ahead: the fixed point uses only the strong classes, the last pass uses all of them, in single precision, and nothing is stored per class
rep("std::vector<double> f(nd),g(nd),gg(nd),gi(nd),sfx(M.tptr[nd]+1),tot0(nd),term(M.dptr[nm]),sc,cov(nd);","std::vector<double> f(nd),g(nd),gg(nd),gi(nd),tot0(nd),sc,cov(nd); std::vector<float> sfx(M.tptr[nd]+1),term(nm+16),tS(sl0.size()+16),gf(nd+16);")
rep(",vv(M.dptr[nm]),vi(M.dptr[nm]),rt(",",rt(")
rep("  #pragma omp parallel num_threads(threads)\n  { Beam<W> B,N;","""  std::vector<int> sl0,sp0(1,0),sd0,st0(nd+1,0),sx0; for(int m=0;m<nm;m++)if(M.mp[m]>=3e-4){sl0.push_back(m);for(int x=M.dptr[m];x<M.dptr[m+1];x++){sd0.push_back(M.dlist[x]);st0[M.dlist[x]+1]++;}sp0.push_back((int)sd0.size());}
  for(int i=0;i<nd;i++)st0[i+1]+=st0[i]; { sx0.resize(sd0.size()+1); std::vector<int> c(st0.begin(),st0.end()-1); for(int y=0;y<(int)sl0.size();y++)for(int x=sp0[y];x<sp0[y+1];x++)sx0[c[sd0[x]]++]=y; } const int ns0=(int)sl0.size();
  std::vector<double> fst(nd); for(int i=0;i<nd;i++){double q=0;for(int t=M.tptr[i];t<M.tptr[i+1];t++)q+=odds0[M.tlist[t]];fst[i]=std::min(q,0.5);}
  #pragma omp parallel num_threads(threads)
  { Beam<W> B,N;""")
a=s.index("      for(int i=0;i<nd;i++){double q=0;for(int t=M.tptr[i];t<M.tptr[i+1];t++)q+=odds[M.tlist[t]];f[i]=std::min(q,0.5);}"); b=s.index("      // leak guide: odds of the next rounds")
s=s[:a]+"""      for(int i=0;i<nd;i++)f[i]=fst[i];
      auto gset=[&](){ for(int i=0;i<nd;i++){gg[i]=s[i]?1.0/std::max(f[i],1e-4):f[i];gi[i]=1.0/gg[i];gf[i]=(float)gg[i];} };
      for(int it=0;it<C.la;it++){ gset(); for(int y=0;y<ns0;y++){float w=(float)odds[sl0[y]];for(int x=sp0[y];x<sp0[y+1];x++)w*=gf[sd0[x]];tS[y]=w;} for(int i=0;i<nd;i++){float q=0;for(int t=st0[i];t<st0[i+1];t++)q+=tS[sx0[t]];g[i]=clampd(q*gi[i],1e-5,0.9);} for(int i=0;i<nd;i++)f[i]=std::sqrt(f[i]*g[i]); }
      gset(); for(int m=0;m<nm;m++){float w=(float)odds[m];for(int x=M.dptr[m];x<M.dptr[m+1];x++)w*=gf[M.dlist[x]];term[m]=w;}
      for(int i=0;i<nd;i++){float q=0;const float h=(float)gi[i];for(int t=M.tptr[i+1]-1;t>=M.tptr[i];t--){sfx[t]=q*h;q+=term[M.tlist[t]];}tot0[i]=q*gi[i];}
      auto vat=[&](int x)->double{ return clampd(sfx[M.dpos[x]],1e-6,0.9); }; // what later classes can still explain, after class number m, for its detector x
"""+s[b:]
s=s.replace("const double v=vv[x0+a];","const double v=vat(x0+a);").replace("fi[sl]=vi[x0+a];","fi[sl]=1/fn[a];").replace("vl[ci[x0+a]]=vv[x0+a];","vl[ci[x0+a]]=fn[a];").replace("const double v=vv[M.dptr[m]+a];","const double v=vat(M.dptr[m]+a);").replace("fi[sl]=vi[M.dptr[m]+a];","fi[sl]=1/v;")
assert 'vv[' not in s and 'vi[' not in s,[s[i-60:i+40] for i in range(len(s)) if s.startswith('vv[',i) or s.startswith('vi[',i)][:3]
open('lt10.cpp','w').write(s); print('written',len(s))
