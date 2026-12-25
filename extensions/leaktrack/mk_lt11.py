"""builds lt11.cpp from lt10.cpp: exactly the same sums, faster. Most error classes are weak and can never matter for a given shot. lt10 looks at them one by one, lt11 at 16 at a time.
1) the classes of a window are packed in blocks of 16. One vector test per block gives the classes that some state could still bring above the cut (a looser bound than the scalar one, so nothing is lost)
2) the look-ahead products of all classes are computed 16 at a time too, and the running sums of four detectors go side by side"""
s=open('lt10.cpp').read()
def rep(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a[:100]); s=s.replace(a,b)
rep("// lt10: same sums as lt9.cpp,","// lt11: same sums as lt10.cpp, weak classes are tested 16 at a time (made by mk_lt11.py).\n// lt10: same sums as lt9.cpp,")
# --- tables of the model: blocks of 16 classes inside every window
rep("  struct Win{ int a,b; u64 em[W]; int eo[W]; };","  struct Win{ int a,b; u64 em[W]; int eo[W]; int blk,sl[32],det[32]; size_t last[32]; uint32_t all; };")
rep("      win.push_back(w); } wptr[i+1]=(int)win.size(); }\n","""      win.push_back(w); } wptr[i+1]=(int)win.size(); }
  // rows of 16 entries: row a of a block holds detector a of its 16 classes (bit number in the window; 31 = nothing)
  std::vector<int> bo(1,0),bcls; std::vector<uint8_t> bi; std::vector<__mmask16> bob; std::vector<size_t> ep2(M.dptr[nm]+1),epos(M.tptr[nd]+1); std::vector<float> oF(nm+16,0.f); std::vector<double> icum(nm+1,1.0);
  for(auto&w:win){ w.blk=(int)bcls.size(); w.all=0; for(int b=0;b<32;b++){w.sl[b]=0;w.det[b]=-1;w.last[b]=0;} double c=1;
    for(int m0=w.a;m0<w.b;m0+=16){ int k=0; const int e=std::min(m0+16,w.b); for(int m=m0;m<e;m++)k=std::max(k,M.dptr[m+1]-M.dptr[m]); const size_t r0=(size_t)bo.back()*16; bi.resize(r0+(size_t)k*16,31); __mmask16 ob=0;
      for(int m=m0;m<e;m++){ if(M.mobs[m])ob|=(__mmask16)(1u<<(m-m0)); c*=ir0[m]; icum[m]=c; oF[m]=(float)(odds0[m]*(1+1e-6)); for(int x=M.dptr[m];x<M.dptr[m+1];x++){ const size_t q=r0+(size_t)(x-M.dptr[m])*16+(m-m0); const int b=ci[x]; bi[q]=(uint8_t)b; ep2[x]=q; epos[M.dpos[x]]=q; w.all|=1u<<b; w.sl[b]=M.slot[M.dlist[x]]; w.det[b]=M.dlist[x]; w.last[b]=q; } }
      bcls.push_back(m0); bob.push_back(ob); bo.push_back(bo.back()+k); } } const size_t nrow=(size_t)bo.back()*16; const bool plain=sml.empty();
""")
# --- look-ahead
rep("std::vector<float> sfx(M.tptr[nd]+1),term(nm+16),","std::vector<float> bv(nrow+16,1.f),term(nm+32),")
a=s.index("      gset(); for(int m=0;m<nm;m++){float w=(float)odds[m];"); b=s.index("      // leak guide: odds of the next rounds")
s=s[:a]+"""      gset();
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
"""+s[b:]
# --- the class loop
rep("double sm2[2]={0,0},mxU[2][32],down=1,up=1;","double sm2[2]={0,0},down=1,up=1; alignas(64) float mxU[2][32],FO[32];")
rep("          load(); double vl[32]; uint32_t late=0; // late: detectors whose look-ahead moved while classes were skipped\n          for(int m=Wn.a;m<Wn.b;m++){ const int n=B.n,k=M.dptr[m+1]-M.dptr[m],x0=M.dptr[m]; const int*dl=M.dlist+x0; const double o=odds[m]; if(o<=0)continue; thr[0]*=ir[m]; thr[1]*=ir[m]; nwork+=n; const uint32_t",
"""          load(); for(int b=0;b<32;b++)FO[b]=(float)fi[Wn.sl[b]]; const double th0=thr[0],th1=thr[1];
          // which classes of block q could still bring some state above the cut? looser than the test below, so it never loses one
          auto test=[&](int q,int m0,__mmask16 want)->__mmask16{ const __m512 one=_mm512_set1_ps(1.f),tiny=_mm512_set1_ps(1e-30f),F0=_mm512_load_ps(FO),F1=_mm512_load_ps(FO+16),X0=_mm512_load_ps(mxU[0]),X1=_mm512_load_ps(mxU[0]+16),Y0=_mm512_load_ps(mxU[1]),Y1=_mm512_load_ps(mxU[1]+16);
            const __m512i au=_mm512_set1_epi32((int)(AU&0x7fffffffu)),ap=_mm512_set1_epi32((int)(AP|0x80000000u)),i1=_mm512_set1_epi32(1); __m512 g=_mm512_maskz_loadu_ps(want,&oF[m0]),al=g,m1=_mm512_setzero_ps(),m2=m1;
            for(int r=bo[q];r<bo[q+1];r++){ const __m512i ix=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)&bi[(size_t)r*16])),bt=_mm512_sllv_epi32(i1,ix); const __mmask16 cu=_mm512_test_epi32_mask(bt,au),cp=_mm512_test_epi32_mask(bt,ap);
              const __m512 v=_mm512_mask_mov_ps(_mm512_loadu_ps(&bv[(size_t)r*16]),cp,one); g=_mm512_mul_ps(g,v); al=_mm512_max_ps(_mm512_mul_ps(al,_mm512_mask_max_ps(v,cu,v,_mm512_permutex2var_ps(F0,ix,F1))),tiny);
              m1=_mm512_mask_max_ps(m1,cu,m1,_mm512_permutex2var_ps(X0,ix,X1)); m2=_mm512_mask_max_ps(m2,cu,m2,_mm512_permutex2var_ps(Y0,ix,Y1)); }
            const double c=(q>Wn.blk?icum[m0-1]:1.0)*down*(1-3e-4); const __m512 a0=_mm512_set1_ps((float)(th0*c)),a1=_mm512_set1_ps((float)(th1*c)); const __mmask16 ob=bob[q];
            return (_mm512_cmp_ps_mask(_mm512_max_ps(_mm512_mul_ps(g,_mm512_set1_ps((float)sm2[0])),_mm512_mul_ps(al,m1)),_mm512_mask_blend_ps(ob,a0,a1),_CMP_GE_OQ)|_mm512_cmp_ps_mask(_mm512_max_ps(_mm512_mul_ps(g,_mm512_set1_ps((float)sm2[1])),_mm512_mul_ps(al,m2)),_mm512_mask_blend_ps(ob,a1,a0),_CMP_GE_OQ))&want; };
          for(int q=Wn.blk,m0=Wn.a;m0<Wn.b;q++,m0+=16){ const int cn=std::min(16,Wn.b-m0); nwork+=(double)B.n*cn; __mmask16 go=test(q,m0,(__mmask16)((1u<<cn)-1));
          while(go){ const int yy=__builtin_ctz(go),m=m0+yy; go&=(__mmask16)(go-1); const __mmask16 later=(__mmask16)(((1u<<cn)-1)&~((2u<<yy)-1)); const int n=B.n,k=M.dptr[m+1]-M.dptr[m],x0=M.dptr[m]; const int*dl=M.dlist+x0; const double o=odds[m]; if(o<=0)continue; thr[0]=th0*icum[m]; thr[1]=th1*icum[m]; const uint32_t""")
rep("              if(!go){ for(int a=0;a<k;a++){vl[ci[x0+a]]=fn[a];late|=1u<<ci[x0+a];} continue; } } // no state can reach the cut with this class","              if(!go)continue; } // no state can reach the cut with this class")
rep("fs[sl]=fn[a]; fi[sl]=1/fn[a]; const double z=std::min(1.0,rt2[a]*(1+1e-6)); mxU[0][b]*=z; mxU[1][b]*=z; late&=~(1u<<b); }","fs[sl]=fn[a]; fi[sl]=1/fn[a]; FO[b]=(float)fi[sl]; const float z=(float)std::min(1.0,rt2[a]*(1+1e-6)); mxU[0][b]*=z; mxU[1][b]*=z; }")
rep("            if(!c)continue; B.room(c+8); grow(n+c); const u64*ma=&mm[m*W];","            if(!c){ if(later)go=test(q,m0,later); continue; } B.room(c+8); grow(n+c); const u64*ma=&mm[m*W];")
rep("double*mx=mxU[sec]; while(u){const int c=__builtin_ctz(u);u&=u-1;if(sv>mx[c])mx[c]=sv;}","float*mx=mxU[sec]; while(u){const int c=__builtin_ctz(u);u&=u-1;if(sv>mx[c])mx[c]=(float)sv;}")
rep("double*mx=mxU[sec]; while(u){const int b=__builtin_ctz(u);u&=u-1;if(v>mx[b])mx[b]=v;}","float*mx=mxU[sec]; while(u){const int b=__builtin_ctz(u);u&=u-1;if(v>mx[b])mx[b]=(float)v;}")
rep("            nwork+=c; if(B.n>4*K){ store(); shrink(); load(); } }\n          { uint32_t y=late&AU; while(y){ const int b=__builtin_ctz(y); y&=y-1; int k=W-1; while(eo[k]>b)k--; const int sl=64*k+__builtin_ctzll(_pdep_u64(1ULL<<(b-eo[k]),em[k])); const double z=vl[b]*fi[sl]; if(z>=0.97)continue;",
"            nwork+=c; if(B.n>4*K){ store(); shrink(); load(); for(int b=0;b<32;b++)FO[b]=(float)fi[Wn.sl[b]]; } if(later)go=test(q,m0,later); } }\n          thr[0]=th0*icum[Wn.b-1]; thr[1]=th1*icum[Wn.b-1];\n          { uint32_t y=Wn.all&AU; while(y){ const int b=__builtin_ctz(y); y&=y-1; const int sl=Wn.sl[b]; const double vb=bv[Wn.last[b]],z=vb*fi[sl]; if(z>=0.97)continue;")
rep("fs[sl]=vl[b]; fi[sl]=1/vl[b]; } }","fs[sl]=vb; fi[sl]=1/vb; } }")
rep("store(); } }\n#else\n        {\n        // open detectors","store(); } }\n#else\n        {\n        // open detectors")
# --- births: the vector filter also when some leaks can be handed over (H). States with an empty leak set never need the slow path
rep("          if(!M.H){ // score of the leaked copy of every state, eight at a time.","          const bool hq=M.H&&hasH[q]; { // score of the leaked copy of every state, eight at a time.")
rep("              ok&=B.lane(n-x); _mm256_mask_compressstoreu_epi32(&out[nc],ok,id); nc+=__builtin_popcount(ok); }\n            ub=1e300; }\n          else\n#endif\n          { for(int k2=0;",
"""              if(hq){ const __m512i a=_mm512_loadu_si512(&B.lk[x]),b=_mm512_loadu_si512(&B.lk[x+4]); const unsigned u=_mm512_test_epi64_mask(a,a),v=_mm512_test_epi64_mask(b,b); ok|=(__mmask8)(_pext_u32(u|u>>1,0x55)|_pext_u32(v|v>>1,0x55)<<4); }
              ok&=B.lane(n-x); _mm256_mask_compressstoreu_epi32(&out[nc],ok,id); nc+=__builtin_popcount(ok); }
            if(hq){ for(int k2=0;k2<W;k2++){u64 y=QM[a*W+k2]; while(y){int b=__builtin_ctzll(y);y&=y-1;ub*=std::max(1.0,cs2[64*k2+b]*fi[64*k2+b]);}} } else ub=1e300; }
#else
          { for(int k2=0;""")
rep("for(int x=0;x<n;x++)out[nc++]=x; }\n          if(L)tp.open(BIRTH,k,n);","for(int x=0;x<n;x++)out[nc++]=x; }\n#endif\n          if(L)tp.open(BIRTH,k,n);")
rep("  std::vector<double> odds0(nm),ir0(nm);","  std::vector<char> hasH(nq,0); if(M.H)for(int a=0;a<nq;a++)for(int b=0;b<nq;b++)if(M.H[a*nq+b]>0)hasH[b]=1;\n  std::vector<double> odds0(nm),ir0(nm);")
rep('extern "C" void lt10(','extern "C" void lt11(')
open('lt11.cpp','w').write(s); print('written',len(s))
