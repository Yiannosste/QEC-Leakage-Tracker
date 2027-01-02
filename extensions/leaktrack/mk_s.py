"""builds lt5s.cpp from lt5.cpp: the same engine, plus a sampler that draws whole error histories from the posterior (with or without the true logical bit)"""
s=open('lt5.cpp').read()
s=s.replace("struct Out{ double *pm,*cb,*cs,*cd,*ct,*ch; float*occ; double evw,labw; const uint8_t*lab; float*pre; };","struct Out{ double *pm,*cb,*cs,*cd,*ct,*ch; float*occ; double evw,labw; const uint8_t*lab; float*pre; int ns,mf,mode; int*ids; double*lps; };")
code=r'''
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
      if(L&&!dead&&O2.ns<=0){ // backward pass'''
assert "      if(L&&!dead){ // backward pass" in s
s=s.replace("      if(L&&!dead){ // backward pass",code[1:] if code[0]=='\n' else code)
s=s.replace('extern "C" void lt5(','extern "C" void lt5s(').replace("int threads,const uint8_t*raw,int nk){\n  Model M;","int threads,const uint8_t*raw,int nk,int ns,int mf,int mode,int*ids){\n  Model M;").replace("O.lab=lab;}","O.lab=lab;} O.ns=ns;O.mf=mf;O.mode=mode;O.ids=ids; if(ns>0)O.lab=lab;")
open('lt5s.cpp','w').write(s)
