// async-vs-sync disk IO at 10M / large-k (MS MARCO 1024-d). D/K/CB-generic.
// Codes in RAM, raw vectors on O_DIRECT disk (RECSZ = d*4 = 4096 B = one 4 KiB block).
// Per family: scan+select top-CB survivors ONCE (cached) -> then bench the FETCH path
// (sync serial pread vs async batched libaio) + rerank, over thread counts. This
// isolates the async-IO question from the (fixed, heavy) scan.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_set>
#include <chrono>
#include <thread>
#include <fcntl.h>
#include <unistd.h>
#include <libaio.h>

int N,d,nlist,nprobe_max,M,ksub,dsub,nq_meta;
int RECSZ, NWORDS, QD=512;
std::string IDX="/m/idx", RAW="/m/base_raw.bin";
int FAMILY=-1, KOUT=10000, CB=20000, NPROBE=512, NQ=128, GTK=100000, GTN=256, ASYNC_ONLY=0, FORCE_T=0;

template<class T> std::vector<T> load(const std::string&p,size_t n){FILE*f=fopen(p.c_str(),"rb");if(!f){fprintf(stderr,"open %s\n",p.c_str());exit(1);}std::vector<T> v(n);if(fread(v.data(),sizeof(T),n,f)!=n){fprintf(stderr,"short %s\n",p.c_str());exit(1);}fclose(f);return v;}
std::vector<float> h_cent,h_pq,h_P,h_sx,h_fip,h_q; std::vector<uint8_t> h_pqc; std::vector<uint32_t> h_rbq;
std::vector<int> h_off,h_lid,h_pr,h_gt;

static void scan_select(int qi,int family,std::vector<int>&surv){
  const float* q=h_q.data()+(size_t)qi*d;
  static thread_local std::vector<std::pair<float,int>> cand; cand.clear(); cand.reserve(2000000);
  std::vector<float> lut((size_t)M*ksub), Qt(d), qr(d);
  for(int p=0;p<NPROBE;++p){
    int c=h_pr[(size_t)qi*nprobe_max+p]; if(c<0) continue;
    const float* cv=h_cent.data()+(size_t)c*d;
    float sqr_y=0; for(int j=0;j<d;++j){qr[j]=q[j]-cv[j]; sqr_y+=qr[j]*qr[j];}
    if(family==0){ for(int m=0;m<M;++m) for(int code=0;code<ksub;++code){ const float* ps=h_pq.data()+((size_t)(m*ksub+code))*dsub; float s=0; for(int j=0;j<dsub;++j){float df=qr[m*dsub+j]-ps[j]; s+=df*df;} lut[m*ksub+code]=s; } }
    else { for(int i=0;i<d;++i){float s=0; for(int kk=0;kk<d;++kk) s+=qr[kk]*h_P[(size_t)kk*d+i]; Qt[i]=s;} }
    float sumQt=0; if(family) for(int i=0;i<d;++i) sumQt+=Qt[i];
    int b=h_off[c],e=h_off[c+1];
    for(int mm=b;mm<e;++mm){ int id=h_lid[mm]; float dist;
      if(family==0){ const uint8_t* cd=h_pqc.data()+(size_t)id*M; dist=0; for(int m=0;m<M;++m) dist+=lut[m*ksub+cd[m]]; }
      else { const uint32_t* cw=h_rbq.data()+(size_t)id*NWORDS; float partial=0; for(int w=0;w<NWORDS;++w){uint32_t bits=cw[w]; int base=w*32; while(bits){int j=__builtin_ctz(bits); partial+=Qt[base+j]; bits&=bits-1;}} float ip=2.f*partial-sumQt; dist=sqr_y+h_sx[id]-2.f*h_fip[id]*ip; }
      cand.push_back({dist,id}); }
  }
  int cb=std::min((int)cand.size(),CB);
  std::partial_sort(cand.begin(),cand.begin()+cb,cand.end());
  surv.resize(cb); for(int i=0;i<cb;++i) surv[i]=cand[i].second;
}

struct Worker{ int fd; io_context_t ctx; float* pool; std::vector<struct iocb> cbs; std::vector<struct iocb*> pcbs; std::vector<struct io_event> evs;
  void init(int cap){ fd=open(RAW.c_str(),O_RDONLY|O_DIRECT); if(fd<0){perror("open O_DIRECT");exit(1);} posix_memalign((void**)&pool,512,(size_t)cap*RECSZ); ctx=0; if(io_setup(QD,&ctx)){perror("io_setup");exit(1);} cbs.resize(cap);pcbs.resize(cap);evs.resize(cap);}
  void fetch_sync(const std::vector<int>&s){ for(size_t i=0;i<s.size();++i){ char* dst=(char*)pool+i*RECSZ; if(pread(fd,dst,RECSZ,(off_t)s[i]*RECSZ)!=RECSZ){perror("pread");exit(1);} } }
  void fetch_async(const std::vector<int>&s){ int cnt=s.size(); for(int i=0;i<cnt;++i){io_prep_pread(&cbs[i],fd,(char*)pool+(size_t)i*RECSZ,RECSZ,(off_t)s[i]*RECSZ);pcbs[i]=&cbs[i];}
    int sub=0,comp=0; while(comp<cnt){ while(sub<cnt&&(sub-comp)<QD){int n=std::min(cnt-sub,QD-(sub-comp));int r=io_submit(ctx,n,pcbs.data()+sub); if(r>0)sub+=r; else if(r==-EAGAIN)break; else{fprintf(stderr,"io_submit %s\n",strerror(-r));exit(1);}}
      int r=io_getevents(ctx,1,cnt-comp,evs.data(),nullptr); if(r>0)comp+=r; else if(r<0){fprintf(stderr,"io_getevents %s\n",strerror(-r));exit(1);} } }
  ~Worker(){ if(pool)free(pool); io_destroy(ctx); if(fd>=0)close(fd);} };

static void rerank(int qi,const std::vector<int>&surv,const float* pool,int* out){
  const float* q=h_q.data()+(size_t)qi*d; int cb=surv.size();
  std::vector<std::pair<float,int>> r(cb);
  for(int i=0;i<cb;++i){const float* v=pool+(size_t)i*d; float s=0; for(int j=0;j<d;++j){float df=q[j]-v[j]; s+=df*df;} r[i]={s,surv[i]};}
  int kk=std::min(cb,KOUT); std::partial_sort(r.begin(),r.begin()+kk,r.end());
  for(int i=0;i<KOUT;++i) out[i]=(i<kk)?r[i].second:-1;
}

int main(int argc,char**argv){
  for(int i=1;i<argc;++i){std::string a=argv[i];
    if(a=="-family")FAMILY=atoi(argv[++i]); else if(a=="-k")KOUT=atoi(argv[++i]); else if(a=="-cb")CB=atoi(argv[++i]);
    else if(a=="-nprobe")NPROBE=atoi(argv[++i]); else if(a=="-nq")NQ=atoi(argv[++i]); else if(a=="-gtk")GTK=atoi(argv[++i]);
    else if(a=="-gtn")GTN=atoi(argv[++i]); else if(a=="-async_only")ASYNC_ONLY=1; else if(a=="-T")FORCE_T=atoi(argv[++i]); }
  FILE*mf=fopen((IDX+"/meta.txt").c_str(),"r"); char k[64]; long val;
  while(fscanf(mf,"%63s %ld",k,&val)==2){std::string s=k; if(s=="N")N=val;else if(s=="d")d=val;else if(s=="nq")nq_meta=val;else if(s=="nlist")nlist=val;else if(s=="nprobe")nprobe_max=val;else if(s=="M")M=val;else if(s=="ksub")ksub=val;else if(s=="dsub")dsub=val;}
  fclose(mf); RECSZ=d*4; NWORDS=d/32;
  printf("N=%d d=%d nlist=%d M=%d | RECSZ=%d NWORDS=%d | K=%d CB=%d NPROBE=%d NQ=%d\n",N,d,nlist,M,RECSZ,NWORDS,KOUT,CB,NPROBE,NQ);
  h_cent=load<float>(IDX+"/centroids.f32",(size_t)nlist*d); h_pq=load<float>(IDX+"/pq_centroids.f32",(size_t)M*ksub*dsub);
  h_pqc=load<uint8_t>(IDX+"/pq_codes.u8",(size_t)N*M); h_P=load<float>(IDX+"/P.f32",(size_t)d*d);
  h_rbq=load<uint32_t>(IDX+"/rbq_code.u32",(size_t)N*NWORDS); h_sx=load<float>(IDX+"/sqr_x.f32",N); h_fip=load<float>(IDX+"/f_ip.f32",N);
  h_off=load<int>(IDX+"/list_offsets.i32",nlist+1); h_lid=load<int>(IDX+"/list_ids.i32",N);
  h_pr=load<int>(IDX+"/probes.i32",(size_t)nq_meta*nprobe_max); h_q=load<float>(IDX+"/queries.f32",(size_t)nq_meta*d);
  h_gt=load<int>(IDX+"/gt100k_"+std::to_string(GTN)+".i32",(size_t)GTN*GTK);  // GT for first GTN queries

  std::vector<int> out((size_t)NQ*KOUT); std::vector<double> qlat(NQ,0);
  auto recall=[&](){ long hit=0; for(int qi=0;qi<NQ;++qi){ std::unordered_set<int> g(h_gt.begin()+(size_t)qi*GTK, h_gt.begin()+(size_t)qi*GTK+KOUT); for(int j=0;j<KOUT;++j) if(out[(size_t)qi*KOUT+j]>=0&&g.count(out[(size_t)qi*KOUT+j]))++hit; } return (double)hit/((double)NQ*KOUT); };

  auto do_family=[&](int family){
    // scan+select survivors ONCE (cached)
    std::vector<std::vector<int>> surv(NQ);
    auto ts=std::chrono::high_resolution_clock::now();
    std::vector<std::thread> sth; int T0=std::min(32,NQ);
    for(int t=0;t<T0;++t) sth.emplace_back([&,t]{for(int qi=t;qi<NQ;qi+=T0) scan_select(qi,family,surv[qi]);});
    for(auto&x:sth)x.join();
    double scan_ms=std::chrono::duration<double,std::milli>(std::chrono::high_resolution_clock::now()-ts).count();
    double avgcb=0; for(auto&s:surv) avgcb+=s.size(); avgcb/=NQ;
    printf("\n==== %s (10M, codes RAM, raw O_DIRECT) ====\n", family?"IVF-RaBitQ":"IVF-PQ");
    printf("  scan+select %d queries: %.0f ms total (%.1f ms/q, cached); avg survivors=%.0f\n", NQ, scan_ms, scan_ms/NQ, avgcb);
    auto run=[&](int mode,int T){
      auto t0=std::chrono::high_resolution_clock::now();
      std::vector<std::thread> ths;
      for(int t=0;t<T;++t) ths.emplace_back([&,t]{ Worker w; w.init(CB);
        for(int qi=t;qi<NQ;qi+=T){ auto a=std::chrono::high_resolution_clock::now();
          if(mode==0) w.fetch_sync(surv[qi]); else w.fetch_async(surv[qi]);
          rerank(qi,surv[qi],w.pool,out.data()+(size_t)qi*KOUT);
          qlat[qi]=std::chrono::duration<double,std::milli>(std::chrono::high_resolution_clock::now()-a).count(); } });
      for(auto&x:ths)x.join();
      double wall=std::chrono::duration<double,std::milli>(std::chrono::high_resolution_clock::now()-t0).count();
      double ml=0; for(int i=0;i<NQ;++i) ml+=qlat[i]; ml/=NQ;
      printf("  %-5s T=%-2d | fetch+rerank lat/q %9.3f ms | QPS %8.1f | recall@%d %.4f\n", mode?"async":"sync", T, ml, NQ/(wall/1e3), KOUT, recall());
    };
    // top-100k pools are big (CB*RECSZ/thread) -> cap threads by memory (~1.5GB/thread budget)
    long pool_mb=(long)CB*RECSZ/(1<<20); std::vector<int> Ts;
    if(FORCE_T>0){ if((long)FORCE_T*pool_mb<12000) Ts.push_back(FORCE_T); }
    else for(int T:{1,8,32}) if((long)T*pool_mb < 12000) Ts.push_back(T);
    for(int T:Ts){ if(!ASYNC_ONLY) run(0,T); run(1,T); }
  };
  if(FAMILY<0){ do_family(0); do_family(1);} else do_family(FAMILY);
  return 0;
}
