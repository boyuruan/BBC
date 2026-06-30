// async-vs-sync disk IO test for IVF-PQ and IVF-RaBitQ.
//   codes in RAM, raw vectors on an O_DIRECT disk file (base_raw.bin, 512 B/record).
// Per query: scan probed clusters (RAM) -> top-CB survivors -> FETCH their raw
// vectors from disk -> exact L2 rerank -> top-k. The only thing that varies is the
// FETCH path:
//   [sync]  one blocking O_DIRECT pread per survivor (serial, latency-bound).
//   [async] libaio: submit all survivor reads (up to QD in flight), reap (batched,
//           bandwidth-bound) -- the AsyncVectorMap idea.
// Swept over both families x {sync,async} x thread counts.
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
#include <atomic>
#include <fcntl.h>
#include <unistd.h>
#include <libaio.h>

static const int K = 100;            // final top-k
static const int QD = 512;           // libaio max in-flight per thread
int N, d, nq, nlist, nprobe, M, ksub, dsub, k_gt;
int CB = 1000, NQM = 300;
std::string DIR = "/home/ruanboyu/Documents/BBC/prototype/diskio";

template <class T> std::vector<T> load(const std::string& p, size_t n) {
  FILE* f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "open %s\n", p.c_str()); exit(1); }
  std::vector<T> v(n); if (fread(v.data(), sizeof(T), n, f) != n) { fprintf(stderr, "short %s\n", p.c_str()); exit(1); }
  fclose(f); return v;
}
// globals (codes in RAM)
std::vector<float> h_cent, h_pq, h_P, h_sx, h_fip, h_eb, h_q;
std::vector<uint8_t> h_pqc; std::vector<uint32_t> h_rbq;
std::vector<int> h_off, h_lid, h_pr, h_gt;

// per-query scan -> top-CB survivor ids (by approx distance). family: 0=PQ 1=RaBitQ
static void scan_topcb(int qi, int family, std::vector<int>& surv) {
  const float* q = h_q.data() + (size_t)qi * d;
  std::vector<std::pair<float,int>> cand; cand.reserve(40000);
  std::vector<float> lut((size_t)M * ksub), Qt(d), qr(d);
  for (int p = 0; p < nprobe; ++p) {
    int c = h_pr[qi * nprobe + p]; if (c < 0) continue;
    const float* cv = h_cent.data() + (size_t)c * d;
    float sqr_y = 0; for (int j = 0; j < d; ++j) { qr[j] = q[j] - cv[j]; sqr_y += qr[j]*qr[j]; }
    if (family == 0) {  // PQ ADC LUT
      for (int m = 0; m < M; ++m) for (int code = 0; code < ksub; ++code) {
        const float* ps = h_pq.data() + ((size_t)(m*ksub+code))*dsub; float s=0;
        for (int j=0;j<dsub;++j){ float df=qr[m*dsub+j]-ps[j]; s+=df*df; } lut[m*ksub+code]=s; }
    } else {            // RaBitQ rotate
      for (int i = 0; i < d; ++i){ float s=0; for(int kk=0;kk<d;++kk) s+=qr[kk]*h_P[(size_t)kk*d+i]; Qt[i]=s; }
    }
    float sumQt = 0; if (family) for (int i=0;i<d;++i) sumQt+=Qt[i];
    int b = h_off[c], e = h_off[c+1];
    for (int mm = b; mm < e; ++mm) {
      int id = h_lid[mm]; float dist;
      if (family == 0) { const uint8_t* cd = h_pqc.data()+(size_t)id*M; dist=0; for(int m=0;m<M;++m) dist+=lut[m*ksub+cd[m]]; }
      else { const uint32_t* cw = h_rbq.data()+(size_t)id*4; float partial=0;
        for(int w=0;w<4;++w){ uint32_t bits=cw[w]; int base=w*32; while(bits){ int j=__builtin_ctz(bits); partial+=Qt[base+j]; bits&=bits-1; } }
        float ip=2.f*partial-sumQt; dist=sqr_y+h_sx[id]-2.f*h_fip[id]*ip; }
      cand.push_back({dist, id});
    }
  }
  int cb = std::min((int)cand.size(), CB);
  std::partial_sort(cand.begin(), cand.begin()+cb, cand.end());
  surv.resize(cb); for (int i=0;i<cb;++i) surv[i]=cand[i].second;
}

// rerank from fetched raw vectors (pool[i*d..] = survivor i's vector) -> top-K ids
static void rerank(int qi, const std::vector<int>& surv, const float* pool, int* out) {
  const float* q = h_q.data() + (size_t)qi*d; int cb=surv.size();
  std::vector<std::pair<float,int>> r(cb);
  for (int i=0;i<cb;++i){ const float* v=pool+(size_t)i*d; float s=0; for(int j=0;j<d;++j){float df=q[j]-v[j]; s+=df*df;} r[i]={s,surv[i]}; }
  int kk=std::min(cb,K); std::partial_sort(r.begin(), r.begin()+kk, r.end());
  for (int i=0;i<K;++i) out[i] = (i<kk)? r[i].second : -1;
}

struct Worker {
  int fd; io_context_t ctx; float* pool; char* raw512;  // raw512: 512B-aligned scratch per read
  std::vector<struct iocb> cbs; std::vector<struct iocb*> pcbs; std::vector<struct io_event> evs;
  void init() {
    fd = open((DIR+"/base_raw.bin").c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open O_DIRECT"); exit(1); }
    posix_memalign((void**)&pool, 512, (size_t)CB * d * sizeof(float));   // d*4 = 512 -> aligned slots
    ctx = 0; if (io_setup(QD, &ctx) != 0) { perror("io_setup"); exit(1); }
    cbs.resize(CB); pcbs.resize(CB); evs.resize(CB);
  }
  void fetch_sync(const std::vector<int>& surv) {
    for (size_t i=0;i<surv.size();++i){ char* dst=(char*)(pool+(size_t)i*d);
      ssize_t r = pread(fd, dst, 512, (off_t)surv[i]*512); if (r != 512){ perror("pread"); exit(1);} }
  }
  void fetch_async(const std::vector<int>& surv) {
    int cnt = surv.size();
    for (int i=0;i<cnt;++i){ io_prep_pread(&cbs[i], fd, pool+(size_t)i*d, 512, (off_t)surv[i]*512); pcbs[i]=&cbs[i]; }
    int sub=0, comp=0;
    while (comp < cnt) {
      while (sub < cnt && (sub-comp) < QD) {
        int n = std::min(cnt-sub, QD-(sub-comp));
        int r = io_submit(ctx, n, pcbs.data()+sub);
        if (r > 0) sub += r; else if (r == -EAGAIN) break; else { fprintf(stderr,"io_submit %s\n",strerror(-r)); exit(1); }
      }
      int r = io_getevents(ctx, 1, cnt-comp, evs.data(), nullptr);
      if (r > 0) comp += r; else if (r < 0) { fprintf(stderr,"io_getevents %s\n",strerror(-r)); exit(1); }
    }
  }
  ~Worker(){ if(pool) free(pool); io_destroy(ctx); if(fd>=0) close(fd); }
};

int main(int argc, char** argv) {
  for (int i=1;i<argc;++i){ std::string a=argv[i];
    if (a=="-cb"&&i+1<argc) CB=atoi(argv[++i]); else if (a=="-n"&&i+1<argc) NQM=atoi(argv[++i]); }
  FILE* mf=fopen((DIR+"/meta.txt").c_str(),"r"); char k[64]; long val;
  while(fscanf(mf,"%63s %ld",k,&val)==2){ std::string s=k;
    if(s=="N")N=val;else if(s=="d")d=val;else if(s=="nq")nq=val;else if(s=="nlist")nlist=val;
    else if(s=="nprobe")nprobe=val;else if(s=="M")M=val;else if(s=="ksub")ksub=val;else if(s=="dsub")dsub=val;else if(s=="k_gt")k_gt=val; }
  fclose(mf);
  if (NQM>nq) NQM=nq;
  h_cent=load<float>(DIR+"/centroids.f32",(size_t)nlist*d); h_pq=load<float>(DIR+"/pq_centroids.f32",(size_t)M*ksub*dsub);
  h_pqc=load<uint8_t>(DIR+"/pq_codes.u8",(size_t)N*M); h_P=load<float>(DIR+"/P.f32",(size_t)d*d);
  h_rbq=load<uint32_t>(DIR+"/rbq_code.u32",(size_t)N*4); h_sx=load<float>(DIR+"/sqr_x.f32",N);
  h_fip=load<float>(DIR+"/f_ip.f32",N); h_eb=load<float>(DIR+"/e_base.f32",N);
  h_off=load<int>(DIR+"/list_offsets.i32",nlist+1); h_lid=load<int>(DIR+"/list_ids.i32",N);
  h_pr=load<int>(DIR+"/probes.i32",(size_t)nq*nprobe); h_q=load<float>(DIR+"/queries.f32",(size_t)nq*d);
  h_gt=load<int>(DIR+"/gt.i32",(size_t)nq*k_gt);
  printf("N=%d d=%d nq=%d nlist=%d nprobe=%d  CB=%d  measure on %d queries  QD=%d\n", N,d,nq,nlist,nprobe,CB,NQM,QD);

  std::vector<int> out((size_t)NQM*K);
  std::vector<double> qlat(NQM, 0);

  auto run = [&](int family, int mode, int T) {  // mode 0=sync 1=async
    std::vector<std::thread> ths;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int t=0;t<T;++t) ths.emplace_back([&,t](){
      Worker w; w.init();
      std::vector<int> surv;
      for (int qi=t; qi<NQM; qi+=T) {
        auto a=std::chrono::high_resolution_clock::now();
        scan_topcb(qi, family, surv);
        if (mode==0) w.fetch_sync(surv); else w.fetch_async(surv);
        rerank(qi, surv, w.pool, out.data()+(size_t)qi*K);
        auto b=std::chrono::high_resolution_clock::now();
        qlat[qi]=std::chrono::duration<double,std::milli>(b-a).count();
      }
    });
    for (auto& th:ths) th.join();
    double wall = std::chrono::duration<double,std::milli>(std::chrono::high_resolution_clock::now()-t0).count();
    double mlat=0; for(int i=0;i<NQM;++i) mlat+=qlat[i]; mlat/=NQM;
    long hit=0; for(int qi=0;qi<NQM;++qi){ std::unordered_set<int> g(h_gt.begin()+(size_t)qi*k_gt,h_gt.begin()+(size_t)qi*k_gt+K);
      for(int j=0;j<K;++j) if(out[(size_t)qi*K+j]>=0 && g.count(out[(size_t)qi*K+j])) ++hit; }
    double recall=(double)hit/((double)NQM*K);
    printf("  %-7s %-5s T=%-2d | lat/q %8.3f ms | QPS %9.1f | recall@%d %.4f\n",
           family? "RaBitQ":"PQ", mode? "async":"sync", T, mlat, NQM/(wall/1e3), K, recall);
  };

  for (int family=0; family<2; ++family) {
    printf("\n==== %s (codes in RAM, raw vectors O_DIRECT on disk) ====\n", family? "IVF-RaBitQ":"IVF-PQ");
    for (int T : {1, 8, 32}) { run(family,0,T); run(family,1,T); }
  }
  return 0;
}
