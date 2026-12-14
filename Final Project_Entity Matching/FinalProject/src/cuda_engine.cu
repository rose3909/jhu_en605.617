#include "entity.hpp"
#include "similarity.hpp"
#include "cuda_utils.cuh"
#include <thrust/device_ptr.h>
#include <thrust/copy.h>
#include <thrust/sort.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/execution_policy.h>
#include <algorithm>
#include <memory>
#include <sstream>
#include <cstring>

__constant__ int constant_weights[4];
struct Meta {int zip,dob; uint8_t nl,al;};
struct View {const Record* aos;const char* name;const char* addr;const Meta* meta;size_t n;bool soa;};
struct HostSoA {std::vector<char> name,addr;std::vector<Meta> meta;
 explicit HostSoA(const std::vector<Record>& r){size_t n=r.size();name.resize(n*NAME_CAP);addr.resize(n*ADDR_CAP);meta.resize(n);for(size_t i=0;i<n;++i){for(int j=0;j<NAME_CAP;++j)name[j*n+i]=r[i].name[j];for(int j=0;j<ADDR_CAP;++j)addr[j*n+i]=r[i].address[j];meta[i]={r[i].zip,r[i].dob,r[i].nl,r[i].al};}}};
__device__ void load(View v,uint32_t i,Record& r){if(!v.soa){r=v.aos[i];return;}Meta m=v.meta[i];r.nl=m.nl;r.al=m.al;r.zip=m.zip;r.dob=m.dob;for(int j=0;j<m.nl;++j)r.name[j]=v.name[j*v.n+i];for(int j=0;j<m.al;++j)r.address[j]=v.addr[j*v.n+i];}
__global__ void feature_kernel(const Record* a,const Record* b,const Pair* p,Features* f,size_t n){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){Pair x=p[i];f[i]=features(a[x.a],b[x.b]);}}
__global__ void score_kernel(const Features* f,uint16_t* s,size_t n,Weights w){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)s[i]=score(f[i],w);}
// One thread per pair. Sorted candidates enable opportunistic A-record reuse.
// Record is trivially initialized; shared cache is populated by thread zero.
__global__ void fused_kernel(View a,View b,const Pair* p,uint16_t* s,size_t n,bool use_shared){
 size_t begin=size_t(blockIdx.x)*blockDim.x,i=begin+threadIdx.x,end=begin+blockDim.x-1;if(end>=n)end=n-1;
 __shared__ Record cache;
 bool same=use_shared && p[begin].a==p[end].a;
 if(same && threadIdx.x==0){Record tmp{};load(a,p[begin].a,tmp);cache=tmp;}
 if(use_shared)__syncthreads();
 if(i<n){Pair x=p[i];Record ra{},rb{};if(!same)load(a,x.a,ra);load(b,x.b,rb);s[i]=score(features(same?cache:ra,rb),Weights{constant_weights[0],constant_weights[1],constant_weights[2],constant_weights[3]});}
}
struct Pass {int threshold;__host__ __device__ bool operator()(uint16_t s)const{return s>=threshold;}};
struct Order {const uint16_t* s;__host__ __device__ bool operator()(uint32_t a,uint32_t b)const{return s[a]!=s[b]?s[a]>s[b]:a<b;}};
struct BatchEvents {Event h0,h1,k1,d1;};
std::string gpu_info(){int dev=0;CUDA(cudaGetDevice(&dev));cudaDeviceProp p{};CUDA(cudaGetDeviceProperties(&p,dev));int runtime=0,driver=0;CUDA(cudaRuntimeGetVersion(&runtime));CUDA(cudaDriverGetVersion(&driver));std::ostringstream s;s<<p.name<<" | compute "<<p.major<<'.'<<p.minor<<" | SMs "<<p.multiProcessorCount<<" | memory bytes "<<p.totalGlobalMem<<" | async engines "<<p.asyncEngineCount<<" | runtime "<<runtime<<" | driver "<<driver;return s.str();}
Result gpu_match(const Dataset& d,const Candidates& c,const Options& o,bool optimized){
 Result r;auto start=Clock::now();size_t n=c.pairs.size(),na=d.a.size(),nb=d.b.size();r.scores.resize(n);if(!n){r.t.total=ms(start);return r;}
 bool soa=optimized&&o.soa,pinned=optimized&&o.pinned;size_t batch=optimized?std::min(n,o.batch):n;
 Device<Record> da(soa?0:na),db(soa?0:nb);Device<char> an(soa?na*NAME_CAP:0),aa(soa?na*ADDR_CAP:0),bn(soa?nb*NAME_CAP:0),ba(soa?nb*ADDR_CAP:0);Device<Meta> am(soa?na:0),bm(soa?nb:0);
 Device<Pair> dp(n);Device<uint16_t> ds(n);Device<Features> df(optimized?0:n);Device<uint32_t> indices(n);
 Pinned<Pair> hp(pinned?n:0);Pinned<uint16_t> hs(pinned?n:0);
 if(pinned)std::memcpy(hp.p,c.pairs.data(),n*sizeof(Pair));
 std::unique_ptr<HostSoA> ha,hb;if(soa){ha=std::make_unique<HostSoA>(d.a);hb=std::make_unique<HostSoA>(d.b);}
 View va{da.p,an.p,aa.p,am.p,na,soa},vb{db.p,bn.p,ba.p,bm.p,nb,soa};
 std::vector<std::unique_ptr<Stream>> streams;for(int i=0;i<(optimized?o.streams:1);++i)streams.emplace_back(std::make_unique<Stream>());
 Event rec0,rec1;size_t batches=(n+batch-1)/batch;std::vector<std::unique_ptr<BatchEvents>> ev;for(size_t i=0;i<batches;++i)ev.emplace_back(std::make_unique<BatchEvents>());
 r.t.setup=ms(start);auto pipe=Clock::now();rec0.mark();
 if(soa){CUDA(cudaMemcpy(an.p,ha->name.data(),na*NAME_CAP,cudaMemcpyHostToDevice));CUDA(cudaMemcpy(aa.p,ha->addr.data(),na*ADDR_CAP,cudaMemcpyHostToDevice));CUDA(cudaMemcpy(am.p,ha->meta.data(),na*sizeof(Meta),cudaMemcpyHostToDevice));CUDA(cudaMemcpy(bn.p,hb->name.data(),nb*NAME_CAP,cudaMemcpyHostToDevice));CUDA(cudaMemcpy(ba.p,hb->addr.data(),nb*ADDR_CAP,cudaMemcpyHostToDevice));CUDA(cudaMemcpy(bm.p,hb->meta.data(),nb*sizeof(Meta),cudaMemcpyHostToDevice));}
 else{CUDA(cudaMemcpy(da.p,d.a.data(),na*sizeof(Record),cudaMemcpyHostToDevice));CUDA(cudaMemcpy(db.p,d.b.data(),nb*sizeof(Record),cudaMemcpyHostToDevice));}
 if(optimized){int w[]={o.weights.name,o.weights.address,o.weights.zip,o.weights.dob};CUDA(cudaMemcpyToSymbol(constant_weights,w,sizeof(w)));}rec1.mark();r.t.h2d=elapsed(rec0,rec1);
 for(size_t j=0;j<batches;++j){size_t off=j*batch,count=std::min(batch,n-off);auto s=streams[j%streams.size()]->s;auto& e=*ev[j];int blocks=int((count+o.threads-1)/o.threads);e.h0.mark(s);
  if(optimized)CUDA(cudaMemcpyAsync(dp.p+off,(pinned?hp.p:c.pairs.data())+off,count*sizeof(Pair),cudaMemcpyHostToDevice,s));
  else {CUDA(cudaMemcpyAsync(dp.p+off,c.pairs.data()+off,count*sizeof(Pair),cudaMemcpyHostToDevice,s));CUDA(cudaStreamSynchronize(s));}
  e.h1.mark(s);
  if(optimized)fused_kernel<<<blocks,o.threads,0,s>>>(va,vb,dp.p+off,ds.p+off,count,o.shared);
  else {feature_kernel<<<blocks,o.threads,0,s>>>(da.p,db.p,dp.p+off,df.p+off,count);CUDA(cudaGetLastError());score_kernel<<<blocks,o.threads,0,s>>>(df.p+off,ds.p+off,count,o.weights);}
  CUDA(cudaGetLastError());e.k1.mark(s);
  CUDA(cudaMemcpyAsync((pinned?hs.p:r.scores.data())+off,ds.p+off,count*sizeof(uint16_t),cudaMemcpyDeviceToHost,s));e.d1.mark(s);
 }
 for(auto& s:streams)CUDA(cudaStreamSynchronize(s->s));r.t.pipeline=ms(pipe);
 for(auto& ptr:ev){auto& e=*ptr;r.t.h2d+=elapsed(e.h0,e.h1);r.t.kernel+=elapsed(e.h1,e.k1);r.t.d2h+=elapsed(e.k1,e.d1);}
 if(pinned)std::memcpy(r.scores.data(),hs.p,n*sizeof(uint16_t));
 // Both GPU implementations use the same device compaction and ranking, so comparisons are fair.
 auto rank=Clock::now();auto first=thrust::make_counting_iterator<uint32_t>(0);auto out=thrust::device_pointer_cast(indices.p);
 auto end=thrust::copy_if(thrust::device,first,first+static_cast<uint32_t>(n),thrust::device_pointer_cast(ds.p),out,Pass{o.threshold});
 size_t matches=end-out;thrust::sort(thrust::device,out,end,Order{ds.p});CUDA(cudaDeviceSynchronize());r.ranked.resize(matches);
 if(matches)CUDA(cudaMemcpy(r.ranked.data(),indices.p,matches*sizeof(uint32_t),cudaMemcpyDeviceToHost));r.t.rank=ms(rank);r.t.total=ms(start);return r;
}
