#include "entity.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
namespace fs=std::filesystem;
void usage(){std::cout<<R"(GPU-Accelerated Entity Resolution
Usage: entity_match [options]
 --records N         records per dataset (default 500)
 --pairs N           approximate exhaustive workload: rounds sqrt(N) to records, sets exhaustive
 --blocking MODE     exhaustive|zip|year|union (default union)
 --mode MODE         all|cpu|baseline|optimized
 --threads N        32..1024, multiple of 32
 --batch N          candidate pairs per optimized stream batch
 --streams N        1..8
 --pinned 0|1       pinned host staging for optimized path
 --layout aos|soa   optimized record storage
 --shared 0|1       optimized shared A-record cache
 --weights N A Z D  nonnegative integers summing to 100
 --threshold X      0..1
 --corruption X     probability per name/address, 0..1
 --overlap X        fraction of B records copied from A, 0..1
 --seed N --repeats N --out DIR --label NAME --samples 0|1
 --export-matches 0|1  export all ranked links (first repeat, default off)
 --self-test        CPU and CUDA tests
 --self-test-cpu    CPU-only tests
 --help
)";}
std::string csv(std::string s){std::string r="\"";for(char c:s){if(c=='\"')r+='\"';r+=c;}return r+'\"';}
std::ofstream append(const fs::path& p,const std::string& header){bool h=!fs::exists(p)||fs::file_size(p)==0;std::ofstream f(p,std::ios::app);if(!f)throw std::runtime_error("Cannot write "+p.string());if(h)f<<header<<'\n';f<<std::fixed<<std::setprecision(6);return f;}
long long integer(const std::string& s){size_t pos=0;auto x=std::stoll(s,&pos);if(pos!=s.size())throw std::runtime_error("Invalid integer: "+s);return x;}
double real(const std::string& s){size_t pos=0;auto x=std::stod(s,&pos);if(pos!=s.size()||!std::isfinite(x))throw std::runtime_error("Invalid number: "+s);return x;}
int main(int argc,char** argv){try{Options o;bool test=false,cpu_test=false;size_t target=0;
 for(int i=1;i<argc;++i){std::string a=argv[i];auto next=[&](){if(++i>=argc)throw std::runtime_error("Missing value for "+a);return std::string(argv[i]);};auto number=[&](long long min,long long max){auto v=integer(next());if(v<min||v>max)throw std::runtime_error("Out of range: "+a);return v;};auto prob=[&](){double x=real(next());if(x<0||x>1)throw std::runtime_error("Expected 0..1: "+a);return x;};
 if(a=="--help"){usage();return 0;}else if(a=="--self-test")test=true;else if(a=="--self-test-cpu")cpu_test=true;
 else if(a=="--records")o.records=number(1,100000);else if(a=="--pairs")target=number(1,50000000);else if(a=="--blocking")o.blocking=next();else if(a=="--mode")o.mode=next();else if(a=="--threads")o.threads=number(32,1024);else if(a=="--batch")o.batch=number(1,50000000);else if(a=="--streams")o.streams=number(1,8);else if(a=="--pinned")o.pinned=number(0,1);else if(a=="--shared")o.shared=number(0,1);else if(a=="--samples")o.samples=number(0,1);else if(a=="--export-matches")o.export_matches=number(0,1);
 else if(a=="--layout"){auto v=next();if(v!="aos"&&v!="soa")throw std::runtime_error("Invalid layout");o.soa=v=="soa";}
 else if(a=="--weights"){o.weights.name=number(0,100);o.weights.address=number(0,100);o.weights.zip=number(0,100);o.weights.dob=number(0,100);}
 else if(a=="--threshold")o.threshold=int(std::lround(prob()*SCALE));else if(a=="--corruption")o.corruption=prob();else if(a=="--overlap")o.overlap=prob();else if(a=="--seed")o.seed=number(0,4294967295LL);else if(a=="--repeats")o.repeats=number(1,20);else if(a=="--out")o.out=next();else if(a=="--label")o.label=next();else throw std::runtime_error("Unknown option: "+a);}
 if(test||cpu_test){self_test(test);return 0;}
 if(target){o.records=size_t(std::llround(std::sqrt(double(target))));o.blocking="exhaustive";}
 if(o.threads%32)throw std::runtime_error("Threads must be multiple of 32");
 if(o.weights.name+o.weights.address+o.weights.zip+o.weights.dob!=100)throw std::runtime_error("Weights must sum to 100");
 if(o.blocking!="exhaustive"&&o.blocking!="zip"&&o.blocking!="year"&&o.blocking!="union")throw std::runtime_error("Invalid blocking mode");
 if(o.mode!="all"&&o.mode!="cpu"&&o.mode!="baseline"&&o.mode!="optimized")throw std::runtime_error("Invalid mode");
 if(o.blocking=="exhaustive"&&o.records*o.records>50000000ULL)throw std::runtime_error("Exhaustive workload exceeds 50M pair limit");
 fs::create_directories(o.out);auto path=fs::path(o.out);std::string device=o.mode=="cpu"?"not used":gpu_info();
 std::cout<<"\nGPU-ACCELERATED ENTITY RESOLUTION | EN605.617\n"<<"Device: "<<device<<"\nExperiment: "<<o.label<<"\n";
 auto gen=Clock::now();auto d=generate(o);double gen_ms=ms(gen);auto build=Clock::now();auto c=candidates(d,o.blocking);double block_ms=ms(build);uint64_t exhaustive=uint64_t(d.a.size())*d.b.size();double reduction=1-double(c.pairs.size())/exhaustive;double block_recall=d.truth?double(c.truth)/d.truth:0;
 std::cout<<"Records per source: "<<o.records<<" | Candidate pairs: "<<c.pairs.size()<<" | Truth: "<<d.truth<<" | Blocking recall: "<<block_recall<<"\n";
 auto bf=append(path/"blocking.csv","label,seed,records,corruption,overlap,blocking,exhaustive_pairs,candidate_pairs,truth_total,truth_candidates,reduction,blocking_recall,generation_ms,blocking_ms");
 bf<<csv(o.label)<<','<<o.seed<<','<<o.records<<','<<o.corruption<<','<<o.overlap<<','<<o.blocking<<','<<exhaustive<<','<<c.pairs.size()<<','<<d.truth<<','<<c.truth<<','<<reduction<<','<<block_recall<<','<<gen_ms<<','<<block_ms<<'\n';
 auto bench=append(path/"benchmark.csv","label,repeat,implementation,device,seed,records,pairs,blocking,corruption,overlap,threshold,weight_name,weight_address,weight_zip,weight_dob,threads,batch,streams,pinned,layout,shared,setup_ms,h2d_ms,kernel_ms,d2h_ms,pipeline_ms,rank_ms,total_ms,workflow_ms,cpu_speedup,comparisons_per_second,score_mismatches,ranking_equal,max_score_diff");
 auto acc=append(path/"accuracy.csv","label,repeat,implementation,seed,records,pairs,blocking,corruption,overlap,threshold,weight_name,weight_address,weight_zip,weight_dob,truth_total,truth_candidates,tp,fp,fn,tn_candidates,precision,recall,f1");
 auto save=[&](const Result& r,const Result& ref,const std::string& impl,int rep){bool opt=impl=="optimized",gpu=impl!="cpu";size_t mismatch=0;int maxdiff=0;for(size_t i=0;i<r.scores.size();++i){int v=std::abs(int(r.scores[i])-int(ref.scores[i]));mismatch+=v!=0;maxdiff=std::max(maxdiff,v);}bool rankok=r.ranked==ref.ranked;auto m=metrics(d,c,r);double speed=r.t.total>0?ref.t.total/r.t.total:0;
  bench<<csv(o.label)<<','<<rep<<','<<impl<<','<<csv(gpu?device:"CPU sequential")<<','<<o.seed<<','<<o.records<<','<<c.pairs.size()<<','<<o.blocking<<','<<o.corruption<<','<<o.overlap<<','<<double(o.threshold)/SCALE<<','<<o.weights.name<<','<<o.weights.address<<','<<o.weights.zip<<','<<o.weights.dob<<','<<(gpu?o.threads:0)<<','<<(opt?o.batch:c.pairs.size())<<','<<(opt?o.streams:gpu?1:0)<<','<<(opt&&o.pinned)<<','<<(opt&&o.soa?"soa":"aos")<<','<<(opt&&o.shared)<<','<<r.t.setup<<','<<r.t.h2d<<','<<r.t.kernel<<','<<r.t.d2h<<','<<r.t.pipeline<<','<<r.t.rank<<','<<r.t.total<<','<<gen_ms+block_ms+r.t.total<<','<<speed<<','<<(r.t.total>0?1000*c.pairs.size()/r.t.total:0)<<','<<mismatch<<','<<rankok<<','<<maxdiff<<'\n';bench.flush();
  acc<<csv(o.label)<<','<<rep<<','<<impl<<','<<o.seed<<','<<o.records<<','<<c.pairs.size()<<','<<o.blocking<<','<<o.corruption<<','<<o.overlap<<','<<double(o.threshold)/SCALE<<','<<o.weights.name<<','<<o.weights.address<<','<<o.weights.zip<<','<<o.weights.dob<<','<<d.truth<<','<<c.truth<<','<<m.tp<<','<<m.fp<<','<<m.fn<<','<<m.tn_candidates<<','<<m.precision<<','<<m.recall<<','<<m.f1<<'\n';acc.flush();
  std::cout<<std::fixed<<std::setprecision(3)<<impl<<" repeat "<<rep<<" | total "<<r.t.total<<" ms | kernel "<<r.t.kernel<<" ms | speedup "<<speed<<"x | P/R/F1 "<<m.precision<<'/'<<m.recall<<'/'<<m.f1<<" | mismatches "<<mismatch<<" | ranking "<<(rankok?"PASS":"FAIL")<<'\n';
  if(mismatch||!rankok)throw std::runtime_error("CPU/GPU validation failed");};
 // Context warmup before any reported GPU timing. A small workload warms kernels and Thrust.
 if(o.mode!="cpu"){Options warm=o;warm.records=16;warm.batch=64;auto wd=generate(warm);auto wc=candidates(wd,"exhaustive");if(o.mode=="all"||o.mode=="baseline")gpu_match(wd,wc,warm,false);if(o.mode=="all"||o.mode=="optimized")gpu_match(wd,wc,warm,true);}
 for(int rep=1;rep<=o.repeats;++rep){auto ref=cpu_match(d,c,o);save(ref,ref,"cpu",rep);
  // Alternate execution order to reduce systematic warm-cache/order bias.
  auto go=[&](bool optimized){auto r=gpu_match(d,c,o,optimized);save(r,ref,optimized?"optimized":"baseline",rep);};
  if(o.mode=="all"){if(rep%2){go(false);go(true);}else{go(true);go(false);}}else if(o.mode=="baseline")go(false);else if(o.mode=="optimized")go(true);
  if(rep==1&&o.export_matches){auto lf=append(path/"ranked_links.csv","label,seed,rank,a_index,b_index,a_name,b_name,a_address,b_address,a_zip,b_zip,a_dob,b_dob,score,truth");
   size_t rank=0;for(auto i:ref.ranked){auto p=c.pairs[i];const auto& a=d.a[p.a];const auto& b=d.b[p.b];lf<<csv(o.label)<<','<<o.seed<<','<<++rank<<','<<p.a<<','<<p.b<<','<<csv(a.name)<<','<<csv(b.name)<<','<<csv(a.address)<<','<<csv(b.address)<<','<<a.zip<<','<<b.zip<<','<<a.dob<<','<<b.dob<<','<<double(ref.scores[i])/SCALE<<','<<(a.entity==b.entity)<<'\n';}}
  if(rep==1&&o.samples){auto sf=append(path/"matches.csv","label,seed,a_index,b_index,a_entity,b_entity,a_name,b_name,a_address,b_address,a_zip,b_zip,a_dob,b_dob,score,prediction,truth,category");
   // Retain up to ten examples per confusion category, not only high-scoring matches.
   int counts[4]={};for(size_t i=0;i<c.pairs.size();++i){auto p=c.pairs[i];auto& a=d.a[p.a];auto& b=d.b[p.b];bool truth=a.entity==b.entity,pred=ref.scores[i]>=o.threshold;int cat=truth?(pred?0:2):(pred?1:3);if(counts[cat]>=10)continue;++counts[cat];sf<<csv(o.label)<<','<<o.seed<<','<<p.a<<','<<p.b<<','<<a.entity<<','<<b.entity<<','<<csv(a.name)<<','<<csv(b.name)<<','<<csv(a.address)<<','<<csv(b.address)<<','<<a.zip<<','<<b.zip<<','<<a.dob<<','<<b.dob<<','<<double(ref.scores[i])/SCALE<<','<<pred<<','<<truth<<','<<(cat==0?"TP":cat==1?"FP":cat==2?"FN":"TN")<<'\n';}}
 }
 std::cout<<"VALIDATION PASS | CSV results: "<<o.out<<"\n";return 0;
 }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}}
