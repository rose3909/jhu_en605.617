#include "entity.hpp"
#include "similarity.hpp"
#include <stdexcept>
#include <iostream>
#include <algorithm>
#include <set>
void require(bool x,const char* why){if(!x)throw std::runtime_error(std::string("Test failure: ")+why);}
void self_test(bool gpu){
 require(similarity("kitten",6,"sitting",7)==5714,"known edit distance");
 require(similarity("abc",3,"abc",3)==10000,"identity");
 require(similarity("abc",3,"abd",3)==6667,"one substitution");
 require(similarity("",0,"",0)==0,"missing fields");
 require(similarity("abc",3,"a",1)==3333,"deletion");
 require(similarity("abc",3,"xyz",3)==0,"no overlap");
 require(score({10000,0,10000,0},Weights{})==5500,"weighted score");
 std::string long_a(63,'a'),long_b(63,'b');require(similarity(long_a.data(),63,long_b.data(),63)==0,"max address");
 Options o;o.records=39;o.seed=17;o.corruption=.5;o.overlap=.7;o.samples=false;o.batch=37;o.threads=64;
 auto d=generate(o);auto d2=generate(o);require(d.a[0].entity==d2.a[0].entity && std::string(d.b[0].name)==d2.b[0].name,"deterministic");
 auto e=candidates(d,"exhaustive"),u=candidates(d,"union");require(e.pairs.size()==39*39 && e.truth==d.truth,"exhaustive ground truth");
 std::set<uint64_t> keys;for(auto p:u.pairs)require(keys.insert(uint64_t(p.a)*39+p.b).second,"union dedup");require(u.truth<=d.truth,"blocking truth");
 auto cpu=cpu_match(d,e,o);auto m=metrics(d,e,cpu);require(m.tp+m.fn==d.truth && m.tp+m.fp==cpu.ranked.size(),"metric accounting");
 for(size_t j=1;j<cpu.ranked.size();++j){auto a=cpu.ranked[j-1],b=cpu.ranked[j];require(cpu.scores[a]>cpu.scores[b]||(cpu.scores[a]==cpu.scores[b]&&a<b),"ranking");}
 // Independent uncorrupted ground truth, including hard negatives.
 Options clean=o;clean.corruption=0;clean.threshold=10000;auto cd=generate(clean);auto cc=candidates(cd,"exhaustive");auto cr=cpu_match(cd,cc,clean);require(metrics(cd,cc,cr).tp==cd.truth,"exact duplicates");
 if(gpu){for(auto cfg:{0,1,2,3}){o.soa=cfg!=0;o.pinned=cfg!=1;o.shared=cfg!=2;o.streams=cfg==3?1:2;auto r=gpu_match(d,e,o,cfg!=0);require(r.scores==cpu.scores&&r.ranked==cpu.ranked,"CPU/GPU equality across modes");}
   o.soa=false;o.pinned=true;o.shared=true;auto r=gpu_match(d,u,o,true);auto ref=cpu_match(d,u,o);require(r.scores==ref.scores&&r.ranked==ref.ranked,"blocked AoS equality");
   Candidates empty;require(gpu_match(d,empty,o,true).scores.empty(),"empty candidates");}
 std::cout<<"SELF-TEST PASS ("<<(gpu?"CPU and CUDA":"CPU only")<<")\n";
}
