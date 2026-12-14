#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <array>
#include <chrono>

constexpr int NAME_CAP=32, ADDR_CAP=64, SCALE=10000;
struct Record { char name[NAME_CAP]; char address[ADDR_CAP]; uint8_t nl, al; int zip, dob; uint32_t entity; };
struct Pair { uint32_t a,b; };
struct Weights { int name=40,address=30,zip=15,dob=15; };
struct Features { uint16_t name,address,zip,dob; };
struct Options {
  size_t records=500, batch=131072; int threads=128, streams=2, repeats=1;
  unsigned seed=42; double corruption=.25, overlap=.70; int threshold=8000;
  Weights weights; bool pinned=true, soa=true, shared=true, samples=true, export_matches=false;
  std::string mode="all", blocking="union", out="results", label="manual";
};
struct Dataset { std::vector<Record> a,b; uint64_t truth=0; };
struct Candidates { std::vector<Pair> pairs; uint64_t truth=0; };
struct Timing { double total=0, setup=0,h2d=0,kernel=0,d2h=0,rank=0,pipeline=0; };
struct Result { std::vector<uint16_t> scores; std::vector<uint32_t> ranked; Timing t; };
struct Metrics { uint64_t tp=0,fp=0,fn=0,tn_candidates=0; double precision=0,recall=0,f1=0; };
using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point a, Clock::time_point b=Clock::now()) { return std::chrono::duration<double,std::milli>(b-a).count(); }
Dataset generate(const Options&);
Candidates candidates(const Dataset&,const std::string&);
Result cpu_match(const Dataset&,const Candidates&,const Options&);
Result gpu_match(const Dataset&,const Candidates&,const Options&,bool optimized);
std::string gpu_info();
Metrics metrics(const Dataset&,const Candidates&,const Result&);
void self_test(bool gpu);
