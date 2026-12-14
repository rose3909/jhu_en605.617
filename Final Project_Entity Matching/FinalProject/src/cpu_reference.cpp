#include "entity.hpp"
#include "similarity.hpp"
#include <algorithm>
Result cpu_match(const Dataset& d,const Candidates& c,const Options& o){Result r;auto start=Clock::now();r.scores.resize(c.pairs.size());auto k=Clock::now();
  for(size_t i=0;i<c.pairs.size();++i){auto p=c.pairs[i];r.scores[i]=score(features(d.a[p.a],d.b[p.b]),o.weights);}r.t.kernel=ms(k);
  auto rank=Clock::now();for(size_t i=0;i<r.scores.size();++i)if(r.scores[i]>=o.threshold)r.ranked.push_back(i);
  std::sort(r.ranked.begin(),r.ranked.end(),[&](uint32_t a,uint32_t b){return r.scores[a]!=r.scores[b]?r.scores[a]>r.scores[b]:a<b;});r.t.rank=ms(rank);r.t.total=ms(start);r.t.pipeline=r.t.kernel;return r;}
Metrics metrics(const Dataset& d,const Candidates& c,const Result& r){Metrics m;for(auto i:r.ranked){auto p=c.pairs[i];if(d.a[p.a].entity==d.b[p.b].entity)++m.tp;else ++m.fp;}m.fn=d.truth-m.tp;m.tn_candidates=c.pairs.size()-c.truth-m.fp;
  m.precision=m.tp+m.fp?double(m.tp)/(m.tp+m.fp):0;m.recall=d.truth?double(m.tp)/d.truth:0;m.f1=m.precision+m.recall?2*m.precision*m.recall/(m.precision+m.recall):0;return m;}
