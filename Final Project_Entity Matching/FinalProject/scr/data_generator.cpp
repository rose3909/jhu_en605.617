#include "entity.hpp"
#include <algorithm>
#include <cstring>
#include <random>
#include <unordered_map>
#include <stdexcept>
namespace {
const char* first[]={"jennifer","james","michael","maria","sarah","david","emily","daniel","olivia","jose","mina","alex","chris","sophia","samuel","grace","john","anna","robert","linda","kevin","julia","ryan","lucas"};
const char* last[]={"smith","johnson","lee","kim","brown","garcia","miller","davis","wilson","moore","clark","lewis","walker","hall","young","allen","king","wright","scott","green","park","choi","martin","lopez"};
const char* street[]={"main","oak","maple","pine","cedar","elm","lake","hill","park","sunset","spring","river","walnut","cherry","willow","adams"};
using RNG=std::mt19937;
unsigned pick(RNG& r,unsigned n){return r()%n;}
bool chance(RNG& r,double p){return std::generate_canonical<double,32>(r)<p;}
void put(char* dest,uint8_t& len,int cap,const std::string& s){std::memset(dest,0,cap);len=static_cast<uint8_t>(std::min<size_t>(s.size(),cap-1));std::memcpy(dest,s.data(),len);}
Record make(RNG& r,uint32_t id){Record x{}; std::string n=std::string(first[pick(r,24)])+" "+last[pick(r,24)];
  std::string a=std::to_string(1+pick(r,9999))+" "+street[pick(r,16)]+(pick(r,2)?" street":" avenue");
  put(x.name,x.nl,NAME_CAP,n);put(x.address,x.al,ADDR_CAP,a);x.zip=90000+pick(r,100);x.dob=(1950+pick(r,55))*10000+(1+pick(r,12))*100+1+pick(r,28);x.entity=id;return x;}
std::string alter(std::string s,RNG& r,bool address){if(s.empty())return s;switch(pick(r,5)){
  case 0:s.erase(pick(r,s.size()),1);break;
  case 1:s[pick(r,s.size())]=char('a'+pick(r,26));break;
  case 2:s.insert(pick(r,s.size()+1),1,char('a'+pick(r,26)));break;
  case 3:if(address){auto p=s.find(" street");if(p!=std::string::npos)s.replace(p,7," st");else if((p=s.find(" avenue"))!=std::string::npos)s.replace(p,7," ave");}else{auto p=s.find(' ');if(p>3&&p!=std::string::npos)s.erase(3,p-3);}break;
  default:if(s.size()>1){auto p=pick(r,s.size()-1);std::swap(s[p],s[p+1]);}break;
}return s;}
}
Dataset generate(const Options& o){RNG r(o.seed);Dataset d; d.a.reserve(o.records);d.b.reserve(o.records);
  for(size_t i=0;i<o.records;++i)d.a.push_back(make(r,uint32_t(i+1)));
  size_t common=size_t(o.records*o.overlap+.5);std::vector<uint32_t> ids(o.records);for(size_t i=0;i<ids.size();++i)ids[i]=i;std::shuffle(ids.begin(),ids.end(),r);
  for(size_t i=0;i<common;++i){Record x=d.a[ids[i]];
    if(chance(r,o.corruption))put(x.name,x.nl,NAME_CAP,alter(std::string(x.name,x.nl),r,false));
    if(chance(r,o.corruption))put(x.address,x.al,ADDR_CAP,alter(std::string(x.address,x.al),r,true));
    if(chance(r,o.corruption*.12))x.zip=chance(r,.5)?0:90000+pick(r,100);
    if(chance(r,o.corruption*.12))x.dob=chance(r,.5)?0:x.dob+10000;
    if(chance(r,o.corruption*.08))put(x.name,x.nl,NAME_CAP,"");
    if(chance(r,o.corruption*.08))put(x.address,x.al,ADDR_CAP,"");
    d.b.push_back(x);
  }
  for(size_t i=common;i<o.records;++i){Record x=make(r,uint32_t(o.records+i+1));
    // Hard negatives share name and ZIP, but not entity identity.
    if(i%4==0){const Record& a=d.a[pick(r,o.records)];put(x.name,x.nl,NAME_CAP,std::string(a.name,a.nl));x.zip=a.zip;}
    d.b.push_back(x);}
  std::shuffle(d.b.begin(),d.b.end(),r);d.truth=common;return d;
}
Candidates candidates(const Dataset& d,const std::string& mode){Candidates c;std::unordered_map<int,std::vector<uint32_t>> z,y;
  if(mode!="exhaustive")for(size_t j=0;j<d.b.size();++j){auto& b=d.b[j];if(b.zip)z[b.zip].push_back(j);if(b.dob)y[b.dob/10000].push_back(j);}
  std::vector<uint32_t> js;
  for(size_t i=0;i<d.a.size();++i){const auto& a=d.a[i];js.clear();
    if(mode=="exhaustive"){for(size_t j=0;j<d.b.size();++j)js.push_back(j);}else{
      auto add=[&](const auto& map,int key){auto it=map.find(key);if(key&&it!=map.end())js.insert(js.end(),it->second.begin(),it->second.end());};
      if(mode=="zip"||mode=="union")add(z,a.zip);
      if(mode=="year"||mode=="union")add(y,a.dob/10000);
      std::sort(js.begin(),js.end());js.erase(std::unique(js.begin(),js.end()),js.end());}
    for(auto j:js){if(c.pairs.size()>=50000000ULL)throw std::runtime_error("Candidate safety limit (50 million) exceeded; reduce records or use blocking");c.pairs.push_back({uint32_t(i),j});c.truth+=a.entity==d.b[j].entity;}
  }return c;
}
