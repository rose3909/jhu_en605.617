#pragma once
#include "entity.hpp"
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
HD inline int min3(int a,int b,int c){ int x=a<b?a:b; return x<c?x:c; }
// Exact Levenshtein, rolling row. Lengths are bounded by the record schema.
// Missing fields are zero evidence (even when both are missing).
HD inline uint16_t similarity(const char* a,int n,const char* b,int m){
  if(!n || !m) return 0;
  if(n==m){ bool same=true; for(int i=0;i<n;++i) if(a[i]!=b[i]) {same=false;break;} if(same) return SCALE; }
  uint8_t row[ADDR_CAP+1]; for(int j=0;j<=m;++j) row[j]=static_cast<uint8_t>(j);
  for(int i=1;i<=n;++i){ int diag=row[0]; row[0]=static_cast<uint8_t>(i);
    for(int j=1;j<=m;++j){int old=row[j]; row[j]=static_cast<uint8_t>(min3(old+1,row[j-1]+1,diag+(a[i-1]!=b[j-1])));diag=old;}}
  int maxlen=n>m?n:m;
  return static_cast<uint16_t>((SCALE*(maxlen-row[m])+maxlen/2)/maxlen);
}
HD inline Features features(const Record& a,const Record& b){
  return {similarity(a.name,a.nl,b.name,b.nl),similarity(a.address,a.al,b.address,b.al),
    static_cast<uint16_t>(a.zip && a.zip==b.zip?SCALE:0),static_cast<uint16_t>(a.dob && a.dob==b.dob?SCALE:0)};
}
HD inline uint16_t score(Features f,Weights w){return static_cast<uint16_t>((f.name*w.name+f.address*w.address+f.zip*w.zip+f.dob*w.dob+50)/100);}
#undef HD
