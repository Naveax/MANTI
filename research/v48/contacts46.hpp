#pragma once
#include <gmpxx.h>
#include <vector>
#include <array>
#include <algorithm>
#include <numeric>
#include <unordered_map>
#include <stdexcept>
#include <limits>
#include <cstdint>
#include <functional>
namespace contact46 {
using Q=mpq_class; using Z=mpz_class; using S=size_t; using V=std::vector<Q>;
enum class Mode {Brute,SweepX,SweepY,SweepZ,Grid};
struct Stats{uint64_t candidates=0,contacts=0; bool fallback=false;};
struct Result{V force; std::vector<std::pair<S,S>> pairs; Stats stats;};
using Key=std::array<long,3>;
struct Hash{S operator()(const Key& k)const noexcept {S h=0;for(auto v:k)h^=std::hash<long>{}(v)+S(0x9e3779b97f4a7c15ULL)+(h<<6)+(h>>2);return h;}};
inline Q canonical(Q q){if(!mpz_sgn(mpq_denref(q.get_mpq_t())))throw std::domain_error("zero denominator");q.canonicalize();return q;}
inline Result run(V p,Q radius,Q stiffness,Mode mode=Mode::SweepX,unsigned factor=1,bool record=false){
 if(p.size()%3||!factor||factor>1024||mode<Mode::Brute||mode>Mode::Grid)throw std::invalid_argument("contact configuration");
 radius=canonical(radius);stiffness=canonical(stiffness);if(radius<=0||stiffness<0)throw std::domain_error("radius/stiffness");for(auto&x:p)x=canonical(x);
 S n=p.size()/3;Result r;r.force.resize(p.size());Q r2=radius*radius;
 auto pair=[&](S i,S j){++r.stats.candidates;std::array<Q,3>d;Q d2=0;for(S k=0;k<3;k++){d[k]=p[3*i+k]-p[3*j+k];if(d[k]>=radius||d[k]<=-radius)return;d2+=d[k]*d[k];if(d2>=r2)return;}++r.stats.contacts;if(record)r.pairs.emplace_back(std::min(i,j),std::max(i,j));Q f=stiffness*(r2-d2);for(S k=0;k<3;k++){Q a=f*d[k];r.force[3*i+k]+=a;r.force[3*j+k]-=a;}};
 if(mode==Mode::Grid){Q cell=radius*factor;std::vector<Key> keys(n);bool ok=true;for(S i=0;i<n&&ok;i++)for(S k=0;k<3;k++){Q q=p[3*i+k]/cell;Z v;mpz_fdiv_q(v.get_mpz_t(),mpq_numref(q.get_mpq_t()),mpq_denref(q.get_mpq_t()));if(!v.fits_slong_p()||v==std::numeric_limits<long>::min()||v==std::numeric_limits<long>::max()){ok=false;break;}keys[i][k]=v.get_si();}
 if(ok){std::unordered_map<Key,std::vector<S>,Hash> cells;cells.reserve(n);for(S i=0;i<n;i++)cells[keys[i]].push_back(i);for(S i=0;i<n;i++)for(long x=-1;x<=1;x++)for(long y=-1;y<=1;y++)for(long z=-1;z<=1;z++){Key k={keys[i][0]+x,keys[i][1]+y,keys[i][2]+z};auto it=cells.find(k);if(it!=cells.end())for(S j:it->second)if(j>i)pair(i,j);}}
 else{r.stats.fallback=true;mode=Mode::SweepX;}}
 if(mode==Mode::Brute){for(S i=0;i<n;i++)for(S j=i+1;j<n;j++)pair(i,j);}
 else if(mode!=Mode::Grid){S axis=static_cast<S>(mode)-1;std::vector<S> order(n);std::iota(order.begin(),order.end(),0);std::sort(order.begin(),order.end(),[&](S i,S j){return p[3*i+axis]<p[3*j+axis];});for(S a=0;a<n;a++){S i=order[a];Q end=p[3*i+axis]+radius;for(S b=a+1;b<n&&p[3*order[b]+axis]<end;b++)pair(i,order[b]);}}
 if(record)std::sort(r.pairs.begin(),r.pairs.end());return r;
}
}
