#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <limits>
namespace manti::dag87 {
struct Limits {unsigned warp=32,max_threads=1024;std::size_t max_grid=2147483647;};
inline bool legal(unsigned block,const Limits& l,std::size_t n) noexcept {
 return l.warp&&block&&block%l.warp==0&&block<=l.max_threads&&n&&((n-1)/block+1)<=l.max_grid;
}
// Zero requests runtime occupancy guidance; no architecture performance claim.
inline unsigned select(unsigned requested,unsigned occupancy,const Limits& l,std::size_t capacity){
 if(requested){if(!legal(requested,l,capacity))throw std::range_error("requested block dimensions");return requested;}
 if(l.warp&&occupancy>=l.warp){
  auto b=std::min(occupancy,l.max_threads);b-=b%l.warp;
  if(legal(b,l,capacity))return b;
 }
 if(legal(128,l,capacity))return 128;
 if(l.warp){auto b=l.max_threads-l.max_threads%l.warp;if(legal(b,l,capacity))return b;}
 throw std::range_error("no legal launch dimensions");
}
}
