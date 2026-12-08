#pragma once
#include "../spatial_grid.hpp"
#include "../../v58/tests/fixtures.hpp"
namespace manti::cuda60::test {
inline auto cases(){
    auto all=cuda58::test::fixtures();
    all.push_back({{{-65,-1,0},{-64,-1,0},{-33,-1,0},{-32,-1,0},{-1,-1,0},{0,-1,0},{31,-1,0},{32,-1,0}},32});
    all.push_back({{{-cuda58::coordinate_limit,0,0},{-cuda58::coordinate_limit+1,0,0},{cuda58::coordinate_limit,0,0},{cuda58::coordinate_limit-1,0,0}},8});
    all.push_back({{{-1,-1,-1},{0,0,0},{31,31,31},{32,32,32},{-32,-32,-32},{-33,-33,-33}},32});
    return all;
}
inline void ck(bool ok){if(!ok)throw std::runtime_error("V60 spatial parity");}
inline std::vector<Point> lattice(unsigned n,I spacing){
    std::vector<Point> p(n);
    for(unsigned i=0;i<n;++i)p[i]={static_cast<I>(i%32)*spacing,static_cast<I>((i/32)%32)*spacing,static_cast<I>(i/1024)*spacing};
    return p;
}
}
