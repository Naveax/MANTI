#include "manti/manti.hpp"
#include <random>
#include <stdexcept>
#include <iostream>
int main(){
    std::mt19937_64 rng(521);
    unsigned frames=0;
    for(unsigned mode:{1u,2u,3u})for(unsigned threads:{1u,4u})for(unsigned threshold:{0u,50u,101u}){
        manti::Config c{threads,1,threshold,8,false}, d=c;d.use_avx2=(mode&1)!=0;d.use_avx512=(mode&2)!=0;
        manti::NativeContact scalar(1,32,manti::Rational(3,5),c), simd(1,32,manti::Rational(3,5),d);
        std::vector<manti::Point> p(96);
        for(auto& a:p)for(auto& x:a)x=static_cast<std::int64_t>(rng()%65)-32;
        scalar.reset(p);simd.reset(p);
        if(scalar.native_force()!=simd.native_force())throw std::runtime_error("reset");
        for(unsigned f=0;f<48;++f){
            std::vector<manti::NativeEdit> edits;
            for(unsigned i=0;i<(f%3==0?96u:f%3==1?1u:24u);++i){
                for(auto& x:p[i])x+=static_cast<std::int64_t>(rng()%9)-4;
                edits.push_back({i,p[i]});
            }
            auto a=scalar.update(edits), b=simd.update(edits);
            if(a.candidates!=b.candidates||a.contacts!=b.contacts||a.moved!=b.moved||a.rebuilt!=b.rebuilt||
               scalar.native_force()!=simd.native_force()||scalar.native_positions()!=simd.native_positions())
                throw std::runtime_error("integration mismatch");
            ++frames;
        }
    }
    std::cout<<"frames="<<frames<<"\n";
}
