#pragma once
#include "../v172/matrix.hpp"
#include <unordered_map>
namespace manti::matrix174 {
using manti::matrix172::I;using manti::matrix172::Values;using manti::matrix172::Shape;
struct Axis{std::vector<std::size_t> ids,reps;};
template<class Read> Axis unique_axis(std::size_t count,std::size_t width,Read read,bool force_collision=false){
    Axis out;out.ids.reserve(count);out.reps.reserve(count);
    std::unordered_multimap<std::uint64_t,std::size_t> index;index.reserve(count);
    for(std::size_t i=0;i<count;++i){
        std::uint64_t h=14695981039346656037ull;
        if(!force_collision)for(std::size_t k=0;k<width;++k){h^=std::uint64_t(read(i,k));h*=1099511628211ull;}
        auto range=index.equal_range(h);std::size_t id=out.reps.size();
        for(auto it=range.first;it!=range.second;++it){
            auto rep=out.reps[it->second];std::size_t k=0;
            for(;k<width && read(i,k)==read(rep,k);++k){}
            if(k==width){id=it->second;break;}
        }
        if(id==out.reps.size()){out.reps.push_back(i);index.emplace(h,id);}
        out.ids.push_back(id);
    }
    return out;
}
struct Stats{std::size_t rows=0,cols=0;std::uint64_t products=0;unsigned isa=0;};
inline Values multiply(Shape s,const Values& a,const Values& b,Stats& st,bool allow_avx2=true,bool force_collision=false){
    manti::matrix172::validate(s,a,b);
    auto ar=unique_axis(s.m,s.k,[&](auto i,auto k){return a[i*s.k+k];},force_collision);
    auto bc=unique_axis(s.n,s.k,[&](auto j,auto k){return b[k*s.n+j];},force_collision);
    Stats next{ar.reps.size(),bc.reps.size(),std::uint64_t(ar.reps.size())*s.k*bc.reps.size(),0};
    if(next.rows==s.m&&next.cols==s.n){
        auto c=manti::matrix172::paired_unchecked(s,a,b,allow_avx2,true,next.isa);st=next;return c;
    }
    Shape reduced{next.rows,s.k,next.cols};
    Values aa(reduced.m*s.k),bb(s.k*reduced.n);
    for(std::size_t i=0;i<reduced.m;++i)
        std::copy_n(a.data()+ar.reps[i]*s.k,s.k,aa.data()+i*s.k);
    for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<reduced.n;++j)
        bb[k*reduced.n+j]=b[k*s.n+bc.reps[j]];
    auto cc=manti::matrix172::paired_unchecked(reduced,aa,bb,allow_avx2,true,next.isa);
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j)
        c[i*s.n+j]=cc[ar.ids[i]*reduced.n+bc.ids[j]];
    st=next;return c;
}
}
