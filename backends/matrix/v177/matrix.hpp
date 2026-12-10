#pragma once
#include "../v176/matrix.hpp"
namespace manti::matrix177 {
using matrix176::I;using matrix176::Values;using matrix176::Shape;
struct Stats:matrix176::Stats{
    std::size_t active=0,support_mode=0,support_reads=0;
};
struct Support{
    std::array<std::uint16_t,512> indices{};
    std::size_t size=0,reads=0;
};
// A zero A column or zero B row contributes exactly zero to every output.
// Detection reads original data but never substitutes for full validation.
inline Support support(Shape s,const Values& a,const Values& b){
    Support z;
    for(std::size_t k=0;k<s.k;++k){
        bool left=false,right=false;
        for(std::size_t i=0;i<s.m;++i){++z.reads;if(a[i*s.k+k]!=0){left=true;break;}}
        if(!left)continue;
        for(std::size_t j=0;j<s.n;++j){++z.reads;if(b[k*s.n+j]!=0){right=true;break;}}
        if(right)z.indices[z.size++]=std::uint16_t(k);
    }
    return z;
}
inline Values multiply(Shape s,const Values& a,const Values& b,Stats& st,bool allow=true,bool adaptive=true){
    if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||a.size()!=s.m*s.k||b.size()!=s.k*s.n)
        throw std::invalid_argument("matrix shape");
    Stats z;z.active=s.k;
    const auto products=std::uint64_t(s.m)*s.k*s.n;
    if(adaptive&&products<=32768){
        // Direct small-shape control: validate once, no support or axis scan.
        matrix172::validate(s,a,b);
        z.rows=s.m;z.cols=s.n;z.products=products;
        auto c=matrix166::outer_unchecked({s.m,s.k,s.n},a,b,allow,z.isa);
        st=z;return c;
    }
    auto p=support(s,a,b);z.support_reads=p.reads;
    // Sparse support admission is an explicit heuristic, not an equality proof.
    if(p.size==s.k||(adaptive&&p.size*8>s.k*7)){
        z.support_mode=1;
        auto c=matrix176::multiply(s,a,b,z,allow,true);st=z;return c;
    }
    // Validate every original element, including mathematically discarded
    // slices, before using any result. Conservative original magnitude bounds.
    auto bounds=matrix176::validate(s,a,b);
    z.active=p.size;z.rows=s.m;z.cols=s.n;z.products=std::uint64_t(s.m)*p.size*s.n;
    if(!p.size){z.support_mode=2;Values c(s.m*s.n);st=z;return c;}
    if(p.size==1){
        z.support_mode=3;Values c(s.m*s.n);auto k=p.indices[0];
        for(std::size_t i=0;i<s.m;++i){
            I x=a[i*s.k+k];for(std::size_t j=0;j<s.n;++j)c[i*s.n+j]=x*b[std::size_t(k)*s.n+j];
        }
        st=z;return c;
    }
    z.support_mode=4;Shape sub{s.m,p.size,s.n};Values aa(sub.m*sub.k),bb(sub.k*sub.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<p.size;++k)aa[i*p.size+k]=a[i*s.k+p.indices[k]];
    for(std::size_t k=0;k<p.size;++k)std::copy_n(b.data()+std::size_t(p.indices[k])*s.n,s.n,bb.data()+k*s.n);
    auto c=matrix176::dense(sub,aa,bb,bounds,allow,z.isa);
    st=z;return c;
}
}
