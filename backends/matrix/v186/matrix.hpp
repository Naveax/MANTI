#pragma once
#include "../v185/matrix.hpp"
#include "../v184/matrix.hpp"
namespace manti::matrix186 {
using matrix183::I;using matrix183::Values;using matrix183::Shape;using matrix184::Stats;
inline Values multiply(Shape s,const Values& a,const Values& b,Stats& st,bool allow=true,bool adaptive=true,bool force_collision=false){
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
    auto metadata=matrix185::inspect(s,a,b);const auto& p=metadata.support;z.support_reads=p.reads;
    // Sparse support admission is an explicit heuristic, not an equality proof.
    if(p.size==s.k||(adaptive&&p.size*8>s.k*7)){
        z.support_mode=1;
        auto c=matrix183::compact_axis(s,a,b,metadata.bounds,z,allow,true,force_collision);st=z;return c;
    }
    // Validate every original element, including mathematically discarded
    // slices, before using any result. Conservative original magnitude bounds.
    auto bounds=metadata.bounds;
    z.active=p.size;z.rows=s.m;z.cols=s.n;z.products=std::uint64_t(s.m)*p.size*s.n;
    if(!p.size){z.support_mode=2;Values c(s.m*s.n);st=z;return c;}
    if(p.size==1){
        z.support_mode=3;Values c(s.m*s.n);auto k=p.indices[0];
        for(std::size_t i=0;i<s.m;++i){
            I x=a[i*s.k+k];for(std::size_t j=0;j<s.n;++j)c[i*s.n+j]=x*b[std::size_t(k)*s.n+j];
        }
        st=z;return c;
    }
    z.support_mode=4;
    auto c=matrix184::projected(s,a,b,p,bounds,z,allow,adaptive,force_collision);
    st=z;return c;
}
}
