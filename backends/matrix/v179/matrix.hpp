#pragma once
#include "../v178/matrix.hpp"
namespace manti::matrix179 {
using matrix176::I;using matrix176::Values;using matrix176::Shape;
struct Stats:matrix178::Stats{
    std::size_t group_mode=0,sample_duplicates=0,groups=0,active_groups=0,group_checks=0,group_probes=0,group_hash_reads=0;
    I aggregate_max=0;
};
// Bounded, deterministic sampling is only an admission hint.
// Distinct sample keys need not imply distinct full columns.
inline std::size_t sample_duplicates(Shape s,const Values& a){
    std::array<std::uint64_t,32> keys{};
    const auto count=std::min<std::size_t>(32,s.k);std::size_t duplicates=0;
    for(std::size_t i=0;i<count;++i){
        const auto k=i*s.k/count;std::uint64_t h=14695981039346656037ull;
        for(auto j:{std::size_t(0),s.m/3,s.m/2,s.m-1}){
            h^=std::uint64_t(a[j*s.k+k]);h*=1099511628211ull;
        }
        duplicates+=std::find(keys.begin(),keys.begin()+i,h)!=keys.begin()+i;keys[i]=h;
    }
    return duplicates;
}
inline Values multiply(Shape s,const Values& a,const Values& b,Stats& st,bool allow=true,bool adaptive=true,bool force_collision=false){
    if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||a.size()!=s.m*s.k||b.size()!=s.k*s.n)
        throw std::invalid_argument("matrix shape");
    Stats z;
    auto fallback=[&](){auto c=matrix178::multiply(s,a,b,z,allow,true);st=z;return c;};
    const auto products=std::uint64_t(s.m)*s.k*s.n;
    if(adaptive&&products<=32768)return fallback();
    z.sample_duplicates=sample_duplicates(s,a);
    if(adaptive&&z.sample_duplicates*4<std::min<std::size_t>(32,s.k))return fallback();
    auto g=matrix178::refined_axis(s.k,s.m,[&](auto k,auto i){return a[i*s.k+k];},force_collision);
    z.group_mode=1;z.groups=g.size;z.group_checks=g.checks;z.group_probes=g.probes;z.group_hash_reads=g.hash_reads;
    if(g.size==s.k||(adaptive&&g.size*2>s.k))return fallback();
    // All original entries validated, including columns that cancel.
    const auto bounds=matrix176::validate(s,a,b);
    // Each aggregated B element is a sum of at most 512 terms of
    // magnitude <=2^20: <=2^29, safely inside signed32.
    Values bb(g.size*s.n);
    for(std::size_t k=0;k<s.k;++k){
        auto dst=bb.data()+std::size_t(g.ids[k])*s.n;
        for(std::size_t j=0;j<s.n;++j)dst[j]+=b[k*s.n+j];
    }
    std::array<std::uint16_t,512> active{};
    I maximum=0;
    for(std::size_t i=0;i<g.size;++i){
        bool nonzero=false;
        for(std::size_t j=0;j<s.n;++j){
            I x=bb[i*s.n+j];nonzero|=x!=0;maximum=std::max(maximum,x<0?-x:x);
        }
        if(nonzero)active[z.active_groups++]=std::uint16_t(i);
    }
    if(maximum>(I(1)<<29))throw std::logic_error("aggregate bound");
    z.group_mode=2;z.aggregate_max=maximum;z.rows=s.m;z.cols=s.n;z.active=z.active_groups;
    z.products=std::uint64_t(s.m)*z.active_groups*s.n;
    // Each grouped term equals a sum of original terms. For every partial
    // sum and SIMD lane, sum of absolute original products <=512*2^40=2^49.
    // The wide kernel uses signed32 multiplication with signed64 accumulation.
    if(!z.active_groups){Values c(s.m*s.n);st=z;return c;}
    Shape sub{s.m,z.active_groups,s.n};Values aa(sub.m*sub.k),compact;
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<sub.k;++k)aa[i*sub.k+k]=a[i*s.k+g.reps[active[k]]];
    const Values* bp=&bb;
    if(z.active_groups!=g.size){
        compact.resize(sub.k*s.n);
        for(std::size_t k=0;k<sub.k;++k)std::copy_n(bb.data()+std::size_t(active[k])*s.n,s.n,compact.data()+k*s.n);
        bp=&compact;
    }
    auto c=matrix176::dense(sub,aa,*bp,{bounds.a,maximum},allow,z.isa);
    st=z;return c;
}
}
