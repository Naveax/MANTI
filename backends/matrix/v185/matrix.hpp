#pragma once
#include "../v183/matrix.hpp"
namespace manti::matrix185 {
using matrix183::I;using matrix183::Values;using matrix183::Shape;using matrix183::Stats;
// Exact metadata, computed with one row-major visit of each input element.
// Unsigned magnitude handles INT64_MIN without signed negation overflow.
struct Metadata { matrix176::Bounds bounds; matrix177::Support support; };
inline Metadata inspect(Shape s,const Values& a,const Values& b){
    if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||a.size()!=s.m*s.k||b.size()!=s.k*s.n)
        throw std::invalid_argument("matrix shape");
    std::array<std::uint64_t,512> left{};
    std::uint64_t ma=0,mb=0;
    auto magnitude=[](I x){auto u=std::uint64_t(x);return x<0?std::uint64_t(0)-u:u;};
    // Once a full nonzero support is known, remaining A rows need only bounds.
    bool complete=false;
    for(std::size_t i=0;i<s.m;++i){
        auto row=a.data()+i*s.k;
        if(complete){
            for(std::size_t q=0;q<s.k;++q)ma=std::max(ma,magnitude(row[q]));
        }else{
            bool all=true;
            for(std::size_t q=0;q<s.k;++q){
                auto x=magnitude(row[q]);ma=std::max(ma,x);left[q]|=x;all&=left[q]!=0;
            }
            complete=all;
        }
    }
    Metadata out;
    for(std::size_t q=0;q<s.k;++q){
        auto row=b.data()+q*s.n;std::uint64_t any=0;
        for(std::size_t j=0;j<s.n;++j){auto x=magnitude(row[j]);mb=std::max(mb,x);any|=x;}
        if((complete||left[q])&&any)out.support.indices[out.support.size++]=std::uint16_t(q);
    }
    if(ma>(1ull<<20)||mb>(1ull<<20))throw std::range_error("matrix value");
    out.bounds={I(ma),I(mb)};
    out.support.reads=a.size()+b.size();
    return out;
}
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
    auto metadata=inspect(s,a,b);const auto& p=metadata.support;z.support_reads=p.reads;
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
    z.support_mode=4;Shape sub{s.m,p.size,s.n};Values aa(sub.m*sub.k),bb(sub.k*sub.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<p.size;++k)aa[i*p.size+k]=a[i*s.k+p.indices[k]];
    for(std::size_t k=0;k<p.size;++k)std::copy_n(b.data()+std::size_t(p.indices[k])*s.n,s.n,bb.data()+k*s.n);
    // Original validation already covered every element, even discarded ones.
    // Stage accounting keeps pre-axis support products separate from actual
    // representative products. No duplicate compact validation is needed.
    matrix178::Stats q;
    auto c=matrix183::compact_axis(sub,aa,bb,bounds,q,allow,adaptive,force_collision);
    z.isa=q.isa;z.compact_mode=q.mode+1;z.compact_rows=q.rows;z.compact_cols=q.cols;
    z.compact_products=q.products;z.compact_checks=q.checks;z.compact_probes=q.probes;
    z.compact_exhausted=q.exhausted;z.compact_refinements=q.refinements;
    z.compact_full=q.full_axes;z.compact_hash=q.hash_reads;
    st=z;return c;
}
}
