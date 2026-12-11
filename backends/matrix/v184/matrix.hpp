#pragma once
#include "../v183/matrix.hpp"
namespace manti::matrix184 {
using matrix183::I;using matrix183::Values;using matrix183::Shape;
struct Stats:matrix183::Stats{
    std::size_t packed_a=0,packed_b=0;
};
// Compare only active coordinates in the original, validated inputs. Pack
// each selected element exactly once, after representative admission.
inline Values projected(Shape s,const Values& a,const Values& b,const matrix177::Support& p,
                        matrix176::Bounds bounds,Stats& z,bool allow,bool adaptive,bool collision){
    const auto k=p.size;
    const std::uint64_t full=std::uint64_t(s.m)*k*s.n;
    auto ar=matrix176::identity(s.m),bc=matrix176::identity(s.n);
    z.compact_mode=1;
    if(!adaptive||full>32768){
        auto x=matrix178::refined_axis(s.m,k,[&](auto i,auto q){return a[i*s.k+p.indices[q]];},collision);
        auto y=matrix178::refined_axis(s.n,k,[&](auto j,auto q){return b[std::size_t(p.indices[q])*s.n+j];},collision);
        z.compact_checks=x.checks+y.checks;z.compact_probes=x.probes+y.probes;
        z.compact_exhausted=std::size_t(x.exhausted)+std::size_t(y.exhausted);
        z.compact_refinements=x.refinements+y.refinements;
        z.compact_full=std::size_t(x.full)+std::size_t(y.full);z.compact_hash=x.hash_reads+y.hash_reads;
        const auto reduced=std::uint64_t(x.size)*k*y.size;
        z.compact_mode=2;
        if(reduced<full&&(!adaptive||reduced*8<=full*7)){
            // Copy the exact maps, including identity fallback on exhausted axes.
            ar.size=x.size;ar.ids=x.ids;ar.reps=x.reps;
            bc.size=y.size;bc.ids=y.ids;bc.reps=y.reps;
            z.compact_mode=3;
        }
    }
    Shape sub{ar.size,k,bc.size};
    z.compact_rows=sub.m;z.compact_cols=sub.n;
    z.compact_products=std::uint64_t(sub.m)*sub.k*sub.n;
    Values aa(sub.m*k),bb(k*sub.n);
    for(std::size_t i=0;i<sub.m;++i){
        const auto src=a.data()+std::size_t(ar.reps[i])*s.k;
        for(std::size_t q=0;q<k;++q)aa[i*k+q]=src[p.indices[q]];
    }
    for(std::size_t q=0;q<k;++q){
        const auto src=b.data()+std::size_t(p.indices[q])*s.n;
        if(sub.n==s.n)std::copy_n(src,s.n,bb.data()+q*sub.n);
        else for(std::size_t j=0;j<sub.n;++j)bb[q*sub.n+j]=src[bc.reps[j]];
    }
    z.packed_a=aa.size();z.packed_b=bb.size();
    auto cc=matrix176::dense(sub,aa,bb,bounds,allow,z.isa);
    if(z.compact_mode!=3)return cc;
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i){
        const auto id=ar.ids[i],rep=ar.reps[id];auto dst=c.data()+i*s.n;
        if(rep!=i)std::copy_n(c.data()+std::size_t(rep)*s.n,s.n,dst);
        else if(sub.n==s.n)std::copy_n(cc.data()+std::size_t(id)*sub.n,s.n,dst);
        else for(std::size_t j=0;j<s.n;++j)dst[j]=cc[std::size_t(id)*sub.n+bc.ids[j]];
    }
    return c;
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
    auto p=matrix177::support(s,a,b);z.support_reads=p.reads;
    // Sparse support admission is an explicit heuristic, not an equality proof.
    if(p.size==s.k||(adaptive&&p.size*8>s.k*7)){
        z.support_mode=1;
        auto c=matrix178::axis_multiply(s,a,b,z,allow,true);st=z;return c;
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
    z.support_mode=4;
    auto c=projected(s,a,b,p,bounds,z,allow,adaptive,force_collision);
    st=z;return c;
}
}
