#pragma once
#include "../v182/matrix.hpp"
namespace manti::matrix183 {
using matrix176::I;using matrix176::Values;using matrix176::Shape;
struct Stats:matrix182::Stats{
    std::size_t compact_mode=0,compact_rows=0,compact_cols=0;
    std::uint64_t compact_products=0;
    std::size_t compact_checks=0,compact_probes=0,compact_exhausted=0,compact_refinements=0,compact_full=0,compact_hash=0;
};
// Internal only: original validated bounds are conservative after projection.
inline Values compact_axis(Shape s,const Values& a,const Values& b,matrix176::Bounds bounds,matrix178::Stats& st,bool allow,bool adaptive,bool force_collision){
    matrix178::Stats z=st;static_cast<matrix176::Stats&>(z)={s.m,s.n,std::uint64_t(s.m)*s.k*s.n,0,0,0,0,0};z.refinements=z.full_axes=z.hash_reads=0;
    if(adaptive&&z.products<=32768){auto c=matrix176::dense(s,a,b,bounds,allow,z.isa);st=z;return c;}
    auto ar=matrix178::refined_axis(s.m,s.k,[&](auto i,auto k){return a[i*s.k+k];},force_collision);
    auto bc=matrix178::refined_axis(s.n,s.k,[&](auto j,auto k){return b[k*s.n+j];},force_collision);
    z.checks=ar.checks+bc.checks;z.probes=ar.probes+bc.probes;z.exhausted=std::size_t(ar.exhausted)+std::size_t(bc.exhausted);
    z.mode=1;z.refinements=ar.refinements+bc.refinements;z.full_axes=std::size_t(ar.full)+std::size_t(bc.full);z.hash_reads=ar.hash_reads+bc.hash_reads;
    const std::uint64_t reduced=std::uint64_t(ar.size)*s.k*bc.size;
    // Only exact representatives may be used. Admission is a performance
    // heuristic; a bypass or budget exhaustion never changes arithmetic.
    if(reduced==z.products||(adaptive&&reduced*8>z.products*7)){
        auto c=matrix176::dense(s,a,b,bounds,allow,z.isa);st=z;return c;
    }
    z.mode=2;z.rows=ar.size;z.cols=bc.size;z.products=reduced;
    Shape sub{z.rows,s.k,z.cols};Values aa,bb;
    const Values* ap=&a;const Values* bp=&b;
    if(ar.size!=s.m){
        aa.resize(sub.m*s.k);for(std::size_t i=0;i<sub.m;++i)std::copy_n(a.data()+ar.reps[i]*s.k,s.k,aa.data()+i*s.k);ap=&aa;
    }
    if(bc.size!=s.n){
        bb.resize(s.k*sub.n);for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<sub.n;++j)bb[k*sub.n+j]=b[k*s.n+bc.reps[j]];bp=&bb;
    }
    auto cc=matrix176::dense(sub,*ap,*bp,bounds,allow,z.isa);Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i){
        const auto id=ar.ids[i],rep=ar.reps[id];auto dst=c.data()+i*s.n;
        if(rep!=i)std::copy_n(c.data()+std::size_t(rep)*s.n,s.n,dst);
        else if(bc.size==s.n)std::copy_n(cc.data()+std::size_t(id)*sub.n,s.n,dst);
        else for(std::size_t j=0;j<s.n;++j)dst[j]=cc[std::size_t(id)*sub.n+bc.ids[j]];
    }
    st=z;return c;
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
    z.support_mode=4;Shape sub{s.m,p.size,s.n};Values aa(sub.m*sub.k),bb(sub.k*sub.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<p.size;++k)aa[i*p.size+k]=a[i*s.k+p.indices[k]];
    for(std::size_t k=0;k<p.size;++k)std::copy_n(b.data()+std::size_t(p.indices[k])*s.n,s.n,bb.data()+k*s.n);
    // Original validation already covered every element, even discarded ones.
    // Stage accounting keeps pre-axis support products separate from actual
    // representative products. No duplicate compact validation is needed.
    matrix178::Stats q;
    auto c=compact_axis(sub,aa,bb,bounds,q,allow,adaptive,force_collision);
    z.isa=q.isa;z.compact_mode=q.mode+1;z.compact_rows=q.rows;z.compact_cols=q.cols;
    z.compact_products=q.products;z.compact_checks=q.checks;z.compact_probes=q.probes;
    z.compact_exhausted=q.exhausted;z.compact_refinements=q.refinements;
    z.compact_full=q.full_axes;z.compact_hash=q.hash_reads;
    st=z;return c;
}
}
