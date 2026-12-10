#pragma once
#include "../v173/matrix.hpp"
#include <array>
namespace manti::matrix176 {
using matrix172::I;using matrix172::Values;using matrix172::Shape;
struct Axis{
    std::array<std::uint16_t,512> ids{},reps{};
    std::size_t size=0,checks=0,probes=0;
    bool exhausted=false;
};
inline Axis identity(std::size_t count){
    Axis a;a.size=count;for(std::size_t i=0;i<count;++i)a.ids[i]=a.reps[i]=std::uint16_t(i);return a;
}
template<class Read> Axis sampled_axis(std::size_t count,std::size_t width,Read read,bool force_collision=false){
    if(!count||count>512||!width||width>512)throw std::invalid_argument("axis domain");
    Axis out;
    std::array<std::uint16_t,1024> heads{};
    std::array<std::uint64_t,1024> keys{};
    std::array<std::uint16_t,512> next{};
    const std::size_t max_checks=8*count*width,max_probes=8*count+1024;
    auto fallback=[&](){auto a=identity(count);a.checks=out.checks;a.probes=out.probes;a.exhausted=true;return a;};
    for(std::size_t i=0;i<count;++i){
        std::uint64_t h=14695981039346656037ull;
        if(!force_collision)for(auto k:{std::size_t(0),width/3,width/2,width-1}){
            h^=std::uint64_t(read(i,k));h*=1099511628211ull;
        }
        std::size_t slot=std::size_t((h^(h>>32))&1023u);
        for(;;){
            if(out.probes==max_probes)return fallback();++out.probes;
            if(!heads[slot]||keys[slot]==h)break;
            slot=(slot+1)&1023u;
        }
        std::size_t id=out.size;
        for(auto link=heads[slot];link;link=next[link-1]){
            auto rep=out.reps[link-1];std::size_t k=0;
            for(;k<width;++k){
                if(out.checks==max_checks)return fallback();++out.checks;
                if(read(i,k)!=read(rep,k))break;
            }
            if(k==width){id=link-1;break;}
        }
        if(id==out.size){
            out.reps[id]=std::uint16_t(i);++out.size;
            keys[slot]=h;next[id]=heads[slot];heads[slot]=std::uint16_t(id+1);
        }
        out.ids[i]=std::uint16_t(id);
    }
    return out;
}
struct Stats{
    std::size_t rows=0,cols=0;std::uint64_t products=0;
    unsigned isa=0,mode=0;std::size_t checks=0,probes=0,exhausted=0;
};
struct Bounds{I a=0,b=0;};
inline Bounds validate(Shape s,const Values& a,const Values& b){
    if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||a.size()!=s.m*s.k||b.size()!=s.k*s.n)
        throw std::invalid_argument("matrix shape");
    auto max=[](const Values& v){I hi=0;for(auto x:v){if(x< -(I(1)<<20)||x>(I(1)<<20))throw std::range_error("matrix value");hi=std::max(hi,x<0?-x:x);}return hi;};
    return {max(a),max(b)};
}
// All callers already validated. Bounds from original matrices are
// conservative for representative subsets, with no signed overflow.
inline Values dense(Shape s,const Values& a,const Values& b,Bounds bounds,bool allow,unsigned& isa){
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if(allow&&matrix172::avx2_available()&&s.k>=2&&s.n>=8&&s.m*s.k*s.n>32768&&bounds.a<=32767&&bounds.b<=32767){
        const auto pairs=s.k/2,stride=2*s.n;const I bound=2*bounds.a*bounds.b;
        const auto budget=bound?std::min(pairs,std::size_t(INT32_MAX/bound)):pairs;
        if(!budget)throw std::logic_error("paired bound");
        matrix172::PairWords ap(s.m*pairs);matrix172::Narrow bp(pairs*stride);
        for(std::size_t i=0;i<s.m;++i)for(std::size_t p=0;p<pairs;++p)
            ap[i*pairs+p]=std::int32_t(a[i*s.k+2*p+1])*65536+std::uint16_t(a[i*s.k+2*p]);
        for(std::size_t p=0;p<pairs;++p)for(std::size_t j=0;j<s.n;++j){
            bp[p*stride+2*j]=std::int16_t(b[2*p*s.n+j]);bp[p*stride+2*j+1]=std::int16_t(b[(2*p+1)*s.n+j]);
        }
        Values c(s.m*s.n);
        if(budget==pairs&&s.m>=4&&s.n>=128){
            std::size_t i=0;
            for(;i+4<=s.m;i+=4)matrix172::paired_rows<4,true>(s,a,b,ap,bp,c,i,pairs);
            for(;i+2<=s.m;i+=2)matrix172::paired_rows<2,true>(s,a,b,ap,bp,c,i,pairs);
            for(;i<s.m;++i)matrix172::paired_rows<1,true>(s,a,b,ap,bp,c,i,pairs);
            isa=12;
        }else{
            if(budget==pairs)matrix172::paired_kernel<true,true>(s,a,b,ap,bp,c,budget);
            else matrix172::paired_kernel<true,false>(s,a,b,ap,bp,c,budget);
            isa=11;
        }
        return c;
    }
#endif
    return matrix166::outer_unchecked({s.m,s.k,s.n},a,b,allow,isa);
}
inline Values multiply(Shape s,const Values& a,const Values& b,Stats& st,bool allow=true,bool adaptive=true,bool force_collision=false){
    const Bounds bounds=matrix176::validate(s,a,b);
    Stats z{s.m,s.n,std::uint64_t(s.m)*s.k*s.n,0,0,0,0,0};
    if(adaptive&&z.products<=32768){auto c=dense(s,a,b,bounds,allow,z.isa);st=z;return c;}
    auto ar=sampled_axis(s.m,s.k,[&](auto i,auto k){return a[i*s.k+k];},force_collision);
    auto bc=sampled_axis(s.n,s.k,[&](auto j,auto k){return b[k*s.n+j];},force_collision);
    z.checks=ar.checks+bc.checks;z.probes=ar.probes+bc.probes;z.exhausted=std::size_t(ar.exhausted)+std::size_t(bc.exhausted);
    z.mode=1;
    const std::uint64_t reduced=std::uint64_t(ar.size)*s.k*bc.size;
    // Only exact representatives may be used. Admission is a performance
    // heuristic; a bypass or budget exhaustion never changes arithmetic.
    if(reduced==z.products||(adaptive&&reduced*8>z.products*7)){
        auto c=dense(s,a,b,bounds,allow,z.isa);st=z;return c;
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
    auto cc=dense(sub,*ap,*bp,bounds,allow,z.isa);Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i){
        const auto id=ar.ids[i],rep=ar.reps[id];auto dst=c.data()+i*s.n;
        if(rep!=i)std::copy_n(c.data()+std::size_t(rep)*s.n,s.n,dst);
        else if(bc.size==s.n)std::copy_n(cc.data()+std::size_t(id)*sub.n,s.n,dst);
        else for(std::size_t j=0;j<s.n;++j)dst[j]=cc[std::size_t(id)*sub.n+bc.ids[j]];
    }
    st=z;return c;
}
}
