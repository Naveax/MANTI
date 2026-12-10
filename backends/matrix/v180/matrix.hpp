#pragma once
#include "../v179/matrix.hpp"
#include <numeric>
namespace manti::matrix180 {
using matrix176::I;using matrix176::Values;using matrix176::Shape;
struct Stats:matrix179::Stats{
    std::size_t proportional_mode=0,screen_duplicates=0,primitive_groups=0,primitive_active=0,normalized=0,wide=0,primitive_checks=0,primitive_probes=0,primitive_hash_reads=0;
    I primitive_max=0;
};
inline std::size_t screen(Shape s,const Values& a){
    std::array<std::uint64_t,32> keys{};
    const auto count=std::min<std::size_t>(32,s.k);std::size_t duplicates=0;
    for(std::size_t i=0;i<count;++i){
        const auto k=i*s.k/count;
        std::array<I,4> v{a[k],a[(s.m/3)*s.k+k],a[(s.m/2)*s.k+k],a[(s.m-1)*s.k+k]};
        I g=0;for(auto x:v)g=std::gcd(g,x);
        if(g)for(auto x:v)if(x){if(x<0)g=-g;break;}
        std::uint64_t h=14695981039346656037ull;
        for(auto x:v){h^=std::uint64_t(g?x/g:0);h*=1099511628211ull;}
        duplicates+=std::find(keys.begin(),keys.begin()+i,h)!=keys.begin()+i;keys[i]=h;
    }
    return duplicates;
}
// Exact signed primitive column: A[:,k]=scale[k]*P[:,k].
// All original values have been validated before normalization.
// Use early gcd==1 termination, but scan for the first nonzero sign.
inline Values normalize(Shape s,const Values& a,std::array<I,512>& scales){
    Values p(a.size());
    for(std::size_t k=0;k<s.k;++k){
        I g=0,sign=1;
        for(std::size_t i=0;i<s.m;++i){
            I x=a[i*s.k+k];
            if(!g&&x)sign=x<0?-1:1;
            g=std::gcd(g,x);if(g==1)break;
        }
        scales[k]=g*sign;
        if(scales[k])for(std::size_t i=0;i<s.m;++i)p[i*s.k+k]=a[i*s.k+k]/scales[k];
    }
    return p;
}
// Wide aggregated entries can exceed int32, but not int64. Each partial
// dot is bounded by the absolute sum of the original terms (<=2^49).
inline Values wide_dot(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k){
        const I x=a[i*s.k+k];if(!x)continue;
        for(std::size_t j=0;j<s.n;++j)c[i*s.n+j]+=x*b[k*s.n+j];
    }
    return c;
}
inline Values multiply(Shape s,const Values& a,const Values& b,Stats& st,bool allow=true,bool adaptive=true,bool force_collision=false){
    // Validate before gcd/abs/division, even for rejected routes.
    matrix176::validate(s,a,b);
    Stats z;
    auto fallback=[&](){auto c=matrix179::multiply(s,a,b,z,allow,true);st=z;return c;};
    const auto products=std::uint64_t(s.m)*s.k*s.n;
    if(adaptive&&products<=32768)return fallback();
    z.screen_duplicates=screen(s,a);
    if(adaptive&&z.screen_duplicates*4<std::min<std::size_t>(32,s.k))return fallback();
    std::array<I,512> scales{};auto p=normalize(s,a,scales);
    for(std::size_t k=0;k<s.k;++k)z.normalized+=scales[k]!=1;
    auto groups=matrix178::refined_axis(s.k,s.m,[&](auto k,auto i){return p[i*s.k+k];},force_collision);
    z.proportional_mode=1;z.primitive_groups=groups.size;
    z.primitive_checks=groups.checks;z.primitive_probes=groups.probes;z.primitive_hash_reads=groups.hash_reads;
    if(groups.size==s.k||(adaptive&&groups.size*2>s.k))return fallback();
    Values bb(groups.size*s.n);
    for(std::size_t k=0;k<s.k;++k){
        if(!scales[k])continue;
        auto dst=bb.data()+std::size_t(groups.ids[k])*s.n;
        for(std::size_t j=0;j<s.n;++j)dst[j]+=scales[k]*b[k*s.n+j];
    }
    std::array<std::uint16_t,512> active{};I maximum=0,amax=0;
    for(std::size_t g=0;g<groups.size;++g){
        bool nz=false;
        for(std::size_t j=0;j<s.n;++j){I x=bb[g*s.n+j];nz|=x!=0;maximum=std::max(maximum,x<0?-x:x);}
        if(nz)active[z.primitive_active++]=std::uint16_t(g);
    }
    if(maximum>(I(1)<<49))throw std::logic_error("primitive aggregate bound");
    z.proportional_mode=2;z.primitive_max=maximum;z.rows=s.m;z.cols=s.n;z.active=z.primitive_active;
    z.products=std::uint64_t(s.m)*z.active*s.n;
    if(!z.active){Values c(s.m*s.n);st=z;return c;}
    Shape sub{s.m,z.active,s.n};Values aa(sub.m*sub.k),compact;
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<sub.k;++k){
        const I x=p[i*s.k+groups.reps[active[k]]];aa[i*sub.k+k]=x;amax=std::max(amax,x<0?-x:x);
    }
    const Values* bp=&bb;
    if(z.active!=groups.size){
        compact.resize(sub.k*s.n);
        for(std::size_t k=0;k<sub.k;++k)std::copy_n(bb.data()+std::size_t(active[k])*s.n,s.n,compact.data()+k*s.n);
        bp=&compact;
    }
    // matrix176::dense uses signed32 packed operands on its wide path.
    // Never send a larger aggregate through that interface.
    Values c;
    if(maximum>INT32_MAX){z.wide=1;c=wide_dot(sub,aa,*bp);}
    else c=matrix176::dense(sub,aa,*bp,{amax,maximum},allow,z.isa);
    st=z;return c;
}
}
