#pragma once
#include "../v180/matrix.hpp"
namespace manti::matrix181 {
using matrix176::I;using matrix176::Values;using matrix176::Shape;
struct Stats:matrix180::Stats{
    std::size_t rank_mode=0,rank=0,verified=0,fractional_rows=0;
    std::uint64_t basis_products=0,reconstruct_products=0,determinant=0;
};
#if defined(__SIZEOF_INT128__)
using W=__int128;
struct Factor{
    std::size_t rank=0,u=0,v=0,verified=0;
    I det=1;
    std::array<I,512> alpha{},beta{};
    bool rejected=false;
};
// Caller validated every original entry. Products in the determinant
// are <=2^40, determinant/coefficient <=2^41, verification intermediates
// <=2^62. No gcd or floating-point rank estimate.
inline Factor factor(Shape s,const Values& a){
    Factor f;std::size_t pivot=0,q=0;bool nonzero=false;
    for(std::size_t i=0;i<s.m&&!nonzero;++i)for(std::size_t k=0;k<s.k;++k)
        if(a[i*s.k+k]){f.u=i;pivot=k;nonzero=true;break;}
    if(!nonzero)return f;
    f.rank=1;const auto* u=a.data()+f.u*s.k;f.det=u[pivot];
    for(std::size_t i=f.u+1;i<s.m&&f.rank==1;++i){
        const auto* row=a.data()+i*s.k;
        for(std::size_t k=0;k<s.k;++k){
            ++f.verified;const I d=u[pivot]*row[k]-u[k]*row[pivot];
            if(d){f.rank=2;f.v=i;q=k;f.det=d;break;}
        }
    }
    const auto* v=a.data()+f.v*s.k;
    for(std::size_t i=0;i<s.m;++i){
        const auto* row=a.data()+i*s.k;
        I x=row[pivot],y=0;
        if(f.rank==2){x=row[pivot]*v[q]-row[q]*v[pivot];y=u[pivot]*row[q]-u[q]*row[pivot];}
        for(std::size_t k=0;k<s.k;++k){
            ++f.verified;
            const I lhs=f.det*row[k],rhs=x*u[k]+(f.rank==2?y*v[k]:0);
            if(lhs!=rhs){f.rejected=true;return f;}
        }
        f.alpha[i]=x;f.beta[i]=y;
    }
    return f;
}
#endif
inline Values multiply(Shape s,const Values& a,const Values& b,Stats& st,bool allow=true,bool adaptive=true){
    // Validate shape before evaluating product counts or indexing.
    if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||a.size()!=s.m*s.k||b.size()!=s.k*s.n)
        throw std::invalid_argument("matrix shape");
    Stats z;
    auto fallback=[&](){auto c=matrix178::multiply(s,a,b,z,allow,true);st=z;return c;};
    if(adaptive&&(s.m*s.k*s.n<=32768||s.m<=2||s.k<=2))return fallback();
#if defined(__SIZEOF_INT128__)
    const auto bounds=matrix176::validate(s,a,b);
    auto f=factor(s,a);z.verified=f.verified;
    if(f.rejected){z.rank_mode=1;return fallback();}
    z.rank=f.rank;z.rank_mode=2+f.rank;z.rows=s.m;z.cols=s.n;z.active=f.rank;
    z.determinant=f.rank?std::uint64_t(f.det<0?-f.det:f.det):0;
    z.basis_products=std::uint64_t(f.rank)*s.k*s.n;
    z.reconstruct_products=std::uint64_t(f.rank)*s.m*s.n;
    z.products=z.basis_products+z.reconstruct_products;
    if(!f.rank){Values c(s.m*s.n);st=z;return c;}
    Shape sub{f.rank,s.k,s.n};Values aa(sub.m*sub.k);
    std::copy_n(a.data()+f.u*s.k,s.k,aa.data());
    if(f.rank==2)std::copy_n(a.data()+f.v*s.k,s.k,aa.data()+s.k);
    const auto basis=matrix176::dense(sub,aa,b,bounds,allow,z.isa);
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i){
        I x=f.alpha[i],y=f.beta[i],den=f.det;
        if(x%den==0&&y%den==0){x/=den;y/=den;den=1;}
        else ++z.fractional_rows;
        for(std::size_t j=0;j<s.n;++j){
            // Each basis dot <=2^49, signed128 numerator <=2^91.
            // The certificate proves exact division and output <=2^49.
            W w=W(x)*basis[j]+(f.rank==2?W(y)*basis[s.n+j]:0);
            if(den!=1){
                if(w%den)throw std::logic_error("rank nonintegral");
                w/=den;
            }
            if(w<-(W(1)<<49)||w>(W(1)<<49))throw std::logic_error("rank output bound");
            c[i*s.n+j]=I(w);
        }
    }
    st=z;return c;
#else
    return fallback();
#endif
}
}
