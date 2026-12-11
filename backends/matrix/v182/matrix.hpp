#pragma once
#include "../v181/matrix.hpp"
namespace manti::matrix182 {
using matrix176::I;using matrix176::Values;using matrix176::Shape;
struct Stats:matrix181::Stats{
    std::size_t early_reject=0,minor_tests=0,fast_rows=0,wide_rows=0,integer_rows=0,normalized_basis=0;
};
#if defined(__SIZEOF_INT128__)
using W=__int128;
inline I magnitude(I x){return x<0?-x:x;}
// A nonzero 3x3 minor proves rank >=3. Zero minors are only hints.
// Validate each sampled input before multiplication, then fallback
// still validates all original entries (including unsampled ones).
inline bool reject_minor(Shape s,const Values& a,Stats& z){
    if(s.m<3||s.k<3)return false;
    std::array<std::array<std::size_t,3>,2> rows{{{0,1,2},{0,s.m/2,s.m-1}}};
    std::array<std::array<std::size_t,3>,2> cols{{{0,1,2},{0,s.k/2,s.k-1}}};
    for(auto rr:rows)for(auto cc:cols){
        I v[3][3];
        for(unsigned i=0;i<3;++i)for(unsigned j=0;j<3;++j){
            I x=a[rr[i]*s.k+cc[j]];
            if(x<-(I(1)<<20)||x>(I(1)<<20))throw std::range_error("matrix value");
            v[i][j]=x;
        }
        ++z.minor_tests;
        W d=W(v[0][0])*(W(v[1][1])*v[2][2]-W(v[1][2])*v[2][1])
           -W(v[0][1])*(W(v[1][0])*v[2][2]-W(v[1][2])*v[2][0])
           +W(v[0][2])*(W(v[1][0])*v[2][1]-W(v[1][1])*v[2][0]);
        if(d)return true;
    }
    return false;
}
inline I normalize_row(I* row,std::size_t k){
    I g=0;for(std::size_t q=0;q<k;++q){g=std::gcd(g,row[q]);if(g==1)break;}
    if(!g)throw std::logic_error("zero basis");
    if(g!=1)for(std::size_t q=0;q<k;++q)row[q]/=g;
    return g;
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
    if(reject_minor(s,a,z)){z.early_reject=1;z.rank_mode=1;return fallback();}
    const auto bounds=matrix176::validate(s,a,b);
    auto f=matrix181::factor(s,a);z.verified=f.verified;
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
    const I gu=normalize_row(aa.data(),s.k);
    const I gv=f.rank==2?normalize_row(aa.data()+s.k,s.k):1;
    z.normalized_basis=std::size_t(gu!=1)+std::size_t(gv!=1);
    const auto basis=matrix176::dense(sub,aa,b,bounds,allow,z.isa);
    I maxu=0,maxv=0;
    for(std::size_t j=0;j<s.n;++j){
        maxu=std::max(maxu,magnitude(basis[j]));
        if(f.rank==2)maxv=std::max(maxv,magnitude(basis[s.n+j]));
    }
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i){
        // Original coefficients <=2^41, gcd <=2^20: <=2^61.
        I x=f.alpha[i]*gu,y=f.beta[i]*gv,den=f.det;
        if(den<0){den=-den;x=-x;y=-y;}
        I g=std::gcd(std::gcd(x,y),den);x/=g;y/=g;den/=g;
        if(den==1)++z.integer_rows;else ++z.fractional_rows;
        auto dst=c.data()+i*s.n;
        if(W(magnitude(x))*maxu+W(magnitude(y))*maxv<=INT64_MAX){
            ++z.fast_rows;
            if(den==1){
                if(f.rank==1)for(std::size_t j=0;j<s.n;++j)dst[j]=x*basis[j];
                else for(std::size_t j=0;j<s.n;++j)dst[j]=x*basis[j]+y*basis[s.n+j];
            }else{
                for(std::size_t j=0;j<s.n;++j){
                    I w=x*basis[j]+(f.rank==2?y*basis[s.n+j]:0);
                    if(w%den)throw std::logic_error("rank nonintegral");
                    dst[j]=w/den;
                }
            }
        }else{
            ++z.wide_rows;
            for(std::size_t j=0;j<s.n;++j){
                W w=W(x)*basis[j]+(f.rank==2?W(y)*basis[s.n+j]:0);
                if(w%den)throw std::logic_error("rank nonintegral");
                w/=den;
                if(w<-(W(1)<<49)||w>(W(1)<<49))throw std::logic_error("rank output bound");
                dst[j]=I(w);
            }
        }
        // All fast outputs are within the original +/-2^49 bound by
        // the full certificate; no approximation or rounding is used.
    }
    st=z;return c;
#else
    return fallback();
#endif
}
}
