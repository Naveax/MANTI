#pragma once
#include "matrix.hpp"
#include <cblas.h>
#include <cmath>
namespace manti::matrix173 {
// External research comparator only. For classical DGEMM, every product
// and every partial sum is an exactly representable binary64 integer:
// abs(product)<=2^40 and sum(abs(products))<=2^49<2^53.
// alpha=1, beta=0, no approximate kernels or reduced precision permitted.
// Do not dispatch production results through this external control.
inline Values blas_full(Shape s,const Values& a,const Values& b){
    manti::matrix172::validate(s,a,b);
    std::vector<double> x(a.begin(),a.end()),y(b.begin(),b.end()),z(s.m*s.n);
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,int(s.m),int(s.n),int(s.k),
                1.0,x.data(),int(s.k),y.data(),int(s.n),0.0,z.data(),int(s.n));
    Values c(z.size());
    constexpr double max=double(I(1)<<49);
    for(std::size_t i=0;i<z.size();++i){
        if(!std::isfinite(z[i]) || std::abs(z[i])>max || std::trunc(z[i])!=z[i])
            throw std::runtime_error("DGEMM output contract");
        c[i]=static_cast<I>(z[i]);
    }
    return c;
}
}
