#pragma once
#include "matrix.hpp"
#include <Eigen/Dense>
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/fmpz_mat.h>
#include <cblas.h>
#include <cmath>
namespace manti::matrix174 {
inline Values eigen_full(Shape s,const Values& a,const Values& b){
    manti::matrix172::validate(s,a,b);
    using M=Eigen::Matrix<I,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
    Eigen::Map<const M> x(a.data(),s.m,s.k),y(b.data(),s.k,s.n);
    Values c(s.m*s.n);Eigen::Map<M> z(c.data(),s.m,s.n);z.noalias()=x*y;return c;
}
struct FlintMatrix{
    fmpz_mat_t m;
    FlintMatrix(std::size_t rows,std::size_t cols){fmpz_mat_init(m,slong(rows),slong(cols));}
    ~FlintMatrix(){fmpz_mat_clear(m);}
    FlintMatrix(const FlintMatrix&)=delete;FlintMatrix& operator=(const FlintMatrix&)=delete;
};
inline Values flint_full(Shape s,const Values& a,const Values& b){
    static_assert(sizeof(slong)>=8,"LP64 research control");
    manti::matrix172::validate(s,a,b);
    FlintMatrix x(s.m,s.k),y(s.k,s.n),z(s.m,s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k)fmpz_set_si(fmpz_mat_entry(x.m,i,k),slong(a[i*s.k+k]));
    for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)fmpz_set_si(fmpz_mat_entry(y.m,k,j),slong(b[k*s.n+j]));
    fmpz_mat_mul(z.m,x.m,y.m);
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        auto v=fmpz_mat_entry(z.m,i,j);if(!fmpz_fits_si(v))throw std::overflow_error("FLINT contract");
        c[i*s.n+j]=I(fmpz_get_si(v));
    }
    return c;
}
inline Values blas_full(Shape s,const Values& a,const Values& b){
    manti::matrix172::validate(s,a,b);
    std::vector<double> x(a.begin(),a.end()),y(b.begin(),b.end()),z(s.m*s.n);
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,int(s.m),int(s.n),int(s.k),1.,x.data(),int(s.k),y.data(),int(s.n),0.,z.data(),int(s.n));
    Values c(z.size());
    for(std::size_t i=0;i<z.size();++i){
        if(!std::isfinite(z[i])||std::abs(z[i])>double(I(1)<<49)||std::trunc(z[i])!=z[i])throw std::runtime_error("DGEMM contract");
        c[i]=I(z[i]);
    }
    return c;
}
}
