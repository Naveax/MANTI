#pragma once
#include "../v66/exact_dag.hpp"
#include "../v70/native_program.hpp"
namespace manti::dag78 {
using dag66::Q;using dag66::Id;using dag66::Op;using dag66::Builder;using dag70::I;
using Row=std::vector<Q>;using Rows=std::vector<Row>;
inline bool native(const Q& input,I& out){
    auto q=dag66::canonical(input);auto z=mpq_numref(q.get_mpq_t());
    if(mpz_cmp_ui(mpq_denref(q.get_mpq_t()),1)!=0||mpz_sizeinbase(z,2)>64)return false;
    std::uint64_t mag=0;std::size_t count=0;mpz_export(&mag,&count,-1,sizeof(mag),0,0,z);
    constexpr auto sign=std::uint64_t(1)<<63;bool neg=mpz_sgn(z)<0;
    if(mag>sign||(!neg&&mag==sign))return false;
    out=neg?(mag==sign?INT64_MIN:-static_cast<I>(mag)):static_cast<I>(mag);return true;
}
inline Q rational(I v){
    auto mag=v<0?std::uint64_t(0)-static_cast<std::uint64_t>(v):static_cast<std::uint64_t>(v);
    mpz_class z;mpz_import(z.get_mpz_t(),1,-1,sizeof(mag),0,0,&mag);if(v<0)z=-z;return Q(z);
}
}
