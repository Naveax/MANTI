#include "batch.hpp"
#include <iostream>
#include <random>
using namespace manti::dag69;
void ck(bool x){if(!x)throw std::runtime_error("V69 parity");}
int main(){
    std::mt19937_64 g(690069);std::size_t checks=0,rows_checked=0,vector_ops=0;
    const std::array<I,12> edge{INT64_MIN,INT64_MIN+1,INT32_MIN-1LL,INT32_MIN,-1,0,1,2,INT32_MAX,INT32_MAX+1LL,INT64_MAX-1,INT64_MAX};
    for(auto mode:{Mode::native4,Mode::native8,Mode::avx2,Mode::avx512}){
        auto m=resolved(mode);auto w=width(m);
        for(unsigned k=0;k<10000;++k){
            Lanes a{},b{},out{};for(unsigned i=0;i<w;++i){a[i]=k%2?edge[g()%edge.size()]:static_cast<I>(g()%2000001)-1000000;b[i]=k%2?edge[g()%edge.size()]:static_cast<I>(g()%2000001)-1000000;}
            for(auto op:{Op::add,Op::sub,Op::mul,Op::div}){
                auto r=block(m,op,a,b,out);vector_ops+=r.vectorized;
                for(unsigned i=0;i<w;++i){
                    bool ok=false;I expected=0;if(op!=Op::div||b[i])ok=native(manti::dag66::apply(op,rational(a[i]),rational(b[i])),expected);
                    ck(ok==bool(r.valid&(1u<<i)));if(ok)ck(out[i]==expected);++checks;
                }
            }
        }
    }
    Builder b;auto x=b.input(),y=b.input(),z=b.input(),a=b.binary(Op::add,x,y),p=b.binary(Op::mul,a,y),d=b.binary(Op::div,p,z);
    b.binary(Op::div,x,b.constant(0));Batch batch(b,{a,p,d});
    for(unsigned n:{0u,1u,3u,4u,5u,7u,8u,9u,127u,128u,129u}){
        Rows rows;for(unsigned i=0;i<n;++i){
            if(i%11==0)rows.push_back({rational(INT64_MAX),2,3});
            else if(i%7==0)rows.push_back({Q(1,3),2,3});
            else rows.push_back({Q(static_cast<long>(i)),2,1});
        }
        auto ref=batch.evaluate(rows);
        for(auto m:{Mode::native4,Mode::native8,Mode::avx2,Mode::avx512}){
            auto r=batch.evaluate(rows,m);ck(r.outputs==ref.outputs);ck(r.stats.native_rows+r.stats.gmp_rows==n);rows_checked+=n;
            if(n>=11)ck(r.stats.gmp_rows>0&&r.stats.native_rows>0);
        }
    }
    for(auto m:{Mode::gmp,Mode::native4,Mode::native8,Mode::avx2,Mode::avx512}){
        try{batch.evaluate({{1,2,0}},m);throw std::logic_error("division accepted");}catch(const std::domain_error&){}
        try{batch.evaluate({{1,2}},m);throw std::logic_error("bad shape accepted");}catch(const std::invalid_argument&){}
    }
    std::cout<<"lane_comparisons="<<checks<<" rows="<<rows_checked<<" vector_ops="<<vector_ops<<" avx2="<<avx2_available()<<" avx512="<<avx512_available()<<'\n';
}
