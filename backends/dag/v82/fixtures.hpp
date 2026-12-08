#pragma once
#include "../v70/batch.hpp"
#include "../v69/simd.hpp"
namespace manti::dag82 {
using dag66::Builder;using dag66::Id;using dag66::Op;using dag66::Q;
inline constexpr unsigned fixture_count=5;
struct Fixture {Builder graph;std::vector<Id> outputs;};
inline Fixture fixture(unsigned id){
    Builder b;std::vector<Id> out;
    switch(id){
    case 0:{auto x=b.input(),y=b.input(),z=b.input(),a=b.binary(Op::add,x,y),p=b.binary(Op::mul,a,a),d=b.binary(Op::div,p,z);b.binary(Op::div,x,b.constant(0));out={d,p,d};break;}
    case 1:{auto x=b.input(),a=x,c=b.constant(3),two=b.constant(2);for(unsigned k=0;k<16;++k){a=b.binary(Op::add,a,c);a=b.binary(Op::mul,a,two);a=b.binary(Op::sub,a,c);}out={a};break;}
    case 2:{auto x=b.input();mpz_class z=1;z<<=160;out={b.binary(Op::add,x,b.constant(Q(z,3)))};break;}
    case 3:{auto c=b.constant(Q(7));out={c,c};break;}
    case 4:{auto x=b.input(),c=b.constant(dag69::rational(INT64_MIN));out={b.binary(Op::sub,x,c),b.binary(Op::div,c,x)};break;}
    default:throw std::invalid_argument("kernel identity");
    }return {std::move(b),std::move(out)};
}
}
