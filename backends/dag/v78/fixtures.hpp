#pragma once
#include "kernel_support.hpp"
namespace manti::dag78 {
struct Fixture {Builder graph;std::vector<Id> outputs;};
inline Fixture fixture(unsigned id){
    Builder b;std::vector<Id> out;
    if(id==0){auto x=b.input(),y=b.input(),z=b.input(),a=b.binary(Op::add,x,y),p=b.binary(Op::mul,a,a),d=b.binary(Op::div,p,z);b.binary(Op::div,x,b.constant(0));out={d,p,d};}
    else if(id==1){auto x=b.input(),a=x,c=b.constant(3),two=b.constant(2);for(unsigned k=0;k<16;++k){a=b.binary(Op::add,a,c);a=b.binary(Op::mul,a,two);a=b.binary(Op::sub,a,c);}out={a};}
    else if(id==2){auto x=b.input();mpz_class z=1;z<<=160;out={b.binary(Op::add,x,b.constant(Q(z,3)))};}
    else if(id==3){auto c=b.constant(Q(-7,3));out={c,c};}
    else if(id==4){auto x=b.input(),c=b.constant(rational(INT64_MIN));out={b.binary(Op::sub,x,c),b.binary(Op::div,c,x)};}
    else throw std::invalid_argument("fixture");
    return {std::move(b),std::move(out)};
}
}
