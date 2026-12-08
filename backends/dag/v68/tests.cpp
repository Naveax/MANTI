#include "adaptive_dag.hpp"
#include <iostream>
#include <random>
using namespace manti::dag68;
void ck(bool b){if(!b)throw std::runtime_error("V68 parity");}
Q power(unsigned n){mpz_class z=1;z<<=n;return Q(z);}
int main(){
    for(unsigned bits:{8u,16u,32u,64u,128u}){
        auto p=power(bits-1);Q lo=-p,hi=p-1;
        ck(Number::from(lo).width()==bits&&Number::from(hi).width()==bits);
        ck(Number::from(lo).rational()==lo&&Number::from(hi).rational()==hi);
        auto a=Number::from(hi),one=Number::from(1);
        ck(calculate(Op::add,a,one).rational()==p);
        ck(calculate(Op::sub,Number::from(lo),one).rational()==lo-1);
        ck(calculate(Op::div,Number::from(lo),Number::from(-1)).rational()==p);
    }
    ck(Number::from(power(127)).width()==0);
    ck(Number::from(Q(1,3)).width()==0);
    auto moved=Number::from(Q(1,3));auto dest=std::move(moved);ck(dest.rational()==Q(1,3)&&moved.rational()==0);
    ck(calculate(Op::mul,Number::from(Q(1,3)),Number::from(3)).width()==8);
    std::mt19937_64 g(680068);std::size_t checks=0;
    for(unsigned k=0;k<20000;++k){
        auto sample=[&](){mpz_class z=static_cast<unsigned long>(g()%1000001);z<<=g()%160;if(g()%2)z=-z;Q q(z,mpz_class(g()%3?1:3));q.canonicalize();return q;};
        auto a=sample(),b=sample();
        for(auto op:{Op::add,Op::sub,Op::mul,Op::div}){
            if(op==Op::div&&b==0)continue;
            auto n=calculate(op,Number::from(a),Number::from(b));ck(n.rational()==manti::dag66::apply(op,a,b));++checks;
        }
    }
    Builder b;auto x=b.input(),y=b.input(),z=b.input();auto sum=b.binary(Op::add,x,y),prod=b.binary(Op::mul,sum,sum),out=b.binary(Op::div,prod,z);
    Engine e(b,{sum,prod,out});manti::dag66::Engine ref(b,{sum,prod,out});
    e.reset({1,2,3});ref.reset({1,2,3});
    for(unsigned k=0;k<1024;++k){
        Q a=power(g()%200);if(g()%2)a=-a;std::vector<Edit> edits{{x,a},{y,Q(static_cast<int>(g()%200)-100,3)},{z,Q(1+g()%7)}};
        e.update(edits);ref.update(edits);ck(e.outputs()==ref.outputs());checks+=3;
    }
    auto before=e.outputs();unsigned rejects=0;
    try{e.update({{x,1},{z,0}});throw std::logic_error("zero accepted");}catch(const std::domain_error&){++rejects;}
    ck(e.outputs()==before);
    try{e.update({{x,1},{x,2}});throw std::logic_error("duplicate accepted");}catch(const std::invalid_argument&){++rejects;}
    ck(e.outputs()==before);
    std::cout<<"exact_comparisons="<<checks<<" dag_frames=1024 rejects="<<rejects<<'\n';
}
