#include "factor.hpp"
#include <iostream>
#include <random>
using namespace manti::dag76;
void ck(bool b){if(!b)throw std::runtime_error("V76 parity");}
int main(){
    Builder b;auto x=b.input(),y=b.input(),z=b.input(),a=b.binary(Op::mul,x,y),c=b.binary(Op::mul,x,z),out=b.binary(Op::add,a,c);
    Optimized e(b,{out});ck(e.rewrite_stats().accepted&&e.rewrite_stats().after==2&&e.rewrite_stats().before==3);
    Optimized shared(b,{out,a,c});ck(!shared.rewrite_stats().accepted);
    manti::dag66::Engine ref(b,{out});std::mt19937 rng(760076);std::size_t checks=0;
    e.reset({1,2,3});ref.reset({1,2,3});
    for(unsigned k=0;k<2048;++k){std::vector<Edit> edits{{x,Q(static_cast<long>(rng()%101)-50,3)},{y,Q(static_cast<long>(rng()%101)-50,7)},{z,Q(static_cast<long>(rng()%101)-50,11)}};e.update(edits);ref.update(edits);ck(e.outputs()==ref.outputs());++checks;}
    Builder p;auto v=p.input(),power=v,result=p.constant(1);
    for(unsigned k=1;k<=8;++k){auto term=p.binary(Op::mul,power,p.constant(Q(k+1)));result=p.binary(Op::add,result,term);if(k<8)power=p.binary(Op::mul,power,v);}
    Optimized horner(p,{result},{false,true,32});ck(horner.rewrite_stats().accepted&&horner.rewrite_stats().horner==1);
    manti::dag66::Engine oracle(p,{result});
    for(long k=-64;k<=64;++k){horner.reset({Q(k,7)});oracle.reset({Q(k,7)});ck(horner.outputs()==oracle.outputs());++checks;}
    Builder q;auto u=q.input(),den=q.input(),one=q.constant(1),bad=q.binary(Op::div,one,den),l=q.binary(Op::mul,u,bad),r=q.binary(Op::mul,u,one),sum=q.binary(Op::add,l,r);
    Optimized guarded(q,{sum});guarded.reset({2,3});auto before=guarded.outputs();
    try{guarded.update({{den,0}});throw std::logic_error("division lost");}catch(const std::domain_error&){}ck(guarded.outputs()==before);
    try{guarded.update({{u,1},{u,2}});throw std::logic_error("duplicate accepted");}catch(const std::invalid_argument&){}ck(guarded.outputs()==before);
    Builder t;auto tx=t.input(),tz=t.constant(0),div=t.binary(Op::div,tx,tz),zero=t.binary(Op::mul,div,tz);Optimized invalid(t,{zero});
    try{invalid.reset({0});throw std::logic_error("division lost");}catch(const std::domain_error&){}
    std::cout<<"comparisons="<<checks<<" factor_ops="<<e.rewrite_stats().before<<','<<e.rewrite_stats().after<<" horner_ops="<<horner.rewrite_stats().before<<','<<horner.rewrite_stats().after<<'\n';
}
