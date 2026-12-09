#include "liveness.hpp"
#include <iostream>
#include <random>
using namespace manti::dag77;
void ck(bool b){if(!b)throw std::runtime_error("V77 parity");}
int main(){
    Builder b;auto x=b.input(),one=b.constant(1),v=x;
    for(unsigned i=0;i<10000;++i)v=b.binary(Op::add,v,one);
    auto dead=b.binary(Op::div,x,b.constant(0));(void)dead;
    Workspace chain(b,{v});ck(chain.plan().stats().reachable_nodes==10002&&chain.plan().stats().slots==2);
    ck(chain.evaluate({7}).outputs==std::vector<Q>{10007});
    Workspace pinned(b,{x,v,x});ck(pinned.plan().stats().slots==3);
    ck(pinned.evaluate({7}).outputs==std::vector<Q>{7,10007,7});
    Builder q;auto a=q.input(),d=q.input(),s=q.binary(Op::mul,a,a),z=q.binary(Op::div,s,d);
    Workspace e(q,{z,s,z});ck(e.evaluate({2,3}).outputs==std::vector<Q>{Q(4,3),4,Q(4,3)});
    unsigned rejects=0;
    try{e.evaluate({2,0});throw std::logic_error("division accepted");}catch(const std::domain_error&){++rejects;}
    ck(e.evaluate({3,2}).outputs==std::vector<Q>{Q(9,2),9,Q(9,2)});
    try{e.evaluate({1});throw std::logic_error("shape accepted");}catch(const std::invalid_argument&){++rejects;}
    Q malformed(1);mpz_set_ui(mpq_denref(malformed.get_mpq_t()),0);
    try{e.evaluate({malformed,1});throw std::logic_error("invalid rational");}catch(const std::domain_error&){++rejects;}
    ck(e.evaluate({4,2}).outputs==std::vector<Q>{8,16,8});
    Builder constant;auto c=constant.constant(Q(2,3));Workspace ce(constant,{c,c});ck(ce.evaluate({}).outputs==std::vector<Q>{Q(2,3),Q(2,3)});
    std::mt19937 g(770077);std::size_t checks=0,frames=0;
    for(unsigned k=0;k<48;++k){
        Builder b;std::vector<Id> pool,inputs;for(unsigned i=0;i<6;++i)inputs.push_back(b.input());pool=inputs;
        for(unsigned i=0;i<96;++i){auto a=pool[g()%pool.size()],c=pool[g()%pool.size()];pool.push_back(b.binary(static_cast<Op>(2+g()%3),a,c));}
        std::vector<Id> out=inputs;out.insert(out.end(),pool.end()-12,pool.end());out.push_back(out.back());
        Workspace w(b,out);manti::dag66::Engine ref(b,out);ck(w.plan().inputs()==ref.inputs());
        ck(w.plan().stats().slots<=w.plan().stats().reachable_nodes);
        for(unsigned f=0;f<64;++f){std::vector<Q> values;for(unsigned i=0;i<6;++i)values.emplace_back(static_cast<long>(g()%19)-9,1+g()%5);
            auto result=w.evaluate(values);auto s=ref.reset(values);ck(result.outputs==ref.outputs()&&result.evaluated==s.evaluated);checks+=out.size();++frames;}
    }
    std::cout<<"frames="<<frames<<" comparisons="<<checks<<" rejects="<<rejects<<" chain_nodes="<<chain.plan().stats().reachable_nodes<<" chain_slots="<<chain.plan().stats().slots<<'\n';
}
