#include "algebra.hpp"
#include <iostream>
#include <random>
using namespace manti::dag67;
void ck(bool v){if(!v)throw std::runtime_error("V67 parity");}
template<class F> bool domain(F f){try{f();return false;}catch(const std::domain_error&){return true;}}
int main(){
    Builder b;auto x=b.input(),y=b.input(),z=b.constant(0),one=b.constant(1),two=b.constant(2);
    auto total=b.binary(Op::add,x,two),partial=b.binary(Op::div,one,y);
    auto canceled=b.binary(Op::sub,total,total),zero=b.binary(Op::mul,z,total),unsafe=b.binary(Op::mul,z,partial);
    auto unsafe_sub=b.binary(Op::sub,partial,partial),identity=b.binary(Op::add,x,z);
    auto folded=b.binary(Op::mul,two,two);
    std::vector<Id> outs{canceled,zero,unsafe,unsafe_sub,identity,folded};
    manti::dag66::Engine ref(b,outs);Optimized opt(b,outs);ck(opt.inputs()==ref.inputs());
    auto a=ref.reset({3,2}),c=opt.reset({3,2});ck(opt.outputs()==ref.outputs());ck(c.evaluated<a.evaluated);
    auto saved=opt.outputs();ck(domain([&]{opt.update({{y,0}});}));ck(opt.outputs()==saved);
    ck(domain([&]{opt.reset({3,0});}));ck(opt.outputs()==saved);
    opt.update({{x,4}});ref.update({{x,4}});ck(opt.outputs()==ref.outputs());
    Builder drop;auto u=drop.input(),v=drop.binary(Op::sub,u,u);Optimized d(drop,{v});ck(d.inputs()==std::vector<Id>{u});ck(d.reset({7}).evaluated==0);
    ck(d.update({{u,8}}).evaluated==0&&d.outputs()==std::vector<Q>{0});
    unsigned rejects=0;try{d.update({{u,1},{u,2}});throw std::logic_error("duplicate");}catch(const std::invalid_argument&){++rejects;}
    Q malformed(1);mpz_set_ui(mpq_denref(malformed.get_mpq_t()),0);
    ck(domain([&]{d.update({{u,malformed}});}));ck(domain([&]{d.reset({malformed});}));ck(d.outputs()==std::vector<Q>{0});
    Builder invalid;auto bad=invalid.binary(Op::div,invalid.constant(1),invalid.constant(0));Optimized bad_engine(invalid,{bad});ck(domain([&]{bad_engine.reset({});}));
    std::mt19937 g(670067);std::size_t frames=0,checks=0,errors=0;
    for(unsigned scene=0;scene<32;++scene){
        Builder b;std::vector<Id> inputs,pool;for(unsigned i=0;i<6;++i)inputs.push_back(b.input());pool=inputs;
        auto z=b.constant(0),o=b.constant(1);pool.push_back(z);pool.push_back(o);
        for(unsigned i=0;i<80;++i){
            auto a=pool[g()%pool.size()],c=pool[g()%pool.size()];
            Op op=static_cast<Op>(2+g()%4);
            if(i%5==0){op=Op::mul;c=z;}else if(i%5==1){op=Op::sub;c=a;}else if(i%5==2){op=Op::add;c=z;}
            // Division uses an input or constant denominator to cover runtime errors without huge rational growth.
            if(op==Op::div)c=pool[g()%8];
            pool.push_back(b.binary(op,a,c));
        }
        std::vector<Id> outs=inputs;outs.insert(outs.end(),pool.end()-12,pool.end());
        manti::dag66::Engine ref(b,outs);Optimized opt(b,outs);ck(ref.inputs()==opt.inputs());
        bool ready=false;std::vector<Q> values(6,1);
        for(unsigned k=0;k<64;++k){
            auto next=values;std::vector<Edit> edits;
            for(unsigned j=0;j<6;++j)if(g()%3==0){next[j]=static_cast<int>(g()%7)-3;edits.push_back({inputs[j],next[j]});}
            std::vector<Q> old;if(ready)old=ref.outputs();
            bool a=domain([&]{if(ready)ref.update(edits);else ref.reset(next);});
            bool c=domain([&]{if(ready)opt.update(edits);else opt.reset(next);});ck(a==c);
            if(a){++errors;if(ready)ck(ref.outputs()==old&&opt.outputs()==old);}
            else{ready=true;values=next;ck(ref.outputs()==opt.outputs());checks+=outs.size();}
            ++frames;
        }
    }
    std::cout<<"frames="<<frames<<" rational_outputs="<<checks<<" matched_domain_errors="<<errors<<" duplicate_rejects="<<rejects<<'\n';
}
