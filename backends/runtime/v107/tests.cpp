#include "session.hpp"
#include <random>
#include <iostream>
using namespace manti::runtime107;
using manti::dag66::Q;using manti::dag66::Op;
void ck(bool b){if(!b)throw std::runtime_error("V107 parity");}
template<class E> void exercise(const Builder& b,const std::vector<Id>& out,std::size_t& checks,std::size_t& rejects){
    manti::dag66::Engine ref(b,out);std::mt19937_64 rng(1070107);
    for(auto s:{Schedule::contiguous,Schedule::chunked})
    for(unsigned w:{1u,2u,4u,8u})
    for(std::size_t grain:{1u,17u,64u}){
        Batch<E> e(b,out,{w,4},s,grain);
        for(unsigned n:{0u,1u,3u,4u,15u,17u,64u,65u,259u,8u,129u}){
            Rows rows,expected;mpz_class big=1;big<<=240;
            for(unsigned i=0;i<n;++i){
                Q a(long(rng()%127)-63,1+i%7),d(long(rng()%127)-63,1+i%11);
                if(i%13==0)a+=Q(big);
                rows.push_back({a,d});ref.reset(rows.back());expected.push_back(ref.outputs());
            }
            const auto r=e.evaluate(rows);
            ck(r.outputs==expected&&r.input_rows_copied==0&&r.intermediate_output_rows==0);
            checks+=n*out.size();
        }
        Rows malformed(129,{1,2});mpz_set_ui(mpq_denref(malformed[101][0].get_mpq_t()),0);
        try{e.evaluate(malformed);throw std::logic_error("domain not rejected");}catch(const std::domain_error&){++rejects;}
        ref.reset({1,2});ck(e.evaluate({{1,2}}).outputs==Rows{ref.outputs()});
        malformed[101]={1};
        try{e.evaluate(malformed);throw std::logic_error("shape not rejected");}catch(const std::invalid_argument&){++rejects;}
        ck(e.evaluate({{1,2}}).outputs==Rows{ref.outputs()});
        ck(e.evaluate({}).outputs.empty());
    }
}
int main(){
    Builder b;auto x=b.input(),y=b.input(),v=b.binary(Op::mul,x,y),two=b.constant(2);
    for(unsigned i=0;i<12;++i)v=b.binary(Op::add,b.binary(Op::div,v,two),x);
    std::vector<Id> out{v,x,v};std::size_t checks=0,rejects=0;
    exercise<manti::dag90::Batch>(b,out,checks,rejects);
    exercise<manti::dag91::Batch>(b,out,checks,rejects);
    exercise<manti::dag97::Batch>(b,out,checks,rejects);
    try{candidate(b,out,Engine::gmp,{4,1},Schedule::chunked,0);throw std::logic_error("grain");}catch(const std::invalid_argument&){++rejects;}
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<" copied_input_rows=0 intermediate_output_rows=0\n";
}
