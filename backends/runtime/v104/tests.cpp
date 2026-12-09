#include "range.hpp"
#include <random>
#include <iostream>
using namespace manti::runtime104;
using manti::dag66::Op;
void ck(bool b){if(!b)throw std::runtime_error("V104 parity");}
template<class E> void ranges(const Builder& b,const std::vector<Id>& out,const Rows& rows,const Rows& expected,std::size_t& checks,std::size_t& rejects){
    E e(b,out);Rows result(rows.size(),{Q(-999)});
    e.evaluate_into(rows,0,0,result);ck(result.front()==std::vector<Q>{Q(-999)});
    auto n=rows.size()/2;e.evaluate_into(rows,n,rows.size(),result);
    ck(result.front()==std::vector<Q>{Q(-999)});e.evaluate_into(rows,0,n,result);ck(result==expected);checks+=rows.size()*out.size();
    ck(e.evaluate(rows).outputs==expected);
    try{e.evaluate_into(rows,1,0,result);throw std::logic_error("range");}catch(const std::out_of_range&){++rejects;}
    try{e.evaluate_into(rows,0,rows.size()+1,result);throw std::logic_error("range");}catch(const std::out_of_range&){++rejects;}
    Rows short_out;try{e.evaluate_into(rows,0,0,short_out);throw std::logic_error("storage");}catch(const std::invalid_argument&){++rejects;}
    Rows alias{{1,2}};try{e.evaluate_into(alias,0,1,alias);throw std::logic_error("alias");}catch(const std::invalid_argument&){++rejects;}
    for(unsigned w:{1u,2u,4u,8u}){
        Batch<E> batch(b,out,{w,8});auto r=batch.evaluate(rows);ck(r.outputs==expected&&r.input_rows_copied==0&&r.intermediate_output_rows==0);checks+=rows.size()*out.size();
        Rows invalid(128,{1,2});mpz_set_ui(mpq_denref(invalid[100][1].get_mpq_t()),0);
        try{batch.evaluate(invalid);throw std::logic_error("domain");}catch(const std::domain_error&){++rejects;}
        ck(batch.evaluate(rows).outputs==expected);ck(batch.evaluate({}).outputs.empty());
        invalid[100]={1};try{batch.evaluate(invalid);throw std::logic_error("shape");}catch(const std::invalid_argument&){++rejects;}
        ck(batch.evaluate(rows).outputs==expected);
    }
}
int main(){
    Builder b;auto x=b.input(),y=b.input(),v=b.binary(Op::mul,x,y),two=b.constant(2);
    for(unsigned j=0;j<12;++j)v=b.binary(Op::add,b.binary(Op::div,v,two),y);
    std::vector<Id> out{v,x,v};manti::dag66::Engine ref(b,out);
    std::mt19937_64 rng(1040104);Rows rows,expected;mpz_class big=1;big<<=240;
    for(unsigned i=0;i<259;++i){
        Q a(long(rng()%127)-63,1+i%7),d(long(rng()%127)-63,1+i%11);if(i%7==0)a+=Q(big);
        rows.push_back({a,d});ref.reset(rows.back());expected.push_back(ref.outputs());
    }
    std::size_t checks=0,rejects=0;
    ranges<manti::dag90::Batch>(b,out,rows,expected,checks,rejects);
    ranges<manti::dag91::Batch>(b,out,rows,expected,checks,rejects);
    ranges<manti::dag97::Batch>(b,out,rows,expected,checks,rejects);
    for(auto engine:{Engine::rational,Engine::fixed,Engine::gmp})ck(candidate(b,out,engine,{4,8}).factory()(rows)==expected);
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<" copied_input_rows=0 intermediate_output_rows=0\n";
}
