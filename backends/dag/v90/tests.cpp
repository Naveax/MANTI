#include "candidate.hpp"
#include <iostream>
#include <random>
using namespace manti::dag90;
void ck(bool b){if(!b)throw std::runtime_error("V90 parity");}
Q power(unsigned k){mpz_class z=1;z<<=k;return Q(z);}
int main(){
    std::mt19937_64 rng(900090);std::size_t checks=0;Counters totals;
    std::vector<Q> vals{0,1,-1,Q(1,3),Q(-2,7),Q(static_cast<long>(limit)),Q(static_cast<long>(-limit)),Q(1,static_cast<unsigned long>(limit)),power(62),power(128),Q(1)/power(160)};
    Q neg(1);mpz_set_si(mpq_numref(neg.get_mpq_t()),6);mpz_set_si(mpq_denref(neg.get_mpq_t()),-8);vals.push_back(neg);
    Q reducible(1);mpz_set(mpq_numref(reducible.get_mpq_t()),power(128).get_num_mpz_t());mpz_set(mpq_denref(reducible.get_mpq_t()),power(128).get_num_mpz_t());vals.push_back(reducible);
    for(unsigned i=0;i<256;++i)vals.emplace_back(static_cast<long>(rng()%2000001)-1000000,1+rng()%1000000);
    for(auto op:{Op::add,Op::sub,Op::mul,Op::div})for(auto& x:vals)for(auto& y:vals){
        auto a=manti::dag66::canonical(x),b=manti::dag66::canonical(y);
        if(op==Op::div&&b==0){try{Number::calculate(op,Number::from(x),Number::from(y),totals);throw std::logic_error("zero accepted");}catch(const std::domain_error&){}continue;}
        auto r=Number::calculate(op,Number::from(x),Number::from(y),totals);
        ck(r.rational()==manti::dag66::apply(op,a,b));++checks;
    }
    for(unsigned g=0;g<32;++g){
        Builder b;auto x=b.input(),y=b.input(),z=b.input();std::vector<Id> ids{x,y,z};
        for(unsigned j=0;j<32;++j){auto a=ids[rng()%ids.size()],c=ids[rng()%ids.size()];ids.push_back(b.binary(static_cast<Op>(2+rng()%3),a,c));}
        std::vector<Id> out{x,y,z,ids.back(),ids.back(),ids[ids.size()-2]};
        Batch e(b,out);manti::dag66::Engine ref(b,out);Rows rows,expected;
        for(unsigned j=0;j<128;++j){rows.push_back({vals[rng()%vals.size()],vals[rng()%vals.size()],vals[rng()%vals.size()]});ref.reset(rows.back());expected.push_back(ref.outputs());}
        auto r=e.evaluate(rows);ck(r.outputs==expected);checks+=rows.size()*out.size();
        ck(r.stats.native_ops+r.stats.gmp_ops==rows.size()*e.plan_stats().arithmetic_ops);
        totals.native_ops+=r.stats.native_ops;totals.gmp_ops+=r.stats.gmp_ops;totals.promoted+=r.stats.promoted;totals.narrowed+=r.stats.narrowed;
    }
    Builder b;auto x=b.input(),y=b.input(),m=b.binary(Op::mul,x,y),d=b.binary(Op::div,m,y);
    Batch e(b,{d,m,d});auto r=e.evaluate({{Q(static_cast<long>(limit)),Q(static_cast<long>(limit))}});
    ck(r.stats.promoted==1&&r.stats.narrowed==1);
    unsigned rejects=0;
    try{e.evaluate({{1,0}});throw std::logic_error("zero");}catch(const std::domain_error&){++rejects;}
    Q bad(1);mpz_set_ui(mpq_denref(bad.get_mpq_t()),0);
    try{e.evaluate({{bad,1}});throw std::logic_error("denominator");}catch(const std::domain_error&){++rejects;}
    try{e.evaluate({{1}});throw std::logic_error("shape");}catch(const std::invalid_argument&){++rejects;}
    ck(e.evaluate({{Q(1,3),Q(2,7)}}).outputs==Rows{{Q(1,3),Q(2,21),Q(1,3)}});
    ck(totals.native_ops&&totals.gmp_ops&&totals.promoted&&totals.narrowed);
    auto c=candidate(b,{d});ck(c.factory()({{2,3}})==Rows{{2}});
    std::cout<<"checks="<<checks<<" native_ops="<<totals.native_ops<<" gmp_ops="<<totals.gmp_ops<<" promoted="<<totals.promoted<<" narrowed="<<totals.narrowed<<" rejects="<<rejects<<"\n";
}
