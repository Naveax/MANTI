#include "candidate.hpp"
#include <random>
#include <iostream>
using namespace manti::dag91;
void ck(bool v){if(!v)throw std::runtime_error("V91 parity");}
Q power(unsigned n){mpz_class x=1;x<<=n;return Q(x);}
int main(){
    std::mt19937_64 rng(910091);Stats s;std::size_t checks=0;
    std::vector<Q> values{0,1,-1,Q(1,3),Q(-2,7)};
    for(unsigned k:{1u,63u,64u,65u,127u,128u,129u,191u,192u,193u,255u,256u,257u,320u}){
        Q q=power(k);values.push_back(q);values.push_back(-q);values.push_back(q-1);values.push_back(1-q);}
    for(unsigned k=0;k<128;++k){mpz_class n;unsigned words=1+rng()%5;
        std::array<U,5> limbs{};for(unsigned j=0;j<words;++j)limbs[j]=rng();mpz_import(n.get_mpz_t(),words,-1,sizeof(U),0,0,limbs.data());
        if(rng()%2)n=-n;values.emplace_back(n);}
    auto check=[&](Op op,const Q& a,const Q& b){
        auto x=Number::from(a),y=Number::from(b);
        if(op==Op::div&&b==0){try{Number::calculate(op,x,y,s);throw std::logic_error("zero accepted");}catch(const std::domain_error&){}return;}
        auto r=Number::calculate(op,x,y,s);ck(r.rational()==manti::dag66::apply(op,a,b));++checks;
    };
    for(auto op:{Op::add,Op::sub,Op::mul,Op::div})for(auto& a:values)for(auto& b:values)check(op,a,b);
    for(unsigned k=0;k<4096;++k){
        Q a=values[rng()%values.size()],b=values[rng()%values.size()];
        if(a.get_den()!=1||b.get_den()!=1||b==0)continue;
        check(Op::div,Q(a*b),b);check(Op::sub,Q(a+b),b);
    }
    for(unsigned k=0;k<32;++k){
        Builder b;auto x=b.input(),y=b.input(),z=b.input();std::vector<Id> ids{x,y,z};
        for(unsigned j=0;j<24;++j){auto a=ids[rng()%ids.size()],c=ids[rng()%ids.size()];ids.push_back(b.binary(static_cast<Op>(2+rng()%3),a,c));}
        std::vector<Id> out{x,y,z,ids.back(),ids.back(),ids[ids.size()-2]};
        Batch e(b,out);manti::dag66::Engine ref(b,out);Rows rows,expected;
        for(unsigned j=0;j<64;++j){rows.push_back({values[rng()%values.size()],values[rng()%values.size()],values[rng()%values.size()]});ref.reset(rows.back());expected.push_back(ref.outputs());}
        auto r=e.evaluate(rows);ck(r.outputs==expected);checks+=rows.size()*out.size();
        ck(r.stats.native64+r.stats.native128+r.stats.native256+r.stats.gmp==rows.size()*e.plan_stats().arithmetic_ops);
        s.native64+=r.stats.native64;s.native128+=r.stats.native128;s.native256+=r.stats.native256;s.gmp+=r.stats.gmp;s.narrowed+=r.stats.narrowed;
    }
    Q q(1);mpz_set_si(mpq_numref(q.get_mpq_t()),-12);mpz_set_si(mpq_denref(q.get_mpq_t()),-3);
    ck(Number::from(q).rational()==4);
    Builder b;auto x=b.input(),y=b.input(),v=b.binary(Op::div,x,y);Batch e(b,{v,v});
    unsigned rejects=0;try{e.evaluate({{1,0}});throw std::logic_error("zero");}catch(const std::domain_error&){++rejects;}
    mpz_set_ui(mpq_denref(q.get_mpq_t()),0);try{e.evaluate({{q,1}});throw std::logic_error("denominator");}catch(const std::domain_error&){++rejects;}
    try{e.evaluate({{1}});throw std::logic_error("shape");}catch(const std::invalid_argument&){++rejects;}
    ck(e.evaluate({{power(240),power(120)}}).outputs==Rows{{power(120),power(120)}});
    ck(candidate(b,{v}).factory()({{3,2}})==Rows{{Q(3,2)}});
    ck(s.native64&&s.native128&&s.native256&&s.gmp&&s.narrowed);
    std::cout<<"checks="<<checks<<" native64="<<s.native64<<" native128="<<s.native128<<" native256="<<s.native256<<" gmp="<<s.gmp<<" narrowed="<<s.narrowed<<" rejects="<<rejects<<"\n";
}
