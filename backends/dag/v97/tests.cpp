#include "candidate.hpp"
#include <random>
#include <iostream>
using namespace manti::dag97;
void ck(bool b){if(!b)throw std::runtime_error("V97 parity");}
Q power(unsigned n){mpz_class z=1;z<<=n;return Q(z);}
int main(){
    std::mt19937_64 rng(970097);std::size_t checks=0,rejects=0;Stats totals;
    std::vector<Q> vals{0,1,-1,2,-2,Q(1,3),Q(-2,7)};
    for(unsigned n:{63u,64u,127u,128u,255u,256u,512u,1024u}){
        auto q=power(n);vals.push_back(q);vals.push_back(-q);vals.push_back(q-1);vals.push_back(Q(1)/q);}
    std::cerr<<"stage=alias_distinct\n";
    // Explicit destination alias coverage: neither, left, right, both.
    for(auto op:{Op::add,Op::sub,Op::mul,Op::div})for(auto& a:vals)for(auto& b:vals){
        if(op==Op::div&&b==0)continue;auto expected=manti::dag66::apply(op,a,b);
        for(unsigned alias=0;alias<3;++alias){
            Q x=a,y=b,z;auto dst=alias==1?x.get_mpq_t():alias==2?y.get_mpq_t():z.get_mpq_t();
            operate(op,dst,x.get_mpq_t(),y.get_mpq_t(),totals);ck(mpq_equal(dst,expected.get_mpq_t()));++checks;
        }
    }
    std::cerr<<"stage=alias_both\n";
    for(auto op:{Op::add,Op::sub,Op::mul,Op::div})for(auto& a:vals){
        if(op==Op::div&&a==0)continue;Q q=a;auto expected=manti::dag66::apply(op,a,a);
        operate(op,q.get_mpq_t(),q.get_mpq_t(),q.get_mpq_t(),totals);ck(q==expected);++checks;
    }
    std::cerr<<"stage=random_graphs\n";
    for(unsigned g=0;g<48;++g){
        Builder b;auto x=b.input(),y=b.input(),z=b.input();std::vector<Id> ids{x,y,z};
        auto one=b.constant(1),nonzero=b.binary(Op::add,b.binary(Op::mul,z,z),one);
        for(unsigned k=0;k<24;++k){
            auto a=ids[rng()%ids.size()],c=ids[rng()%ids.size()];
            auto op=static_cast<Op>(2+rng()%4);
            ids.push_back(b.binary(op,a,op==Op::div?nonzero:c));
        }
        std::vector<Id> out{x,y,z,ids.back(),ids.back(),ids[ids.size()-2]};
        Batch e(b,out);manti::dag66::Engine ref(b,out);ck(e.inputs()==ref.inputs());Rows rows,expected;
        for(unsigned k=0;k<64;++k){
            Q a=vals[rng()%vals.size()],c=vals[rng()%vals.size()],d=vals[rng()%vals.size()];
            if(k%11==0)c=Q(-3,4);
            rows.push_back({a,c,d});ref.reset(rows.back());expected.push_back(ref.outputs());
            if(k%11==0){auto q=rows.back()[1].get_mpq_t();mpz_set_si(mpq_numref(q),6);mpz_set_si(mpq_denref(q),-8);}
        }
        auto r=e.evaluate(rows);ck(r.outputs==expected);
        ck(r.stats.integer_ops+r.stats.rational_ops==rows.size()*e.plan_stats().arithmetic_ops);
        checks+=rows.size()*out.size();totals.integer_ops+=r.stats.integer_ops;totals.rational_ops+=r.stats.rational_ops;totals.exact_divisions+=r.stats.exact_divisions;
        e.release_workspace();ck(e.evaluate(rows).outputs==expected);
    }
    std::cerr<<"stage=domain_and_recovery\n";
    Builder b;auto x=b.input(),y=b.input(),d=b.binary(Op::div,x,y),v=b.binary(Op::mul,d,y);Batch e(b,{v,d,d});
    auto r=e.evaluate({{power(512),power(128)}});ck(r.outputs==Rows{{power(512),power(384),power(384)}}&&r.stats.exact_divisions==1);
    try{e.evaluate({{2,3},{1,0}});throw std::logic_error("domain");}catch(const std::domain_error&){++rejects;}
    Rows malformed{{1,1}};mpz_set_ui(mpq_denref(malformed[0][0].get_mpq_t()),0);
    try{e.evaluate(malformed);throw std::logic_error("denominator");}catch(const std::domain_error&){++rejects;}
    try{e.evaluate({{1}});throw std::logic_error("shape");}catch(const std::invalid_argument&){++rejects;}
    ck(e.evaluate({{2,3}}).outputs==Rows{{2,Q(2,3),Q(2,3)}});ck(e.evaluate({}).outputs.empty());
    ck(candidate(b,{v}).factory()({{2,3}})==Rows{{2}});
    ck(totals.integer_ops&&totals.rational_ops&&totals.exact_divisions);
    std::cout<<"checks="<<checks<<" integer_ops="<<totals.integer_ops<<" rational_ops="<<totals.rational_ops<<" exact_divisions="<<totals.exact_divisions<<" rejects="<<rejects<<"\n";
}
