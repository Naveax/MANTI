#include "affine.hpp"
#include <iostream>
#include <random>
using namespace manti::dag88;
void ck(bool x){if(!x)throw std::runtime_error("V88 parity");}
int main(){
    Builder b;auto x=b.input(),a=x,three=b.constant(3),two=b.constant(2);
    for(unsigned k=0;k<16;++k){a=b.binary(Op::add,a,three);a=b.binary(Op::mul,a,two);a=b.binary(Op::sub,a,three);}
    auto p=Plan::compile(b,{a});ck(p&&p->stats().before==48&&p->stats().after==2&&p->form(0).bias==196605&&p->form(0).terms.at(0)==65536);
    std::mt19937_64 rng(880088);std::size_t checks=0;Stats s;
    auto compare=[&](const Builder& g,const std::vector<Id>& out,const Rows& rows){
        auto p=Plan::compile(g,out);ck(bool(p));manti::dag66::Engine ref(g,out);Rows expected;
        for(auto& r:rows){ref.reset(r);expected.push_back(ref.outputs());}
        Stats st;ck(p->evaluate(rows,&st)==expected);checks+=rows.size()*out.size();s.native+=st.native;s.direct_gmp+=st.direct_gmp;s.general_gmp+=st.general_gmp;
    };
    mpz_class huge=1;huge<<=160;
    Rows rows;for(unsigned i=0;i<4096;++i){Q q(static_cast<long>(rng()%2001)-1000,1+rng()%11);if(i%8==0)q+=Q(huge);rows.push_back({q});}
    rows.push_back({manti::dag69::rational(INT64_MIN)});rows.push_back({manti::dag69::rational(INT64_MAX)});
    Q neg(1);mpz_set_si(mpq_numref(neg.get_mpq_t()),6);mpz_set_si(mpq_denref(neg.get_mpq_t()),-8);rows.push_back({neg});
    compare(b,{a},rows);
    for(unsigned graph=0;graph<64;++graph){
        Builder g;auto x=g.input(),y=g.input(),z=g.input(),v=x;
        for(unsigned k=0;k<24;++k){auto c=g.constant(Q(static_cast<long>(rng()%19)-9,1+rng()%9));v=g.binary(Op::add,v,g.binary(Op::mul,y,c));v=g.binary(Op::sub,v,c);}
        auto zero=g.binary(Op::sub,z,z),out=g.binary(Op::add,v,zero);Rows in;
        for(unsigned k=0;k<64;++k)in.push_back({Q(static_cast<long>(rng()%101)-50,7),Q(static_cast<long>(rng()%101)-50,11),Q(huge)});
        compare(g,{out,out},in);
        auto t=Plan::compile(g,{out});ck(t&&t->inputs().size()==3);
        Q invalid(1);mpz_set_ui(mpq_denref(invalid.get_mpq_t()),0);
        try{t->evaluate({{1,2,invalid}});throw std::logic_error("cancelled invalid input");}catch(const std::domain_error&){}
    }
    Builder q;auto u=q.input(),v=q.input(),one=q.constant(1),zero=q.constant(0),bad=q.binary(Op::div,one,v),hidden=q.binary(Op::mul,bad,zero);
    ck(!Plan::compile(q,{hidden}));ck(!Plan::compile(q,{q.binary(Op::mul,u,v)}));ck(!Plan::compile(q,{q.binary(Op::div,u,zero)}));
    auto total=q.binary(Op::sub,v,v),den=q.binary(Op::add,total,one),div=q.binary(Op::div,u,den);
    compare(q,{div},{{1,2},{Q(1,7),Q(2,3)}});
    ck(!Plan::compile(b,{a},{1,64,4096}));ck(!Plan::compile(b,{a},{4096,64,8}));
    std::cout<<"checks="<<checks<<" native="<<s.native<<" direct_gmp="<<s.direct_gmp<<" general_gmp="<<s.general_gmp<<" affine_ops=48,2\n";
}
