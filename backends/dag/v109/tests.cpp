#include "liveness.hpp"
#include <iostream>
#include <random>
using namespace manti::dag109;
using manti::dag66::Op;
void ck(bool b){if(!b)throw std::runtime_error("V109 parity");}
int main(){
    std::mt19937_64 rng(1020102);std::size_t checks=0,plans=0,rejects=0,native=0,gmp=0;
    mpz_class huge=1;huge<<=240;
    for(unsigned g=0;g<72;++g){
        Builder b;auto x=b.input(),y=b.input(),z=b.input(),v=b.binary(Op::mul,x,y),c=b.constant(Q(1+g%7,3+g%5)),two=b.constant(2);
        for(unsigned j=0;j<12;++j){v=b.binary(Op::add,v,c);v=b.binary(Op::div,v,two);v=b.binary(Op::sub,v,y);}
        auto xy=b.binary(Op::mul,x,y),xx=b.binary(Op::mul,x,x),cancelled=b.binary(Op::sub,z,z);
        v=b.binary(Op::add,v,cancelled);
        if(g%2)v=b.binary(Op::add,v,xx);
        if(g%3==0)v=b.binary(Op::mul,v,b.binary(Op::add,x,y));
        if(g%5==0)v=b.binary(Op::add,v,b.binary(Op::mul,xy,xy));
        auto other=b.binary(Op::add,v,xy);std::vector<Id> out=g%2?std::vector<Id>{v}:std::vector<Id>{v,other,v};
        auto p=Plan::compile(b,out);ck(bool(p));Session session(p);auto old=manti::dag96::Plan::compile(b,out);ck(bool(old));
        manti::dag66::Engine e(b,out);ck(p->inputs()==e.inputs());Rows rows,expected;
        for(unsigned i=0;i<128;++i){
            Q a(long(rng()%127)-63,1+i%7),d(long(rng()%127)-63,1+i%11);
            if(i%7==0)a+=Q(huge);if(i%13==0)d=manti::dag69::rational(INT64_MIN);
            if(i%17==0){a=3;d=7;}
            rows.push_back({a,d,1});e.reset(rows.back());expected.push_back(e.outputs());
            if(i%11==0){auto q=rows.back()[1].get_mpq_t();mpz_mul_si(mpq_numref(q),mpq_numref(q),-2);mpz_mul_si(mpq_denref(q),mpq_denref(q),-2);}
        }
        Stats s;ck(session.evaluate(rows,&s)==expected);ck(s.native_rows+s.gmp_rows==rows.size());native+=s.native_rows;gmp+=s.gmp_rows;
        checks+=rows.size()*out.size();++plans;
        Rows bad{{1,2,3}};mpz_set_ui(mpq_denref(bad[0][2].get_mpq_t()),0);
        try{session.evaluate(bad);throw std::logic_error("cancelled invalid input");}catch(const std::domain_error&){++rejects;}
        ck(session.evaluate(rows)==expected);
        std::vector<Candidate> routes;manti::dag109::append(routes,b,out);ck(routes.size()==1&&routes[0].factory()(rows)==expected);
    }
    Builder b;auto x=b.input(),y=b.input(),a=b.binary(Op::add,x,y),v=b.binary(Op::mul,a,a);
    for(unsigned i=0;i<16;++i)v=b.binary(Op::add,v,b.binary(Op::mul,x,y));
    auto p=Plan::compile(b,{v});ck(bool(p));Session session(p);ck(session.evaluate({{2,3}})==Rows{{121}});
    try{session.evaluate({{1}});throw std::logic_error("shape");}catch(const std::invalid_argument&){++rejects;}
    auto bad=b.binary(Op::div,x,y);ck(!Plan::compile(b,{b.binary(Op::mul,bad,b.constant(0))}));ck(!Plan::compile(b,{v},{1,64,4096,4,32,1000000}));
    ck(session.evaluate({}).empty());ck(native&&gmp);
    Program prog;auto x0=prog.input(0),v0=x0;
    for(unsigned i=0;i<64;++i)v0=prog.binary(Code::add,v0,prog.constant(Z(i+1)));
    prog.outputs.push_back({v0,prog.constant(Z(1))});
    Layout layout(std::move(prog));ck(layout.slots<=2&&layout.program.arithmetic==64);
    auto st=p->stats();ck(st.integer_slots<=st.integer_ops&&st.fraction_slots<=st.fraction_ops);
    std::cout<<"chain_slots="<<layout.slots<<" chain_ops=64\n";
    std::cout<<"checks="<<checks<<" plans="<<plans<<" native_rows="<<native<<" gmp_rows="<<gmp<<" rejects="<<rejects<<"\n";
}
