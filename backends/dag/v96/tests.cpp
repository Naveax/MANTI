#include "candidate.hpp"
#include <random>
#include <iostream>
using namespace manti::dag96;
void ck(bool b){if(!b)throw std::runtime_error("V96 parity");}
int main(){
    std::mt19937_64 rng(960096);std::size_t checks=0,plans=0,declined=0,rejects=0;Stats total;
    auto check=[&](const Builder& b,const std::vector<Id>& out,const Rows& rows,bool required){
        auto p=Plan::compile(b,out);
        if(!p){ck(!required);++declined;return;}
        ++plans;ck(p->stats().after<p->stats().before);
        manti::dag66::Engine e(b,out);ck(p->inputs()==e.inputs());Rows ref;
        for(auto& r:rows){e.reset(r);ref.push_back(e.outputs());}
        Stats s;ck(p->evaluate(rows,&s)==ref);checks+=rows.size()*out.size();total.native+=s.native;total.gmp+=s.gmp;
        std::vector<Candidate> c;append(c,b,out);ck(c.size()==1&&c[0].factory()(rows)==ref);
        if(!rows.empty()&&!rows.front().empty()){
            auto bad=rows.front();mpz_set_ui(mpq_denref(bad.back().get_mpq_t()),0);
            try{p->evaluate({bad});throw std::logic_error("malformed accepted");}catch(const std::domain_error&){++rejects;}
            ck(p->evaluate(rows)==ref);
        }
    };
    mpz_class big=1;big<<=160;
    for(unsigned g=0;g<64;++g){
        Builder b;auto x=b.input(),y=b.input(),z=b.input(),v=b.binary(Op::mul,x,y);
        auto two=b.constant(2),c=b.constant(Q(1,3));
        for(unsigned j=0;j<12;++j){v=b.binary(Op::add,v,c);v=b.binary(Op::div,v,two);v=b.binary(Op::sub,v,y);}
        auto cancelled=b.binary(Op::sub,z,z);v=b.binary(Op::add,v,cancelled);
        if(g%2){auto xx=b.binary(Op::mul,x,x);v=b.binary(Op::add,v,xx);}
        if(g%3==0){auto d=b.binary(Op::add,cancelled,b.constant(-3));v=b.binary(Op::div,v,d);}
        Rows rows;for(unsigned i=0;i<128;++i){
            Q a(long(rng()%127)-63,1+rng()%7),y(long(rng()%127)-63,1+rng()%11);
            if(i%7==0)a+=Q(big);
            if(i%11==0){mpz_set_si(mpq_numref(y.get_mpq_t()),6);mpz_set_si(mpq_denref(y.get_mpq_t()),-8);}
            if(i%13==0){a=manti::dag69::rational(INT64_MIN);y=1;}
            rows.push_back({a,y,Q(big)});
        }
        check(b,{v,v},rows,true);
    }
    {
        Builder b;auto x=b.input(),y=b.input(),v=b.binary(Op::mul,x,y);
        auto d=b.binary(Op::sub,v,v);auto one=b.constant(1);auto c=b.binary(Op::add,d,one);
        check(b,{c},{{1,2},{Q(big),Q(-1,7)}},true);
        ck(!Plan::compile(b,{v},{4096,64,4096,1,32,1000000}));
        ck(!Plan::compile(b,{v},{1,64,4096,4,32,1000000}));
        ck(!Plan::compile(b,{v},{4096,64,4096,4,1,1000000}));
        auto unsafe=b.binary(Op::div,one,y);auto masked=b.binary(Op::mul,unsafe,b.constant(0));
        ck(!Plan::compile(b,{masked}));ck(!Plan::compile(b,{b.binary(Op::div,x,b.constant(0))}));
    }
    {
        Builder b;auto x=b.input(),y=b.input(),a=b.binary(Op::add,x,y),v=b.binary(Op::mul,a,a);
        for(unsigned k=0;k<12;++k)v=b.binary(Op::add,v,b.binary(Op::mul,x,y));
        check(b,{v},{{2,3},{Q(1,3),Q(2,7)},{Q(big),Q(big)}},true);
        auto p=Plan::compile(b,{v});ck(bool(p));
        try{p->evaluate({{1}});throw std::logic_error("shape");}catch(const std::invalid_argument&){++rejects;}
    }
    ck(total.native&&total.gmp);std::cout<<"checks="<<checks<<" plans="<<plans<<" declined="<<declined<<" native="<<total.native<<" gmp="<<total.gmp<<" rejects="<<rejects<<"\n";
}
