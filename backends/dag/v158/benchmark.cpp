#include "liveness.hpp"
#include "../v156/liveness.hpp"
#include "../v109/liveness.hpp"
#include <iostream>
#include <random>
#include <chrono>
#include <functional>
using namespace manti::dag158;using manti::dag66::Op;using Clock=std::chrono::steady_clock;
int main(){
    std::mt19937_64 rng(1090103);std::cout<<"n,kind,profile,route,rep,us,native,gmp\n";
    for(unsigned kind=0;kind<3;++kind){
        Builder b;auto x=b.input(),y=b.input(),v=b.binary(Op::mul,x,y);auto c=b.constant(Q(1,3)),two=b.constant(2);
        for(unsigned j=0;j<12;++j){v=b.binary(Op::add,v,c);v=b.binary(Op::div,v,two);v=b.binary(Op::sub,v,y);}
        if(kind==1)v=b.binary(Op::mul,v,b.binary(Op::add,x,y));
        if(kind==2){auto xx=b.binary(Op::mul,x,x),yy=b.binary(Op::mul,y,y);v=b.binary(Op::add,v,b.binary(Op::mul,xx,yy));}
        auto p=Plan::compile(b,{v});auto old=manti::dag96::Plan::compile(b,{v});auto v102=manti::dag102::Plan::compile(b,{v});if(!p||!old||!v102)throw std::logic_error("plan");Session session(p);auto strict=Plan::compile(b,{v},{},true,false);auto actual=manti::dag156::Plan::compile(b,{v});auto prior_strict=manti::dag156::Plan::compile(b,{v},{},false);if(!actual||!prior_strict)throw std::logic_error("v156 control");manti::dag156::Session actual_session(actual),prior_strict_session(prior_strict);auto prior=manti::dag109::Plan::compile(b,{v});if(!strict||!prior)throw std::logic_error("control");Session control(strict);manti::dag109::Session prior_session(prior);
        manti::dag66::Engine ref(b,{v});auto st=p->stats();std::cout<<"OPS,"<<kind<<','<<st.integer_ops<<','<<st.fraction_ops<<','<<st.integer_slots<<','<<st.fraction_slots<<','<<strict->stats().integer_slots<<','<<strict->stats().fraction_slots<<','<<st.integer_aliases<<','<<st.fraction_aliases<<','<<st.integer_native_slots<<','<<st.fraction_native_slots<<','<<strict->stats().integer_native_slots<<','<<strict->stats().fraction_native_slots<<'\n';
        for(unsigned n:{128u,4096u})for(unsigned profile=0;profile<3;++profile){
            Rows rows,expected;mpz_class huge=1;huge<<=240;
            for(unsigned i=0;i<n;++i){Q a(long(rng()%127)-63),d(long(rng()%127)-63);
                if(profile==1){a/=1+rng()%7;d/=1+rng()%11;}
                if(profile==2){a+=Q(huge);d/=1+rng()%11;}
                rows.push_back({a,d});ref.reset(rows.back());expected.push_back(ref.outputs());}
            std::vector<unsigned> order{0,1,2,3,4,5,6,7};
            for(unsigned rep=0;rep<10;++rep){std::shuffle(order.begin(),order.end(),rng);for(auto route:order){
                auto t=Clock::now();Rows result;Stats s;
                if(route==0){result.reserve(n);for(auto& row:rows){
                    const auto& x=row[0];const auto& y=row[1];Q v=(x*y+4095*(Q(1,3)-2*y))/4096;
                    if(kind==1)v*=x+y;if(kind==2)v+=x*x*y*y;result.push_back({std::move(v)});}}
                else if(route==1)result=old->evaluate(rows);
                else if(route==2)result=v102->evaluate(rows);
                else if(route==3)result=prior_session.evaluate(rows);
                else if(route==4)result=prior_strict_session.evaluate(rows);
                else if(route==5)result=actual_session.evaluate(rows);
                else if(route==6)result=control.evaluate(rows,&s);
                else result=session.evaluate(rows,&s);
                auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
                if(result!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<kind<<','<<profile<<','<<route<<','<<rep-1<<','<<us<<','<<s.native_rows<<','<<s.gmp_rows<<'\n';
            }}
        }
    }
    std::cout<<"ALL_PARITY_PASS\n";
}
