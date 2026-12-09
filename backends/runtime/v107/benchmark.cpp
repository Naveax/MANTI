#include "session.hpp"
#include "../../dag/v90/candidate.hpp"
#include "../../dag/v91/candidate.hpp"
#include "../../dag/v97/candidate.hpp"
#include <chrono>
#include <random>
#include <iostream>
#include <iomanip>
using namespace manti::runtime107;
using manti::dag66::Q;using manti::dag66::Op;using Clock=std::chrono::steady_clock;
int main(){
    Builder b;auto x=b.input(),y=b.input(),v=b.binary(Op::mul,x,y),two=b.constant(2);
    for(unsigned i=0;i<12;++i)v=b.binary(Op::add,b.binary(Op::div,v,two),x);
    std::vector<Id> out{v};manti::dag66::Engine ref(b,out);
    std::mt19937_64 rng(1070108),order_rng(1070109);
    std::cout<<std::setprecision(17)<<"n,profile,engine,workers,route,rep,ns\n";
    for(unsigned n:{128u,4096u,16384u})for(unsigned profile:{0u,1u,2u,3u}){
        Rows rows,expected;mpz_class big=1;big<<=240;
        for(unsigned i=0;i<n;++i){
            Q a(long(rng()%127)-63),d(long(rng()%127)-63);
            if(profile==1||profile==3){a/=1+i%7;d/=1+i%11;}
            if(profile==2||(profile==3&&i<n/4))a+=Q(big);
            rows.push_back({a,d});ref.reset(rows.back());expected.push_back(ref.outputs());
        }
        std::array<Candidate,3> base{manti::dag90::candidate(b,out),manti::dag91::candidate(b,out),manti::dag97::candidate(b,out)};
        for(unsigned e=0;e<3;++e)for(unsigned w:{1u,2u,4u}){
            Options o{w,64};auto engine=static_cast<Engine>(e);
            std::array<Candidate,4> routes{manti::runtime103::candidate(base[e],o),
                manti::runtime104::candidate(b,out,engine,o),manti::runtime107::candidate(b,out,engine,o),
                manti::runtime107::candidate(b,out,engine,o,Schedule::chunked,64)};
            std::array<manti::runtime94::Call,4> calls;
            for(unsigned i=0;i<4;++i){
                auto t=Clock::now();calls[i]=routes[i].factory();auto value=calls[i](rows);
                auto ns=std::chrono::duration<double,std::nano>(Clock::now()-t).count();
                if(value!=expected)throw std::runtime_error("cold parity");
                std::cout<<n<<','<<profile<<','<<e<<','<<w<<','<<i<<",-1,"<<ns<<'\n';
            }
            std::array<unsigned,4> order{0,1,2,3};
            for(unsigned rep=0;rep<10;++rep){
                std::shuffle(order.begin(),order.end(),order_rng);
                for(auto route:order){
                    auto t=Clock::now();auto value=calls[route](rows);
                    auto ns=std::chrono::duration<double,std::nano>(Clock::now()-t).count();
                    if(value!=expected)throw std::runtime_error("warm parity");
                    if(rep)std::cout<<n<<','<<profile<<','<<e<<','<<w<<','<<route<<','<<rep-1<<','<<ns<<'\n';
                }
            }
        }
    }
}
