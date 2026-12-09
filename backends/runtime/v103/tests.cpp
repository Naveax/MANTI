#include "pool.hpp"
#include "../../dag/v90/candidate.hpp"
#include "../../dag/v97/candidate.hpp"
#include <atomic>
#include <random>
#include <iostream>
using namespace manti::runtime103;
using manti::dag66::Q;using manti::dag66::Builder;using manti::dag66::Op;
void ck(bool b){if(!b)throw std::runtime_error("V103 parity");}
int main(){
    std::size_t checks=0,submissions=0,rejects=0;
    for(unsigned cap:{1u,2u,4u,8u}){
        Pool pool(cap);std::vector<std::thread::id> ids(cap);
        pool.run(cap,[&](unsigned i){ids[i]=std::this_thread::get_id();});++submissions;
        for(unsigned k=0;k<512;++k){
            unsigned n=1+k%cap;std::atomic<unsigned> completed{0};
            bool fail=k%17==0;
            try{pool.run(n,[&](unsigned i){
                ck(ids[i]==std::this_thread::get_id());++completed;
                if(fail&&i==n-1)throw std::domain_error("injected");
            });ck(!fail);}catch(const std::domain_error&){ck(fail);++rejects;}
            ck(completed==n);++submissions;checks+=n;
        }
        try{pool.run(cap+1,[](unsigned){});throw std::logic_error("capacity");}catch(const std::invalid_argument&){++rejects;}
    }
    Builder b;auto x=b.input(),y=b.input(),v=b.binary(Op::mul,x,y);
    for(unsigned i=0;i<12;++i)v=b.binary(Op::add,b.binary(Op::div,v,b.constant(2)),x);
    manti::dag66::Engine ref(b,{v});std::mt19937_64 rng(1030103);
    for(auto base:{manti::dag90::candidate(b,{v}),manti::dag97::candidate(b,{v})})for(unsigned w:{1u,2u,4u,8u}){
        Batch e(base,{w,4});
        for(unsigned n:{0u,1u,3u,8u,17u,128u,259u}){
            Rows rows,expected;
            for(unsigned i=0;i<n;++i){rows.push_back({Q(long(rng()%127)-63,1+i%7),Q(long(rng()%127)-63,1+i%11)});ref.reset(rows.back());expected.push_back(ref.outputs());}
            ck(e.evaluate(rows).outputs==expected);checks+=n;
        }
        Rows malformed(128,{1,2});mpz_set_ui(mpq_denref(malformed[100][0].get_mpq_t()),0);
        try{e.evaluate(malformed);throw std::logic_error("denominator");}catch(const std::domain_error&){++rejects;}
        ref.reset({1,2});ck(e.evaluate({{1,2}}).outputs==Rows{ref.outputs()});++checks;
    }
    auto created=std::make_shared<std::atomic<unsigned>>(0),done=std::make_shared<std::atomic<unsigned>>(0);
    Candidate injected{"injected",[created,done](){++*created;return [done](const Rows& rows){++*done;if(rows.front().front()==99)throw std::domain_error("injected");return rows;};}};
    Batch batch(injected,{4,1});Rows r{{1},{2},{99},{4}};
    try{batch.evaluate(r);throw std::logic_error("failure");}catch(const std::domain_error&){++rejects;}
    ck(*created==4&&*done==4);r[2][0]=3;ck(batch.evaluate(r).outputs==r&&*created==8&&*done==8);
    for(unsigned w:{1u,2u,4u,8u}){
        ContactSession e({w,8});
        for(unsigned k=0;k<32;++k){
            Points p;unsigned n=k%8==0?0:1+rng()%256;I scale=k%3?256:8;
            for(unsigned i=0;i<n;++i)p.push_back({I(rng()%scale)-128,I(rng()%scale)-128,I(rng()%scale)-128});
            auto expected=manti::cuda58::cpu_reference(p,64);
            for(auto route:{PhysicsRoute::grid,PhysicsRoute::moments,PhysicsRoute::adaptive}){
                auto r=e.evaluate(p,64,route);ck(r.force==expected);checks+=3*n;
                if(r.actual==PhysicsRoute::grid)ck(r.candidate_visits==manti::cuda60::host_grid_force(p,64).candidate_visits);
            }
        }
    }
    std::cout<<"checks="<<checks<<" submissions="<<submissions<<" rejects="<<rejects<<"\n";
}
