#include "parallel.hpp"
#include "../../dag/v88/candidate.hpp"
#include "../../dag/v90/candidate.hpp"
#include "../../dag/v91/candidate.hpp"
#include <atomic>
#include <iostream>
#include <random>
using namespace manti::runtime94;
using manti::dag66::Q;using manti::dag66::Builder;using manti::dag66::Op;using manti::dag66::Id;
void ck(bool x){if(!x)throw std::runtime_error("V94 parity");}
int main(){
    Builder b;auto x=b.input(),y=b.input(),c=b.constant(3),v=x;
    for(unsigned k=0;k<16;++k){v=b.binary(Op::add,v,y);v=b.binary(Op::mul,v,c);}
    std::vector<Id> out{v,v};std::vector<Candidate> routes;
    manti::dag88::append(routes,b,out);routes.push_back(manti::dag90::candidate(b,out));routes.push_back(manti::dag91::candidate(b,out));
    manti::dag66::Engine ref(b,out);std::mt19937_64 rng(940094);std::size_t checks=0,profiles=0,rejects=0;
    for(auto& c:routes)for(unsigned w:{1u,2u,4u,8u}){
        Batch e(c,{w,4});for(unsigned n:{0u,1u,3u,4u,7u,8u,17u,128u,259u}){
            Rows rows,expected;for(unsigned i=0;i<n;++i){
                rows.push_back({Q(static_cast<long>(rng()%100)-50,1+rng()%7),Q(static_cast<long>(rng()%100)-50,1+rng()%11)});
                ref.reset(rows.back());expected.push_back(ref.outputs());}
            auto r=e.evaluate(rows);ck(r.outputs==expected&&r.workers==workers_for(n,{w,4}));checks+=n*out.size();++profiles;
        }
        Q bad(1);mpz_set_ui(mpq_denref(bad.get_mpq_t()),0);
        Rows invalid(128,{Q(1),Q(2)});invalid[100][0]=bad;
        try{e.evaluate(invalid);throw std::logic_error("invalid denominator");}catch(const std::domain_error&){++rejects;}
        ref.reset({1,2});ck(e.evaluate({{1,2}}).outputs==Rows{ref.outputs()});
    }
    // Injection verifies every launched task finishes before failure returns,
    // and all sessions are recreated on next evaluation.
    auto created=std::make_shared<std::atomic<unsigned>>(0),completed=std::make_shared<std::atomic<unsigned>>(0);
    Candidate injected{"injected",[created,completed](){++*created;return [completed](const Rows& rows){
        ++*completed;if(!rows.empty()&&rows.front().front()==99)throw std::domain_error("injected");return rows;};}};
    Batch failing(injected,{4,1});Rows r{{1},{2},{99},{4}};
    try{failing.evaluate(r);throw std::logic_error("failure");}catch(const std::domain_error&){++rejects;}
    ck(*created==4&&*completed==4);r[2][0]=3;ck(failing.evaluate(r).outputs==r&&*created==8&&*completed==8);
    for(unsigned k=0;k<48;++k){
        Points p;unsigned n=k%8==0?0:1+rng()%256;I scale=k%3==0?8:256;
        for(unsigned j=0;j<n;++j)p.push_back({I(rng()%scale)-128,I(rng()%scale)-128,I(rng()%scale)-128});
        I radius=1+rng()%128;auto expected=manti::cuda58::cpu_reference(p,radius);
        for(auto route:{PhysicsRoute::grid,PhysicsRoute::moments,PhysicsRoute::adaptive})for(unsigned w:{1u,2u,4u,8u}){
            auto v=contact(p,radius,{w,8},route);ck(v.force==expected);checks+=3*n;++profiles;
            if(v.actual==PhysicsRoute::grid)ck(v.candidate_visits==manti::cuda60::host_grid_force(p,radius).candidate_visits);
        }
    }
    try{Batch invalid(routes.front(),{0,1});throw std::logic_error("workers");}catch(const std::invalid_argument&){++rejects;}
    try{contact({},0,{4,1});throw std::logic_error("radius");}catch(const std::invalid_argument&){++rejects;}
    std::cout<<"checks="<<checks<<" profiles="<<profiles<<" rejects="<<rejects<<" hardware_threads="<<std::thread::hardware_concurrency()<<"\n";
}
