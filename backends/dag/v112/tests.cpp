#include "dispatch.hpp"
#include <iostream>
#include <random>
#include <atomic>
using namespace manti::dag112;
void ck(bool b){if(!b)throw std::runtime_error("V112 contract");}
int main(){
    std::mt19937_64 rng(1120101);std::size_t checks=0;
    for(unsigned t=0;t<20000;++t){
        auto n=std::size_t(rng()%257);
        Model m{double(1+rng()%20),double(1+rng()%20),double(rng()%10),double(rng()%200),
            std::size_t(rng()%300),std::size_t(1+rng()%20),0};
        auto got=choose(n,m);
        long double best=static_cast<long double>(m.cpu_per_row)*n;
        for(std::size_t k=m.minimum;k<=std::min(n,m.capacity);++k)
            best=std::min(best,std::max(static_cast<long double>(m.cpu_per_row)*(n-k),static_cast<long double>(m.launch_ms)+(m.accelerator_per_row+m.transfer_per_row)*k));
        ck(got.predicted_ms==best&&got.accelerator_rows<=m.capacity&&got.accelerator_rows<=n);++checks;
    }
    Model m{10,1,1,0,7,1,.05};
    auto cpu=[](const Rows& r){return r;};
    std::atomic<unsigned> calls{0};
    Dispatcher model(cpu,[&](const Rows& r){++calls;ck(r.size()<=7);return r;},m);
    Rows rows;for(unsigned i=0;i<32;++i)rows.push_back({manti::dag66::Q(i)});
    auto a=model.evaluate(rows);ck(a.outputs==rows&&a.stats.accelerator_rows==7&&a.stats.cpu_rows==25);
    Rows malformed=rows;mpz_set_ui(mpq_denref(malformed[0][0].get_mpq_t()),0);
    try{model.evaluate(malformed);throw std::logic_error("invalid rational");}catch(const std::domain_error&){}
    ck(calls==1);ck(model.evaluate(rows).outputs==rows);
    Dispatcher no_device(cpu,{},m);ck(no_device.evaluate(rows).stats.accelerator_rows==0);
    Dispatcher failure(cpu,[](const Rows&)->Rows{throw BackendFailure("injected");},m);
    auto f=failure.evaluate(rows);ck(f.outputs==rows&&f.stats.replayed_rows==7&&f.stats.retired);
    ck(failure.evaluate(rows).stats.accelerator_rows==0);
    Dispatcher bad_shape(cpu,[](const Rows&){return Rows{};},m);
    try{bad_shape.evaluate(rows);throw std::runtime_error("shape accepted");}catch(const std::logic_error&){}
    ck(bad_shape.evaluate(rows).outputs==rows);
    Dispatcher domain(cpu,[](const Rows&)->Rows{throw std::domain_error("domain");},m);
    try{domain.evaluate(rows);throw std::logic_error("domain accepted");}catch(const std::domain_error&){}
    ck(domain.evaluate(rows).stats.accelerator_rows==0);
    m.launch_ms=10000;ck(choose(32,m).accelerator_rows==0);
    m.launch_ms=0;m.capacity=0;ck(choose(32,m).accelerator_rows==0);
    std::cout<<"planner_checks="<<checks<<" physical_GPU=UNVERIFIED\n";
}
