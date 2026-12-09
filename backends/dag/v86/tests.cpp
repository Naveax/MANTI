#include "batch.hpp"
#include "../v82/generator.hpp"
#include <iostream>
#include <random>
using namespace manti::dag86;
using manti::dag82::generate;
void ck(bool v){if(!v)throw std::runtime_error("V86 parity");}
int main(int argc,char**){
    bool gpu=argc>1;if(gpu&&!gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    auto mode=gpu?Mode::cuda:Mode::host_model;
    std::mt19937_64 rng(860086);std::size_t checks=0,frames=0,native=0,fallback=0,domain=0,rejects=0;
    const I edge[]={INT64_MIN,INT64_MIN+1,-1,0,1,2,INT64_MAX-1,INT64_MAX};
    for(unsigned id=0;id<fixture_count;++id){
        auto f=fixture(id);manti::dag66::Engine ref(f.graph,f.outputs);
        auto source=generate(f.graph,f.outputs,id);ck(source.source==generate(f.graph,f.outputs,id).source);
        for(unsigned cap:{1u,17u,129u}){
            Batch e(id,{mode,65536,cap});std::size_t creations=0;
            for(unsigned k=0;k<32;++k){if(k==16)rng.seed(861986+id*100+cap);Rows rows,expected;
                for(unsigned i=0;i<(k*19)%137;++i){
                    std::vector<Q> row;for(auto v:ref.inputs()){(void)v;row.push_back(i%5==0?manti::dag69::rational(edge[rng()%8]):i%7==0?Q(static_cast<long>(rng()%31)-15,3):Q(static_cast<long>(rng()%401)-200));}
                    try{ref.reset(row);expected.push_back(ref.outputs());rows.push_back(std::move(row));}
                    catch(const std::domain_error&){try{e.evaluate({row});throw std::logic_error("domain erased");}catch(const std::domain_error&){++domain;}}
                }
                auto r=e.evaluate(rows);ck(r.outputs==expected&&r.stats.native_rows+r.stats.gmp_rows==rows.size()&&r.stats.peak_payload_bytes<=65536);
                creations+=r.stats.workspace_creations;ck(creations<=1&&r.stats.allocated_bytes<=65536);
                if(!gpu)ck(!r.stats.upload_bytes&&!r.stats.download_bytes&&!r.stats.allocated_bytes&&!creations);
                if(gpu&&r.stats.chunks)ck(e.workspace_allocated()&&r.stats.allocated_bytes>0);
                if(id==2)ck(r.stats.native_rows==0&&r.stats.chunks==0);
                checks+=rows.size()*f.outputs.size();native+=r.stats.native_rows;fallback+=r.stats.gmp_rows;++frames;
            }
        }
    }
    auto f=fixture(0);try{generate(f.graph,f.outputs,0,{1,1024});throw std::logic_error("graph budget");}catch(const std::range_error&){++rejects;}
    try{generate(f.graph,f.outputs,0,{512,1});throw std::logic_error("source budget");}catch(const std::range_error&){++rejects;}
    try{Batch b(0,{mode,1,1});throw std::logic_error("payload budget");}catch(const std::range_error&){++rejects;}
    try{Batch b(99,{mode,65536,1});throw std::logic_error("unknown kernel");}catch(const std::invalid_argument&){++rejects;}
    Batch b(0,{mode,65536,17});Q malformed(1);mpz_set_ui(mpq_denref(malformed.get_mpq_t()),0);
    try{b.evaluate({{malformed,1,2}});throw std::logic_error("malformed");}catch(const std::domain_error&){++rejects;}
    ck(b.evaluate({{1,2,3}}).outputs==Rows{{3,9,3}});
    std::cout<<"frames="<<frames<<" output_checks="<<checks<<" native_rows="<<native<<" gmp_rows="<<fallback<<" domain_checks="<<domain<<" rejects="<<rejects<<" physical="<<(gpu?"EXECUTED":"UNVERIFIED")<<'\n';
}
