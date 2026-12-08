#include "generator.hpp"
#include "fixtures.hpp"
#include "generated.hpp"
#include <iostream>
#include <random>
using namespace manti::dag78;
namespace gen=manti::generated78;
void ck(bool v){if(!v)throw std::runtime_error("V78 parity");}
using Eval=Row(*)(const Row&);
using Native=bool(*)(const Row&,Row&);
int main(){
    const Eval evals[]={gen::k0::evaluate,gen::k1::evaluate,gen::k2::evaluate,gen::k3::evaluate,gen::k4::evaluate};
    const Eval exacts[]={gen::k0::exact,gen::k1::exact,gen::k2::exact,gen::k3::exact,gen::k4::exact};
    const Native natives[]={gen::k0::try_native,gen::k1::try_native,gen::k2::try_native,gen::k3::try_native,gen::k4::try_native};
    std::mt19937_64 rng(780078);std::size_t checks=0,errors=0,native_rows=0,fallback_rows=0;
    const I edge[]={INT64_MIN,INT64_MIN+1,-1,0,1,2,INT64_MAX-1,INT64_MAX};
    for(unsigned k=0;k<5;++k){auto f=fixture(k);manti::dag66::Engine ref(f.graph,f.outputs);
        for(unsigned i=0;i<2048;++i){Row in;for(auto id:ref.inputs()){(void)id;in.push_back(i%5==0?rational(edge[rng()%8]):i%7==0?Q(static_cast<long>(rng()%19)-9,3):Q(static_cast<long>(rng()%2001)-1000));}
            bool err=false;try{ref.reset(in);}catch(const std::domain_error&){err=true;}
            if(err){for(auto fn:{evals[k],exacts[k]}){try{fn(in);throw std::logic_error("error erased");}catch(const std::domain_error&){++errors;}}continue;}
            auto expected=ref.outputs();ck(evals[k](in)==expected&&exacts[k](in)==expected);checks+=expected.size()*2;
            Row tmp{Q(999)};if(natives[k](in,tmp)){ck(tmp==expected);++native_rows;}else{ck(tmp==Row{Q(999)});++fallback_rows;}
        }
    }
    unsigned rejects=0;auto f=fixture(0);
    auto a=generate(f.graph,f.outputs,0),b=generate(f.graph,f.outputs,0);ck(a.source==b.source&&a.operations==3&&a.inputs==3);
    try{generate(f.graph,f.outputs,0,{1,4096,1048576});throw std::logic_error("graph budget");}catch(const std::range_error&){++rejects;}
    try{generate(f.graph,f.outputs,0,{512,4096,1});throw std::logic_error("source budget");}catch(const std::range_error&){++rejects;}
    auto large=fixture(2);try{generate(large.graph,large.outputs,2,{512,2,1048576});throw std::logic_error("literal budget");}catch(const std::range_error&){++rejects;}
    try{gen::k0::evaluate({1,2});throw std::logic_error("shape");}catch(const std::invalid_argument&){++rejects;}
    Q malformed(1);mpz_set_ui(mpq_denref(malformed.get_mpq_t()),0);
    try{gen::k0::evaluate({malformed,2,1});throw std::logic_error("rational");}catch(const std::domain_error&){++rejects;}
    std::cout<<"output_checks="<<checks<<" domain_checks="<<errors<<" native_rows="<<native_rows<<" fallback_rows="<<fallback_rows<<" rejects="<<rejects<<'\n';
}
