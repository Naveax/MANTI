#include "partition.hpp"
#include <iostream>
#include <random>
using namespace manti::dag83;
void ck(bool b){if(!b)throw std::runtime_error("V83 parity");}
int main(int argc,char**){
    bool gpu=argc>1;if(gpu&&!manti::dag80::gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    manti::dag74::Options o{gpu,65536,17};
    auto modes=available(o);std::mt19937 rng(830083);std::size_t checks=0,frames=0,regions=0;
    for(unsigned k=0;k<24;++k){
        Builder b;std::vector<Id> ids;for(unsigned i=0;i<4;++i)ids.push_back(b.input());
        auto constant=b.constant(Q(3,7));ids.push_back(constant);
        for(unsigned i=0;i<48;++i){auto a=ids[rng()%ids.size()],c=ids[rng()%ids.size()];ids.push_back(b.binary(static_cast<Op>(2+rng()%3),a,c));}
        std::vector<Id> out{ids[0],ids[1],ids[2],ids[3],constant,ids.back(),ids.back(),ids[ids.size()-2]};
        b.binary(Op::div,ids[0],b.constant(0));manti::dag69::Batch ref(b,out);
        for(unsigned block:{1u,5u,17u,64u}){
            auto p=partition(b,out,block);std::vector<Route> routes;
            for(std::size_t i=0;i<p.regions.size();++i)routes.push_back(modes[(i+k)%modes.size()]);
            Session mixed(p,routes,o);regions+=p.regions.size();
            for(unsigned f=0;f<8;++f){Rows rows;
                for(unsigned i=0;i<(f*7)%23;++i){std::vector<Q> r;for(unsigned j=0;j<4;++j)r.emplace_back(static_cast<long>(rng()%41)-20,1+rng()%7);rows.push_back(std::move(r));}
                auto got=mixed.evaluate(rows);ck(got.outputs==ref.evaluate(rows).outputs);
                ck(got.stats.arithmetic_ops==rows.size()*p.arithmetic_ops&&got.stats.regions==p.regions.size());checks+=rows.size()*out.size();++frames;}
        }
    }
    Builder b;auto x=b.input(),y=b.input(),a=b.binary(Op::add,x,y),d=b.binary(Op::div,a,y),z=b.binary(Op::mul,d,y);
    auto p=partition(b,{a,z,a},1);Session e(p,{Route::gmp,Route::regional4,Route::compact_host},o);
    unsigned rejects=0;try{e.evaluate({{1,0}});throw std::logic_error("zero accepted");}catch(const std::domain_error&){++rejects;}
    ck(e.evaluate({{2,3}}).outputs==Rows{{5,5,5}});
    try{Session bad(p,{Route::gmp},o);throw std::logic_error("route count");}catch(const std::invalid_argument&){++rejects;}
    try{partition(b,{z},0);throw std::logic_error("region size");}catch(const std::invalid_argument&){++rejects;}
    try{Session bad(p,{Route::gmp,Route::compact_cuda,Route::gmp},{});throw std::logic_error("GPU allowed");}catch(const std::invalid_argument&){++rejects;}
    Q malformed(1);mpz_set_ui(mpq_denref(malformed.get_mpq_t()),0);
    try{e.evaluate({{malformed,1}});throw std::logic_error("malformed");}catch(const std::domain_error&){++rejects;}
    ck(e.evaluate({{4,2}}).outputs==Rows{{6,6,6}});
    Builder c;auto v=c.constant(Q(1,3));Session constant(partition(c,{v,v},1),{});ck(constant.evaluate({{}, {}}).outputs==Rows{{Q(1,3),Q(1,3)},{Q(1,3),Q(1,3)}});
    auto base=manti::runtime75::Candidate<Rows,Rows>{"gmp",[b,a,z](){auto s=std::make_shared<manti::dag69::Batch>(b,std::vector<Id>{a,z,a});return [s](const Rows& r){return s->evaluate(r).outputs;};}};
    std::vector<Candidate> routes{base,candidate("mixed",p,{Route::gmp,Route::regional4,Route::compact_host},o)};
    auto dec=manti::runtime75::calibrate(routes,base.factory,std::vector<Rows>{{{1,2}},{{3,2}}},std::vector<Rows>{{{4,3}},{{5,2}}},{10000,3,.05,.1});ck(dec.training.size()==2);
    std::cout<<"frames="<<frames<<" output_checks="<<checks<<" regions="<<regions<<" routes="<<modes.size()<<" rejects="<<rejects<<" physical="<<gpu<<'\n';
}
