#include "baselines.hpp"
#include <iostream>
using namespace manti::runtime100;
void ck(bool b){if(!b)throw std::runtime_error("V100 parity");}
int main(){
    std::mt19937_64 rng(1000102);std::size_t checks=0,routes=0;
    for(unsigned kind=0;kind<3;++kind){
        auto f=fixture(kind);Options o;o.workers=4;o.min_rows=16;
        auto candidates=manti::runtime100::math_routes(f.graph,f.outputs,o);routes+=candidates.size();
        for(unsigned mix=0;mix<3;++mix){
            auto rows=input(kind,67+mix,mix,rng);auto expected=reference(f,rows);
            ck(classic::raw_formula(kind,rows)==expected);ck(formula(kind,rows)==expected);
            // Mutate representation only after canonical copies/reference.
            for(auto& row:rows){auto q=row[0].get_mpq_t();mpz_mul_si(mpq_numref(q),mpq_numref(q),-2);mpz_mul_si(mpq_denref(q),mpq_denref(q),-2);}
            ck(classic::raw_formula(kind,rows)==expected);
            for(auto& c:candidates){auto normal=input(kind,17,mix,rng);ck(c.factory()(normal)==reference(f,normal));checks+=normal.size();}
            checks+=3*rows.size();
        }
    }
    auto g=manti::runtime100::geometry_routes();routes+=g.size();
    for(unsigned profile=0;profile<3;++profile){
        Geometry rows(259);
        for(unsigned i=0;i<rows.size();++i)for(auto& p:rows[i])for(auto& v:p)v=(profile==2||(profile==1&&i%8==0))?static_cast<I>(rng()):I(rng()%2001)-1000;
        auto ref=g.front().factory()(rows);
        for(auto& c:g){ck(c.factory()(rows)==ref);checks+=rows.size();}
    }
    auto p=manti::runtime100::contact_routes();routes+=p.size();
    for(I spacing:{1,4,16,32,128}){
        auto c=scene(259,spacing,rng);for(auto& a:c.points){a.x-=128;a.y-=64;a.z-=32;}
        auto expected=manti::cuda58::cpu_reference(c.points,c.radius);
        ck(classic::hash_grid(c,1)==expected);ck(classic::hash_grid(c,4)==expected);ck(classic::moment_or_grid(c)==expected);
        for(auto& r:p){ck(r.factory()(c)==expected);checks+=3*c.points.size();}
        checks+=9*c.points.size();
    }
    std::size_t rejects=0;Rows malformed{{1}};
    mpz_set_ui(mpq_denref(malformed[0][0].get_mpq_t()),0);
    try{classic::raw_formula(0,malformed);throw std::logic_error("domain");}catch(const std::domain_error&){++rejects;}
    try{classic::raw_formula(1,{{1}});throw std::logic_error("shape");}catch(const std::invalid_argument&){++rejects;}
    std::cout<<"checks="<<checks<<" routes="<<routes<<" rejects="<<rejects<<" physical=0\n";
}
