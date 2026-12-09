#include "fixtures.hpp"
#include <iostream>
using namespace manti::runtime95;
void ck(bool v){if(!v)throw std::runtime_error("V95 parity");}
int main(){
    std::mt19937_64 rng(950095);std::size_t checks=0,routes=0;
    Options o;o.min_rows=16;o.workers=4;
    for(unsigned kind=0;kind<3;++kind){
        auto f=fixture(kind);auto c=math_routes(f.graph,f.outputs,o);routes+=c.size();
        std::vector<Rows> train,hold;
        for(unsigned k=0;k<4;++k){auto rows=input(kind,65+k,k%3,rng);auto expected=reference(f,rows);ck(formula(kind,rows)==expected);
            for(auto& route:c){ck(route.factory()(rows)==expected);checks+=rows.size();}(k<2?train:hold).push_back(rows);}
        manti::runtime75::Factory<Rows,Rows> oracle=[f](){return [f](const Rows& r){return reference(f,r);};};
        auto d=manti::runtime95::calibrate(c,oracle,train,hold,{100000,3,.05,.10});
        ck(d.training.size()==c.size());std::cout<<"math_selected,"<<kind<<','<<d.selected<<'\n';
    }
    auto f=manti::dag82::fixture(0);auto c=math_routes(f.graph,f.outputs,o);
    unsigned rejects=0;
    for(auto& route:c){auto e=route.factory();try{e({{1,2,0}});throw std::logic_error("domain accepted");}catch(const std::domain_error&){++rejects;}
        ck(e({{1,2,3}})==Rows{{3,9,3}});}
    auto g=geometry_routes();Geometry geo(128);
    for(auto& a:geo)for(auto& p:a)for(auto& v:p)v=static_cast<I>(rng());
    auto signs=g.front().factory()(geo);for(auto& route:g){ck(route.factory()(geo)==signs);checks+=geo.size();}
    auto p=contact_routes(o);routes+=g.size()+p.size();
    for(I s:{1,4,32,128}){auto x=scene(128,s,rng);auto expected=manti::cuda58::cpu_reference(x.points,x.radius);
        for(auto& r:p){ck(r.factory()(x)==expected);checks+=3*x.points.size();}}
    std::cout<<"checks="<<checks<<" routes="<<routes<<" domain_rejects="<<rejects<<" physical=0\n";
}
