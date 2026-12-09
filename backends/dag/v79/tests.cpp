#include "pipeline.hpp"
#include <iostream>
#include <random>
using namespace manti::dag79;
void ck(bool v){if(!v)throw std::runtime_error("V79 parity");}
int main(int argc,char**){
    bool gpu=argc>1;if(gpu&&!manti::dag73::gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    Builder b;auto x=b.input(),y=b.input(),z=b.input(),unused=b.input(),zero=b.constant(0),one=b.constant(1);
    auto a=b.binary(Op::add,x,zero),c=b.binary(Op::mul,a,y),d=b.binary(Op::mul,a,z),sum=b.binary(Op::add,c,d);
    auto erased=b.binary(Op::mul,unused,zero),out=b.binary(Op::add,b.binary(Op::mul,sum,one),erased);
    auto graphs=variants(b,{out});ck(graphs.size()>=3);
    bool reduced=false,dropped=false;for(auto& g:graphs){reduced|=g.operations()<=2;dropped|=g.input_map.size()==3;}ck(reduced&&dropped);
    Options o;o.execution={gpu,65536,32};
    auto routes=candidates(b,{out},o);ck(routes.front().id=="original/gmp");
    manti::dag74::Trace train,holdout;
    for(long f=0;f<3;++f){Rows r,s;for(long i=0;i<64;++i){r.push_back({i+f,3,5,7});s.push_back({Q(i+f,3),-2,Q(1,7),Q(5,3)});}train.push_back(r);holdout.push_back(s);}
    std::size_t checks=0;auto ref=routes.front().factory();
    for(auto& r:routes){auto e=r.factory();for(auto* trace:{&train,&holdout})for(auto& rows:*trace){ck(e(rows)==ref(rows));checks+=rows.size();}
        Q malformed(1);mpz_set_ui(mpq_denref(malformed.get_mpq_t()),0);
        try{e({{1,2,3,malformed}});throw std::logic_error("discarded invalid input");}catch(const std::domain_error&){}
    }
    Builder q;auto u=q.input(),v=q.input(),bad=q.binary(Op::div,q.constant(1),v),l=q.binary(Op::mul,u,bad),r=q.binary(Op::mul,u,q.constant(2)),s=q.binary(Op::add,l,r);
    auto guarded=candidates(q,{s},o);
    for(auto& c:guarded){auto e=c.factory();try{e({{0,0}});throw std::logic_error("division erased");}catch(const std::domain_error&){}ck(e({{3,2}})==Rows{{Q(15,2)}});}
    Policy p{1000000,3,.05,.1};auto selected=calibrate(b,{out},train,holdout,o,p);
    ck(selected.training.size()==routes.size()&&selected.selected==(selected.accepted?selected.winner:"original/gmp"));
    p.expected_calls=0;ck(calibrate(b,{out},train,holdout,o,p).training.empty());
    for(auto& e:selected.training)std::cout<<"candidate,"<<e.id<<','<<e.timing.cold_ms<<','<<e.timing.warm_ms<<','<<e.timing.p95_ms<<'\n';
    std::cout<<"graphs="<<graphs.size()<<" routes="<<routes.size()<<" checks="<<checks<<" guarded_routes="<<guarded.size()<<" selected="<<selected.selected<<" calibration_ms="<<selected.calibration_ms<<" physical="<<gpu<<'\n';
}
