#include "selector.hpp"
#include <iostream>
using namespace manti::dag74;
void ck(bool v){if(!v)throw std::runtime_error("V74 parity");}
int main(int argc,char**){
    bool physical=argc>1;if(physical&&!manti::dag73::gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    Policy p{1000,3,.05,.1};
    ck(accept({10,5,6},{20,2,3},100,p));ck(!accept({10,5,6},{20,2,7},100,p));
    ck(!accept({10,5,6},{20,2,3},4000,p));ck(!accept({10,5,6},{20,4.99,3},0,p));
    ck(!accept({10,5,6},{20,std::numeric_limits<double>::quiet_NaN(),3},0,p));
    auto t=summarize({{1,{1,2,3,4}},{2,{5,6,7,8}},{3,{9,10,11,12}}});ck(t.cold_ms==2&&t.warm_ms==6.5&&t.p95_ms==12);
    Builder b;auto x=b.input(),y=b.input(),zero=b.constant(0),a=b.binary(Op::add,x,zero),s=b.binary(Op::mul,a,a),d=b.binary(Op::div,s,y);
    Trace train,holdout;
    for(long k=0;k<3;++k){Rows r,q;for(long i=0;i<64;++i){r.push_back({i%7?Q(i+k):Q(1,3),Q(3)});q.push_back({Q(i+101+k),Q(2)});}train.push_back(r);holdout.push_back(q);}
    Options o{physical,65536,32};auto routes=candidates(o);std::size_t checks=0;
    auto ref=make_session(Route::gmp,b,{s,d},o);
    for(auto route:routes){auto e=make_session(route,b,{s,d},o);for(auto* tr:{&train,&holdout})for(auto& r:*tr){ck(e->evaluate(r)==ref->evaluate(r));checks+=2*r.size();}
        try{e->evaluate({{1,0}});throw std::logic_error("zero accepted");}catch(const std::domain_error&){}
        ck(e->evaluate({{2,1}})==ref->evaluate({{2,1}}));
    }
    try{make_session(Route::cuda,b,{d});throw std::logic_error("GPU authorized");}catch(const std::invalid_argument&){}
    p.expected_calls=0;auto off=calibrate(b,{s,d},train,holdout,o,p);ck(!off.accepted&&off.training.empty()&&off.selected==Route::gmp);
    p.expected_calls=1000000;auto r=calibrate(b,{s,d},train,holdout,o,p);
    ck(r.training.size()==routes.size());for(auto& e:r.training)ck(e.raw.size()==p.repeats);
    ck(r.accepted==(r.holdout.size()==2&&accept(r.holdout[0].timing,r.holdout[1].timing,r.calibration_ms,p)));
    ck(r.selected==(r.accepted?r.winner:Route::gmp));
    auto tiny=o;tiny.buffer_budget=1;auto limited=calibrate(b,{s,d},train,holdout,tiny,p);
    for(auto& e:limited.training)ck(e.route!=Route::host_model&&e.route!=Route::host_resident&&e.route!=Route::cuda&&e.route!=Route::cuda_resident);
    std::cout<<"routes="<<routes.size()<<" output_checks="<<checks<<" selected="<<static_cast<int>(r.selected)<<" calibration_ms="<<r.calibration_ms<<" physical="<<physical<<'\n';
}
