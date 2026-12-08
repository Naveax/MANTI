#include "hybrid.hpp"
#include <iostream>
#include <random>
#include <limits>
using namespace manti::hybrid63;
void ck(bool v){if(!v)throw std::runtime_error("V63 parity or policy");}
Trace trace(unsigned seed,int spacing){
    std::mt19937 g(seed);Trace t;t.initial.resize(128);
    for(unsigned i=0;i<t.initial.size();++i)t.initial[i]={static_cast<I>(i%16)*spacing,static_cast<I>(i/16)*spacing,0};
    auto p=t.initial;
    for(unsigned f=0;f<8;++f){std::vector<Edit> e;for(unsigned i=0;i<(f%3==0?0u:f%3==1?1u:32u);++i){p[i].x+=static_cast<I>(g()%5)-2;e.push_back({i,p[i]});}t.frames.push_back(e);}
    return t;
}
int main(int argc,char**){
    manti::CalibrationPolicy p{0.05,1000,3};
    ck(accept({10,10},{20,8},100,10,p));ck(!accept({10,10},{120,8},100,10,p));
    ck(!accept({10,10},{10,9.9},0,10,p));ck(!accept({10,10},{10,11},0,10,p));ck(!accept({10,10},{10,8},200,10,p));
    ck(!accept({10,10},{10,std::numeric_limits<double>::quiet_NaN()},0,10,p));
    Options o;o.baseline={2,1,101,2};o.alternate=o.baseline;o.alternate.use_sparse_force=true;
    const bool physical=argc>1;if(physical&&!gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    o.enable_gpu=physical;auto routes=candidates(o);ck(routes.size()==(physical?7:2));
    auto a=trace(63,8),b=trace(631,8);std::size_t checks=0;
    for(auto route:routes){auto s=make_session(route,o);auto pos=a.initial;
        ck(s->reset(pos,32)==manti::cuda58::cpu_reference(pos,32));
        for(auto& e:a.frames){for(auto x:e)pos[x.id]=x.point;ck(s->update(e)==manti::cuda58::cpu_reference(pos,32));checks+=3*pos.size();}
        auto f=manti::cuda58::cpu_reference(pos,32);
        try{s->update({{pos.size(),{0,0,0}}});throw std::runtime_error("bad edit accepted");}catch(const std::invalid_argument&){}
        ck(s->update({})==f);
    }
    auto off=o;off.enable_gpu=false;try{make_session(Route::gpu_tiled,off);throw std::runtime_error("disabled GPU accepted");}catch(const std::invalid_argument&){}
    p.expected_frames=0;auto r=calibrate(32,o,a,b,p);ck(!r.accepted&&r.selected==Route::cpu_baseline);
    p.expected_frames=1000000;r=calibrate(32,o,a,b,p);
    ck(r.accepted==(r.winner!=Route::cpu_baseline&&accept(r.holdout_baseline,r.holdout_winner,r.calibration_ms,b.frames.size(),p)));
    ck(r.selected==(r.accepted?r.winner:Route::cpu_baseline));
    std::cout<<"routes="<<routes.size()<<" force_components="<<checks<<" selected="<<static_cast<int>(r.selected)<<" calibration_ms="<<r.calibration_ms<<'\n';
}
