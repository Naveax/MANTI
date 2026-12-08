#include "manti/calibrate_contact.hpp"
#include <iostream>
#include <stdexcept>
using namespace manti;
CalibrationTrace trace57(unsigned seed,int spacing){
    std::mt19937 g(seed);CalibrationTrace t;t.initial.resize(128);
    for(unsigned i=0;i<t.initial.size();++i)t.initial[i]={static_cast<std::int64_t>(i%16)*spacing,static_cast<std::int64_t>(i/16)*spacing,0};
    auto p=t.initial;
    for(unsigned f=0;f<4;++f){std::vector<NativeEdit> edits;for(unsigned i=0;i<16;++i){for(auto& x:p[i])x+=static_cast<int>(g()%5)-2;edits.push_back({i,p[i]});}t.frames.push_back(edits);}
    return t;
}
int main(){
    Config cfg{2,1,101,2};auto a=trace57(57,32),b=trace57(571,32);
    CalibrationPolicy policy{0.05,0,3};auto r=calibrate_contact(1,32,Rational(1),cfg,a,b,policy);
    if(r.accepted||!detail::same_calibration_config(cfg,r.selected)||r.candidates<2||r.calibration_ms<0)throw std::runtime_error("fallback");
    auto bad=policy;bad.repeats=2;try{calibrate_contact(1,32,Rational(1),cfg,a,b,bad);throw std::runtime_error("bad policy accepted");}catch(const std::invalid_argument&){}
    auto candidates=detail::calibration_candidates(cfg);
    for(auto& c:candidates){if(c.use_avx2&&!detail::contact_avx2_available())throw std::runtime_error("unsupported AVX2");if(c.use_avx512&&!detail::contact_avx512_available())throw std::runtime_error("unsupported AVX512");}
    policy.expected_frames=1000000;auto z=calibrate_contact(1,32,Rational(1),cfg,a,b,policy);
    if(z.accepted!= (z.winner!=0&&calibration_accept(z.holdout_baseline_ms,z.holdout_winner_ms,z.calibration_ms,b.frames.size(),policy)))throw std::runtime_error("gate mismatch");
    if(!z.accepted&&!detail::same_calibration_config(cfg,z.selected))throw std::runtime_error("unsafe selection");
    std::cout<<"candidates="<<z.candidates<<" accepted="<<z.accepted<<" calibration_ms="<<z.calibration_ms<<'\n';
}
