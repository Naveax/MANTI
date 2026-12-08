#include "manti/calibrate_contact.hpp"
#include <iostream>
using namespace manti;
CalibrationTrace make_trace(unsigned seed,int spacing){
 std::mt19937 g(seed);CalibrationTrace t;t.initial.resize(1024);
 for(unsigned i=0;i<t.initial.size();++i)t.initial[i]={static_cast<std::int64_t>(i%32)*spacing,static_cast<std::int64_t>(i/32)*spacing,0};
 auto p=t.initial;for(unsigned f=0;f<8;++f){std::vector<NativeEdit> edits;for(unsigned i=0;i<32;++i){for(auto& x:p[i])x+=static_cast<int>(g()%5)-2;edits.push_back({i,p[i]});}t.frames.push_back(edits);}return t;
}
int main(){
 std::cout<<"spacing,candidates,winner,accepted,train_base_ms,train_best_ms,holdout_base_ms,holdout_best_ms,calibration_ms,selected_sparse,selected_avx2,selected_avx512,selected_soa,selected_compact\n";
 for(int spacing:{8,32,128}){
  Config c{4,1,101,2};auto a=make_trace(570,spacing),b=make_trace(571,spacing);
  auto r=calibrate_contact(1,32,Rational(1),c,a,b,{0.05,100000,5});auto x=r.selected;
  std::cout<<spacing<<','<<r.candidates<<','<<r.winner<<','<<r.accepted<<','<<r.training_baseline_ms<<','<<r.training_winner_ms<<','<<r.holdout_baseline_ms<<','<<r.holdout_winner_ms<<','<<r.calibration_ms<<','<<x.use_sparse_force<<','<<x.use_avx2<<','<<x.use_avx512<<','<<x.use_soa<<','<<x.use_compact<<'\n';
 }
}
