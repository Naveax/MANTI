#include "pipeline.hpp"
namespace manti::dag79 {
const char* route_name(dag74::Route r){
    switch(r){
    case dag74::Route::gmp:return "gmp";case dag74::Route::algebra:return "algebra";case dag74::Route::adaptive:return "adaptive";
    case dag74::Route::native4:return "native4";case dag74::Route::native8:return "native8";case dag74::Route::avx2:return "avx2";case dag74::Route::avx512:return "avx512";
    case dag74::Route::host_model:return "host_model";case dag74::Route::host_resident:return "host_resident";
    case dag74::Route::cuda:return "cuda";case dag74::Route::cuda_resident:return "cuda_resident";
    }throw std::invalid_argument("route");
}
std::vector<Candidate> candidates(const Builder& b,const std::vector<Id>& outputs,const Options& o){
    auto routes=dag74::candidates(o.execution);
    std::vector<Candidate> result;
    for(auto& variant:variants(b,outputs)){
        auto graph=std::make_shared<const Graph>(std::move(variant));
        bool original=graph->name=="original";
        bool budget_ok=true;dag70::Batch program(graph->graph,graph->outputs);
        if(program.program().all_constants_native)try{dag70::detail::chunk_limit(program.program(),{dag70::Mode::host_model,o.execution.buffer_budget,o.execution.max_rows},1);}
        catch(const std::range_error&){budget_ok=false;}
        for(auto r:routes){
            if(!original&&r==dag74::Route::algebra)continue; // already explicit graph rewrite candidates
            if(!(original&&r==dag74::Route::gmp)&&!o.routes.empty()&&std::find(o.routes.begin(),o.routes.end(),r)==o.routes.end())continue;
            if(!budget_ok&&(r==dag74::Route::host_model||r==dag74::Route::host_resident||r==dag74::Route::cuda||r==dag74::Route::cuda_resident))continue;
            result.push_back({graph->name+"/"+route_name(r),[graph,r,o,original](){
                auto engine=std::shared_ptr<dag74::Session>(dag74::make_session(r,graph->graph,graph->outputs,o.execution));
                return [graph,engine,original](const Rows& rows){return original?engine->evaluate(rows):engine->evaluate(graph->project(rows));};
            }});
        }
    }
    return result;
}
Decision calibrate(const Builder& b,const std::vector<Id>& outputs,const dag74::Trace& train,const dag74::Trace& holdout,const Options& o,Policy p){
    if(!dag74::valid_policy(p)||train.size()<2||holdout.size()<2)throw std::invalid_argument("calibration inputs");
    if(!p.expected_calls){Decision d;d.selected=d.winner="original/gmp";return d;}
    auto start=std::chrono::steady_clock::now();
    auto routes=candidates(b,outputs,o);
    auto setup=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    auto result=runtime75::calibrate(routes,routes.front().factory,train,holdout,p);
    result.calibration_ms+=setup;
    result.accepted=result.holdout.size()==2&&dag74::accept(result.holdout[0].timing,result.holdout[1].timing,result.calibration_ms,p);
    result.selected=result.accepted?result.winner:"original/gmp";return result;
}
}
