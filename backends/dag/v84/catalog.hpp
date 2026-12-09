#pragma once
#include "../v83/partition.hpp"
#include "../v79/pipeline.hpp"
#include "../v82/batch.hpp"
#include "../v88/candidate.hpp"
namespace manti::dag84 {
using namespace dag79;
struct Catalog {std::vector<Candidate> routes;std::vector<std::string> excluded;};
void add_v78(Catalog&,const Builder&,const std::vector<Id>&);
inline Catalog catalog(const Builder& b,const std::vector<Id>& out,const dag74::Options& o={}){
 if(!o.max_rows)throw std::invalid_argument("max rows");
 Catalog c;c.routes=dag79::candidates(b,out,{o,{}});
 auto add=[&](std::string name,auto factory){c.routes.push_back({std::move(name),factory});};
 add("v77/liveness",[b,out](){auto e=std::make_shared<dag77::Workspace>(b,out);return [e](const Rows& rows){Rows result;for(auto& row:rows)result.push_back(e->evaluate(row).outputs);return result;};});
 for(auto mode:{dag69::Mode::native4,dag69::Mode::native8,dag69::Mode::avx2,dag69::Mode::avx512}){
 if(dag69::resolved(mode)!=mode)continue;
 add("v81/"+std::to_string(static_cast<int>(mode)),[b,out,mode](){auto e=std::make_shared<dag81::Batch>(b,out);return [e,mode](const Rows& rows){return e->evaluate(rows,mode).outputs;};});}
 for(bool gpu:{false,true}){
 if(gpu&&(!o.enable_gpu||!dag80::gpu_available()))continue;
 auto mode=gpu?dag80::Mode::cuda:dag80::Mode::host_model;
 dag80::Options opt{mode,o.buffer_budget,o.max_rows};
 try{dag80::PersistentBatch probe(b,out,opt);}catch(const std::range_error&){c.excluded.push_back(gpu?"v80/cuda budget":"v80/host budget");continue;}
 add(gpu?"v80/cuda":"v80/host",[b,out,opt](){auto e=std::make_shared<dag80::PersistentBatch>(b,out,opt);return [e](const Rows& rows){return e->evaluate(rows).outputs;};});}
 for(auto size:{8u,32u}){
 auto p=dag83::partition(b,out,size);
 for(auto route:{dag83::Route::adaptive,dag83::Route::regional4}){
 std::vector<dag83::Route> schedule(p.regions.size(),route);
 c.routes.push_back(dag83::candidate("v83/"+std::to_string(size)+"/"+std::to_string(static_cast<int>(route)),p,schedule,o));}}
 bool matched=false;
 for(unsigned i=0;i<dag82::fixture_count;++i){auto f=dag82::fixture(i);
 Graph a{"",b,out,{},0},z{"",f.graph,f.outputs,{},0};
 if(!dag79::same(a,z))continue;matched=true;
 for(bool gpu:{false,true}){
 if(gpu&&(!o.enable_gpu||!dag82::gpu_available()))continue;
 dag82::Options opt{gpu?dag82::Mode::cuda:dag82::Mode::host_model,o.buffer_budget,o.max_rows};
 try{dag82::Batch probe(i,opt);}catch(const std::range_error&){c.excluded.push_back("v82 budget");continue;}
 add(gpu?"v82/cuda":"v82/host",[i,opt](){auto e=std::make_shared<dag82::Batch>(i,opt);return [e](const Rows& rows){return e->evaluate(rows).outputs;};});}break;}
 if(!matched)c.excluded.push_back("v82: no exact registered graph");
 add_v78(c,b,out);
 dag88::append(c.routes,b,out);
 if(!o.enable_gpu||!dag80::gpu_available())c.excluded.push_back("physical GPU UNVERIFIED");
 return c;
}
inline Decision calibrate(const Builder& b,const std::vector<Id>& out,const dag74::Trace& train,const dag74::Trace& holdout,const dag74::Options& o={},Policy p={}){
 auto start=std::chrono::steady_clock::now();auto c=catalog(b,out,o);
 auto setup=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
 auto d=runtime75::calibrate(c.routes,c.routes.front().factory,train,holdout,p);d.calibration_ms+=setup;
 d.accepted=d.holdout.size()==2&&dag74::accept(d.holdout[0].timing,d.holdout[1].timing,d.calibration_ms,p);
 d.selected=d.accepted?d.winner:c.routes.front().id;return d;
}
}
