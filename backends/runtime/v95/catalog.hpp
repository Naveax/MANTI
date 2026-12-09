#pragma once
#include "../../dag/v84/catalog.hpp"
#include "../../dag/v90/candidate.hpp"
#include "../../dag/v91/candidate.hpp"
#include "../../dag/v96/candidate.hpp"
#include "../../dag/v97/candidate.hpp"
#include "../../geometry/v89/geometry.hpp"
#include "../../physics/v93/contact.hpp"
#include "../v94/parallel.hpp"
namespace manti::runtime95 {
using dag66::Builder;using dag66::Id;using dag66::Q;using dag69::Rows;
using runtime75::Policy;using runtime75::Decision;
using MathCandidate=runtime75::Candidate<Rows,Rows>;
struct Options{dag74::Options execution{};unsigned workers=4;std::size_t min_rows=256;};
inline std::vector<MathCandidate> math_routes(const Builder& b,const std::vector<Id>& out,Options o={}){
    runtime94::validate({o.workers,o.min_rows});
    if(o.execution.enable_gpu)throw std::invalid_argument("V95 CPU-only catalog");
    auto c=dag84::catalog(b,out,o.execution);
    auto& r=c.routes;
    r.push_back(dag90::candidate(b,out));r.push_back(dag91::candidate(b,out));dag96::append(r,b,out);r.push_back(dag97::candidate(b,out));
    // Explicit CPU allowlist. Do not wrap GPU, partitioned or incremental sessions.
    auto snapshot=r;
    for(auto& a:snapshot){
        bool eligible=a.id=="v97/gmp_reuse"||a.id=="v96/polynomial"||a.id=="v88/affine"||a.id=="v90/native_rational"||a.id=="v91/fixed_integer"||
            a.id=="original/avx2"||a.id=="original/avx512"||a.id=="original/gmp";
        if(!eligible)continue;
        for(unsigned w:{2u,4u,8u})if(w<=o.workers)r.push_back(runtime94::candidate(a,{w,o.min_rows}));
    }return r;
}
using Geometry=std::vector<geometry89::Case3>;using Signs=std::vector<int>;
using GeometryCandidate=runtime75::Candidate<Geometry,Signs>;
inline std::vector<GeometryCandidate> geometry_routes(){
    std::vector<GeometryCandidate> r;
    for(bool gmp:{true,false})r.push_back({gmp?"v71/gmp":"v71/adaptive",[gmp](){return [gmp](const Geometry& rows){
        Signs out;out.reserve(rows.size());for(auto& a:rows)out.push_back(geometry71::orientation3(a[0],a[1],a[2],a[3],gmp?geometry71::Mode::gmp:geometry71::Mode::adaptive));return out;};}});
    for(auto mode:{geometry89::Mode::per_case,geometry89::Mode::batch_probe})r.push_back({"v89/"+std::to_string(int(mode)),[mode](){return [mode](const Geometry& rows){return geometry89::batch3(rows,mode);};}});
    return r;
}
using physics92::Points;using physics92::I;
struct Contact{Points points;I radius=64;};
using ContactCandidate=runtime75::Candidate<Contact,Points>;
inline std::vector<ContactCandidate> contact_routes(Options o={}){
    runtime94::validate({o.workers,o.min_rows});
    std::vector<ContactCandidate> r;
    for(auto route:{physics92::Route::all_pairs,physics92::Route::sweep,physics92::Route::grid,physics92::Route::aggregate,physics92::Route::adaptive})
        r.push_back({"v92/"+std::to_string(int(route)),[route](){return [route](const Contact& c){return physics92::compute(c.points,c.radius,route).force;};}});
    for(auto mode:{physics93::Mode::scalar,physics93::Mode::avx2,physics93::Mode::avx512})if(physics93::available(mode))
        for(auto route:{physics93::Route::all_pairs,physics93::Route::sweep,physics93::Route::adaptive})
            r.push_back({"v93/"+std::to_string(int(route))+"/"+std::to_string(int(mode)),[mode,route](){return [mode,route](const Contact& c){return physics93::compute(c.points,c.radius,route,mode).force;};}});
    for(unsigned w:{1u,2u,4u,8u})if(w<=o.workers)for(auto route:{runtime94::PhysicsRoute::grid,runtime94::PhysicsRoute::adaptive})
        r.push_back({"v94/"+std::to_string(int(route))+"/"+std::to_string(w),[route,w,o](){return [route,w,o](const Contact& c){return runtime94::contact(c.points,c.radius,{w,o.min_rows},route).force;};}});
    return r;
}
template<class In,class Out> Decision calibrate(const std::vector<runtime75::Candidate<In,Out>>& routes,
 const runtime75::Factory<In,Out>& oracle,const std::vector<In>& train,const std::vector<In>& holdout,Policy p={}){
    return runtime75::calibrate(routes,oracle,train,holdout,p);
}
}
