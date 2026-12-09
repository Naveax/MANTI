#pragma once
#include "../v100/baselines.hpp"
#include "../../dag/v102/candidate.hpp"
#include "../v103/pool.hpp"
#include "../v104/range.hpp"
#include "../../physics/v105/contact.hpp"
namespace manti::runtime106 {
inline std::vector<runtime100::MathCandidate> math_catalog(const runtime100::Builder& b,
    const std::vector<runtime100::Id>& out,runtime100::Options o={}){
    auto r=runtime100::math_routes(b,out,o);
    dag102::append(r,b,out);
    std::array<runtime100::MathCandidate,3> base{dag90::candidate(b,out),dag91::candidate(b,out),dag97::candidate(b,out)};
    for(unsigned w:{2u,4u,8u})if(w<=o.workers){
        for(auto& c:base)r.push_back(runtime103::candidate(c,{w,o.min_rows}));
        for(auto e:{runtime104::Engine::rational,runtime104::Engine::fixed,runtime104::Engine::gmp})
            r.push_back(runtime104::candidate(b,out,e,{w,o.min_rows}));
    }
    return r;
}
inline std::vector<runtime100::ContactCandidate> contact_catalog(runtime100::Options o={}){
    auto r=runtime100::contact_routes(o);
    for(unsigned w:{2u,4u,8u})if(w<=o.workers)
        for(auto route:{runtime94::PhysicsRoute::grid,runtime94::PhysicsRoute::adaptive})
            r.push_back({"v103/contact/"+std::to_string(w)+"/"+std::to_string(int(route)),
                [w,o,route](){auto p=std::make_shared<runtime103::ContactSession>(runtime94::Options{w,o.min_rows});
                return [p,route](const runtime100::Contact& c){return p->evaluate(c.points,c.radius,route).force;};}});
    for(auto mode:{physics105::Mode::scalar,physics105::Mode::avx2,physics105::Mode::avx512dq,physics105::Mode::adaptive})
        if(physics105::available(mode))for(bool sweep:{false,true})
            r.push_back({"v105/"+std::to_string(int(mode))+"/"+std::to_string(int(sweep)),
                [mode,sweep](){return [mode,sweep](const runtime100::Contact& c){return physics105::compute(c.points,c.radius,mode,sweep).force;};}});
    return r;
}
}
