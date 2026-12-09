#pragma once
#include <set>
#include "../v106/catalog.hpp"
#include "../v107/session.hpp"
#include "../../geometry/v108/packed.hpp"
#include "../../dag/v109/liveness.hpp"
#include "../../physics/v110/contact.hpp"
namespace manti::runtime114 {
using runtime100::Options;using runtime100::Builder;using runtime100::Id;
inline auto math_catalog(const Builder& b,const std::vector<Id>& out,Options o={}){
    auto r=runtime106::math_catalog(b,out,o);
    dag109::append(r,b,out);
    for(unsigned w:{2u,4u,8u})if(w<=o.workers)
        for(auto e:{runtime107::Engine::rational,runtime107::Engine::fixed,runtime107::Engine::gmp})
            for(auto s:{runtime107::Schedule::contiguous,runtime107::Schedule::chunked})
                r.push_back(runtime107::candidate(b,out,e,{w,o.min_rows},s,64));
    return r;
}
inline auto geometry_catalog(){
    auto r=runtime100::geometry_routes();
    // Conversion-inclusive only: no reused input or precomputed answer.
    for(auto mode:{geometry108::Mode::scalar,geometry108::Mode::adaptive})
        r.push_back({"v108/full/"+std::to_string(int(mode)),[mode](){return [mode](const runtime100::Geometry& x){return geometry108::batch3(x,mode);};}});
    return r;
}
inline auto contact_catalog(Options o={}){
    auto r=runtime106::contact_catalog(o);
    for(auto mode:{physics110::Mode::grouped,physics110::Mode::adaptive})
        r.push_back({"v110/"+std::to_string(int(mode)),[mode](){return [mode](const runtime100::Contact& x){return physics110::compute(x.points,x.radius,mode).force;};}});
    return r;
}
template<class C> void add_previous(std::vector<C>& baseline,const std::vector<C>& prior){
    std::set<std::string> seen;
    for(auto& x:baseline)if(!seen.insert(x.id).second)throw std::logic_error("baseline duplicate");
    for(auto& x:prior)if(seen.insert(x.id).second)baseline.push_back(x);
}
}
