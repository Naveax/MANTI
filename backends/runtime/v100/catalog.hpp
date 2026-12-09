#pragma once
#include "../v95/fixtures.hpp"
#include "../../geometry/v98/candidate.hpp"
#include "../../geometry/v101/candidate.hpp"
#include "../../physics/v99/contact.hpp"
namespace manti::runtime100 {
using runtime95::Options;using runtime95::Rows;using runtime95::Q;
using runtime95::Builder;using runtime95::Id;using runtime95::MathCandidate;
using runtime95::Geometry;using runtime95::Signs;using runtime95::GeometryCandidate;
using runtime95::Contact;using runtime95::Points;using runtime95::I;using runtime95::ContactCandidate;
using runtime95::fixture;using runtime95::input;using runtime95::reference;using runtime95::formula;using runtime95::scene;
inline std::vector<MathCandidate> math_routes(const Builder& b,const std::vector<Id>& out,Options o={}){
    return runtime95::math_routes(b,out,o);
}
inline std::vector<GeometryCandidate> geometry_routes(){
    auto r=runtime95::geometry_routes();geometry98::append(r);geometry101::append(r);return r;
}
inline std::vector<ContactCandidate> contact_routes(Options o={}){
    auto r=runtime95::contact_routes(o);
    for(auto cfg:{physics99::Options{8,8},physics99::Options{16,12},physics99::Options{32,16},physics99::Options{64,32}})
        r.push_back({"v99/"+std::to_string(cfg.leaf),[cfg](){return [cfg](const Contact& c){return physics99::compute(c.points,c.radius,cfg).force;};}});
    return r;
}
}
