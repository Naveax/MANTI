#pragma once
#include "calibration.hpp"
#include "../../dag/v74/selector.hpp"
#include "../../hybrid/v63/hybrid.hpp"
#include "../../hybrid/v65/hybrid.hpp"
#include "../../geometry/v71/geometry.hpp"
namespace manti::runtime75 {
using MathRows=dag74::Rows;using MathCandidate=Candidate<MathRows,MathRows>;
std::vector<MathCandidate> math_routes(const dag74::Builder&,const std::vector<dag74::Id>&,const dag74::Options& = {});
using Point=cuda58::Point;using I=cuda58::I;using Edit=cuda59::Edit;
using Forces=std::vector<Point>;
struct ContactCall {bool reset=false;I radius=0;std::vector<Point> initial;std::vector<Edit> edits;};
using ContactCandidate=Candidate<ContactCall,Forces>;
struct ContactOptions {hybrid63::Options routes;unsigned concurrent_threads=1;};
std::vector<ContactCandidate> contact_routes(const ContactOptions&);
Factory<ContactCall,Forces> contact_oracle();
namespace g=geometry71;
struct GeometryCase {std::array<g::P2<I>,4> p2;std::array<g::P3<I>,4> p3;};
using GeometryBatch=std::vector<GeometryCase>;
using GeometryOutput=std::vector<std::array<int,6>>;
using GeometryCandidate=Candidate<GeometryBatch,GeometryOutput>;
std::vector<GeometryCandidate> geometry_routes();
}
