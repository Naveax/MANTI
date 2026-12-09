#pragma once
#include "../../physics/v111/session.hpp"
#include "../../physics/v115/session.hpp"
#include "../../physics/v116/session.hpp"
#include "../../physics/v110/contact.hpp"
#include "../../physics/v99/contact.hpp"
#include <functional>
#include <memory>
namespace manti::runtime118 {
using physics111::I;using physics111::Point;using physics111::Points;
struct Frame{Points points;I radius;};
using Trace=std::vector<Frame>;
using Call=std::function<Points(const Frame&)>;
using Factory=std::function<Call()>;
struct Route{std::string id;Factory factory;};
// Independent incremental control: recompute each dirty particle's entire
// force row, adjust each unchanged row only by dirty source contributions.
// Unlike V111 this does not traverse unordered affected pairs or share sums.
// Exact snapshot, full validation and independent materialized output.
class RowControl{
    Points previous_,force_;I radius_=0;
public:
    Points update(const Frame& f){
        const auto& p=f.points;auto r=f.radius;cuda58::validate(p,r);
        Points out;
        if(radius_!=r||previous_.size()!=p.size())out=physics105::compute(p,r).force;
        else{
            std::vector<std::size_t> dirty;std::vector<unsigned char> changed(p.size());
            for(std::size_t i=0;i<p.size();++i)if(p[i]!=previous_[i]){dirty.push_back(i);changed[i]=1;}
            if(dirty.empty())return force_;
            out=force_;
            for(std::size_t i=0;i<p.size();++i){
                if(changed[i]){
                    Point sum{};
                    for(std::size_t j=0;j<p.size();++j)if(i!=j)cuda58::add(sum,cuda58::contribution(p[i],p[j],r));
                    out[i]=sum;
                }else{
                    auto sum=out[i];
                    for(auto j:dirty){
                        auto old=cuda58::contribution(previous_[i],previous_[j],r);
                        auto now=cuda58::contribution(p[i],p[j],r);
                        cuda58::add(sum,{now.x-old.x,now.y-old.y,now.z-old.z});
                    }
                    out[i]=sum;
                }
            }
        }
        // N*4R^3 bound protects all old/new mixed partial sums.
        Points next=p,next_force=out;previous_.swap(next);force_.swap(next_force);radius_=r;return out;
    }
};
inline std::vector<Route> routes(){
    return {
        {"control_row_incremental",[](){auto s=std::make_shared<RowControl>();return [s](const Frame& f){return s->update(f);};}},
        {"v99_full",[](){return [](const Frame& f){return physics99::compute(f.points,f.radius).force;};}},
        {"v105_full",[](){return [](const Frame& f){return physics105::compute(f.points,f.radius).force;};}},
        {"v110_full",[](){return [](const Frame& f){return physics110::compute(f.points,f.radius).force;};}},
        {"v111_delta",[](){auto s=std::make_shared<physics111::Session>();return [s](const Frame& f){return s->update(f.points,f.radius,physics111::Mode::delta).force;};}},
        {"v115_indexed",[](){auto s=std::make_shared<physics115::Session>();return [s](const Frame& f){return s->update(f.points,f.radius,physics115::Mode::indexed).force;};}},
        {"v115_adaptive",[](){auto s=std::make_shared<physics115::Session>();return [s](const Frame& f){return s->update(f.points,f.radius).force;};}},
        {"v116_patched",[](){auto s=std::make_shared<physics116::Session>();return [s](const Frame& f){return s->update(f.points,f.radius,physics116::Mode::patched).force;};}},
        {"v116_adaptive",[](){auto s=std::make_shared<physics116::Session>();return [s](const Frame& f){return s->update(f.points,f.radius).force;};}},
        {"v111_adaptive",[](){auto s=std::make_shared<physics111::Session>();return [s](const Frame& f){return s->update(f.points,f.radius).force;};}}
    };
}
}
