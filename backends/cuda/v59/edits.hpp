#pragma once
#include "../v58/exact_contact.hpp"
#include <algorithm>
namespace manti::cuda59 {
using cuda58::I;using cuda58::Point;
struct Edit {std::uint64_t id;Point point;};
static_assert(sizeof(Point)==24&&sizeof(Edit)==32,"transfer layout");
inline std::vector<Edit> validated_edits(std::size_t n,const std::vector<Edit>& edits){
    if(edits.size()>n)throw std::invalid_argument("edit count");
    auto sorted=edits;
    std::sort(sorted.begin(),sorted.end(),[](const Edit& a,const Edit& b){return a.id<b.id;});
    for(std::size_t i=0;i<sorted.size();++i){
        const auto& e=sorted[i];
        if(e.id>=n||(i&&e.id==sorted[i-1].id))throw std::invalid_argument("edit id or duplicate");
        for(I x:{e.point.x,e.point.y,e.point.z})if(x< -cuda58::coordinate_limit||x>cuda58::coordinate_limit)throw std::range_error("coordinate");
    }
    return sorted;
}
}
