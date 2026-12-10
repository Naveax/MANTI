#pragma once
#include "../v142/coverage.hpp"
#include <algorithm>
#include <map>
#include <numeric>
namespace manti::geometry143 {
using geometry142::I;using geometry142::Point;using geometry142::Triangle;
using geometry142::Queries;using geometry142::Summary;using geometry142::Mode;
using geometry142::RepeatPolicy;using geometry142::native_available;
enum class IndexMode{sorted,tree};
inline Triangle canonical(Triangle t)noexcept{
    // Vertex permutations preserve the exact set of three edges, orientation
    // normalized by the underlying engine. Repeated vertices are preserved.
    std::sort(t.begin(),t.end());return t;
}
struct Plan{
    std::vector<Triangle> unique;
    std::vector<std::size_t> original_to_unique;
};
inline Plan make_plan(const std::vector<Triangle>& ts,IndexMode mode){
    if(mode!=IndexMode::sorted&&mode!=IndexMode::tree)throw std::invalid_argument("index mode");
    Plan p;p.original_to_unique.resize(ts.size());
    if(mode==IndexMode::tree){
        std::map<Triangle,std::size_t> index;
        for(std::size_t i=0;i<ts.size();++i){
            auto key=canonical(ts[i]);
            auto entry=index.emplace(key,p.unique.size());
            if(entry.second)p.unique.push_back(key);
            p.original_to_unique[i]=entry.first->second;
        }
    }else{
        struct Entry{Triangle key;std::size_t original;};
        std::vector<Entry> entries;entries.reserve(ts.size());
        for(std::size_t i=0;i<ts.size();++i)entries.push_back({canonical(ts[i]),i});
        std::sort(entries.begin(),entries.end(),[](const Entry& a,const Entry& b){return a.key<b.key;});
        for(const auto& e:entries){
            if(p.unique.empty()||p.unique.back()!=e.key)p.unique.push_back(e.key);
            p.original_to_unique[e.original]=p.unique.size()-1;
        }
    }
    return p;
}
class Batch{
    Plan plan_;
    geometry142::Batch engine_;
public:
    Batch(Point lo,Point hi,const std::vector<Triangle>& ts,IndexMode index=IndexMode::sorted,
          RepeatPolicy repeat=RepeatPolicy::off):
        plan_(make_plan(ts,index)),engine_(lo,hi,plan_.unique,repeat){}
    std::size_t size()const noexcept{return plan_.original_to_unique.size();}
    std::size_t unique_size()const noexcept{return plan_.unique.size();}
    Summary summarize(const Queries& q,Mode mode=Mode::adaptive)const{
        auto one=engine_.summarize(q,mode);
        // Union is idempotent under duplicate removal. Restore individual
        // row counts in original order; never sum duplicate rows into union.
        Summary out;out.covered=one.covered;out.rows.reserve(size());
        for(auto i:plan_.original_to_unique)out.rows.push_back(one.rows[i]);
        return out;
    }
};
}
