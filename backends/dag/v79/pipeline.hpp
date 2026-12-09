#pragma once
#include "../v76/factor.hpp"
#include "../v74/selector.hpp"
#include "../../runtime/v75/calibration.hpp"
#include <memory>
namespace manti::dag79 {
using dag66::Builder;using dag66::Id;using dag66::Q;using dag66::Op;using dag74::Rows;
using runtime75::Policy;using runtime75::Decision;using Candidate=runtime75::Candidate<Rows,Rows>;
struct Graph {
    std::string name;
    Builder graph;
    std::vector<Id> outputs;
    std::vector<std::size_t> input_map; // retained input -> original active input position
    std::size_t original_inputs=0;
    std::size_t operations()const{return dag76::ops(graph,outputs);}
    Rows project(const Rows& rows)const{
        Rows result;result.reserve(rows.size());
        for(const auto& r:rows){
            if(r.size()!=original_inputs)throw std::invalid_argument("input count");
            std::vector<Q> canonical;canonical.reserve(r.size());
            for(auto& q:r)canonical.push_back(dag66::canonical(q));
            std::vector<Q> out;out.reserve(input_map.size());
            for(auto i:input_map)out.push_back(std::move(canonical.at(i)));
            result.push_back(std::move(out));
        }return result;
    }
};
inline Graph simplify(const Graph& source){
    dag67::Export ex;dag67::Optimized pass(source.graph,source.outputs,&ex);
    Graph g{"",std::move(ex.graph),std::move(ex.outputs),{},source.original_inputs};
    for(auto i:ex.input_map)g.input_map.push_back(source.input_map.at(i));
    return g;
}
inline Graph factor(const Graph& source){
    dag76::Export ex;dag76::Optimized pass(source.graph,source.outputs,{},&ex);
    return {"",std::move(ex.graph),std::move(ex.outputs),source.input_map,source.original_inputs};
}
inline bool same(const Graph& a,const Graph& b){
    if(a.outputs!=b.outputs||a.input_map!=b.input_map||a.graph.nodes().size()!=b.graph.nodes().size())return false;
    for(Id i=0;i<a.graph.nodes().size();++i){auto& x=a.graph.nodes()[i];auto& y=b.graph.nodes()[i];
        if(x.op!=y.op||x.a!=y.a||x.b!=y.b||x.value!=y.value)return false;}
    return true;
}
inline std::vector<Graph> variants(const Builder& b,const std::vector<Id>& outputs){
    dag66::Engine ref(b,outputs);Graph original{"original",b,outputs,{},ref.inputs().size()};
    for(std::size_t i=0;i<original.original_inputs;++i)original.input_map.push_back(i);
    std::vector<Graph> v{original};
    auto add=[&](Graph g,std::string name){
        if(g.operations()>original.operations())return;
        for(auto& old:v)if(same(g,old))return;
        g.name=std::move(name);v.push_back(std::move(g));
    };
    auto s=simplify(original),f=factor(original);
    add(s,"simplify");add(f,"factor");add(factor(s),"simplify_factor");add(simplify(f),"factor_simplify");
    return v;
}
struct Options {
    dag74::Options execution;
    // Empty means all supported execution paths. Explicit list restricts calibration only.
    std::vector<dag74::Route> routes;
};
const char* route_name(dag74::Route);
std::vector<Candidate> candidates(const Builder&,const std::vector<Id>&,const Options& = {});
Decision calibrate(const Builder&,const std::vector<Id>&,const dag74::Trace&,const dag74::Trace&,const Options& = {},Policy = {});
}
