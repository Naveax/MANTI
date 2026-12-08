#pragma once
#include "dyad33.hpp"
#include <map>
namespace u33 {
// Caller supplies policy calibrated for this exact graph and workload. Unknown counts fall back to GMP full.
struct Adaptive33 {
 Graph graph; Engine engine; std::map<S,int> policy;
 explicit Adaptive33(std::vector<Node> nodes,std::map<S,int> modes={}):graph(std::move(nodes)),engine(graph),policy(std::move(modes)){for(auto [k,m]:policy)if(k>graph.inputs.size()||m< -2||m>203)throw std::invalid_argument("policy");}
 Adaptive33(const Adaptive33&)=delete;Adaptive33&operator=(const Adaptive33&)=delete;Adaptive33(Adaptive33&&)=delete;Adaptive33&operator=(Adaptive33&&)=delete;
 void full(const std::vector<D>& inputs){engine.fast=false;engine.full(inputs);}
 void update(const std::vector<std::pair<S,D>>& edits){if(!engine.ready)throw std::logic_error("uninitialized");for(S j=0;j<edits.size();j++)if(edits[j].first>=graph.inputs.size()||(j&&edits[j-1].first>=edits[j].first))throw std::invalid_argument("input indices must increase");if(edits.empty()){engine.update(edits);return;}auto it=policy.find(edits.size());int m=it==policy.end()?-2:it->second;engine.fast=m==-1||m>=102;if(m>=0){engine.update(edits,m%102);return;}std::vector<D> snapshot;snapshot.reserve(graph.inputs.size());for(S i:graph.inputs)snapshot.push_back(engine.value(i));for(auto&e:edits)snapshot[e.first]=e.second;engine.full(snapshot);}
 const D& value(S i)const{return engine.value(i);}
};
}
