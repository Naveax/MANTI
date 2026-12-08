#pragma once
#include "rational34.hpp"
namespace u35 {
using namespace u34;
template<class T> class Frontier {
 const Graph&g; std::vector<T> v; std::vector<S> depth; std::vector<std::vector<S>> buckets;
 std::vector<unsigned char> pending,changed; std::vector<S> heap; bool valid=false;
 void mark(S i){if(pending[i])return;pending[i]=1;S d=depth[i];auto& b=buckets[d];if(b.empty()){heap.push_back(d);std::push_heap(heap.begin(),heap.end(),std::greater<S>());}b.push_back(i);}
public:
 S evaluated=0;
 explicit Frontier(const Graph&graph):g(graph),v(g.nodes.size()),depth(v.size()),buckets(g.levels.size()),pending(v.size()),changed(v.size()){for(S d=0;d<g.levels.size();++d){for(S i:g.levels[d])depth[i]=d;buckets[d].reserve(g.levels[d].size());}heap.reserve(buckets.size());}
 Frontier(Graph&&)=delete;
 bool ready()const{return valid;}
 const T& value(S i)const{if(!valid)throw std::logic_error("invalid state");return v.at(i);}
 void full(const std::vector<T>& in){if(in.size()!=g.inputs.size())throw std::invalid_argument("inputs");valid=false;heap.clear();for(auto&b:buckets)b.clear();std::fill(pending.begin(),pending.end(),0);for(S j=0;j<in.size();++j)v[g.inputs[j]]=in[j];for(S i=0;i<v.size();++i){auto t=g.nodes[i];if(t.op!='I')calc_into(v[i],t.op,v[t.a],v[t.b]);}evaluated=v.size()-in.size();valid=true;}
 void update(const std::vector<std::pair<S,T>>& edits,int threads=1,S cutoff=64){if(!valid)throw std::logic_error("invalid state");if(threads<1||threads>64||!cutoff)throw std::invalid_argument("policy");for(S j=0;j<edits.size();++j)if(edits[j].first>=g.inputs.size()||(j&&edits[j-1].first>=edits[j].first))throw std::invalid_argument("edits");valid=false;evaluated=0;for(auto&e:edits){S i=g.inputs[e.first];if(!(v[i]==e.second)){v[i]=e.second;for(S c:g.children[i])mark(c);}}
 T scratch;
 while(!heap.empty()){std::pop_heap(heap.begin(),heap.end(),std::greater<S>());S d=heap.back();heap.pop_back();auto& b=buckets[d];evaluated+=b.size();
 auto run=[&](S i,T& tmp){auto t=g.nodes[i];calc_into(tmp,t.op,v[t.a],v[t.b]);changed[i]=!(tmp==v[i]);if(changed[i])std::swap(tmp,v[i]);};
 if(threads>1&&b.size()>=cutoff){std::exception_ptr err;
 #pragma omp parallel num_threads(threads)
 {T tmp;
 #pragma omp for schedule(static)
 for(S j=0;j<b.size();++j)try{run(b[j],tmp);}catch(...){
 #pragma omp critical(u35_error)
 {if(!err)err=std::current_exception();}}
 }if(err)std::rethrow_exception(err);
 }else for(S i:b)run(i,scratch);
 for(S i:b){pending[i]=0;if(changed[i])for(S c:g.children[i])mark(c);}b.clear();}
 valid=true;}
};
}
