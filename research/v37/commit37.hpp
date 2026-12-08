#pragma once
#include "live36.hpp"
namespace u36 {
class CommitEngine {
 const Graph&g; Store store; std::vector<S>depth,heap;std::vector<std::vector<S>>buckets;std::vector<unsigned char>pending;bool valid=false; std::vector<Rat> tmp; std::vector<S> head,link,active; std::vector<unsigned char> changed;
 void mark(S i){if(pending[i])return;pending[i]=1;S d=depth[i];auto&b=buckets[d];if(b.empty()){heap.push_back(d);std::push_heap(heap.begin(),heap.end(),std::greater<S>());}b.push_back(i);}
public:
 S evaluated=0, scratch_peak=0;
 CommitEngine(const Graph&g,S bs,unsigned q):g(g),store(g.nodes.size(),bs,q),depth(g.nodes.size()),buckets(g.levels.size()),pending(g.nodes.size()),head((g.nodes.size()+std::max(S(1),bs)-1)/std::max(S(1),bs),S(-1)),changed(g.nodes.size()){for(S d=0;d<g.levels.size();++d){for(S i:g.levels[d])depth[i]=d;buckets[d].reserve(g.levels[d].size());}heap.reserve(buckets.size());active.reserve(head.size());}
 CommitEngine(Graph&&,S,unsigned)=delete;
 bool ready()const{return valid;} Rat value(S i)const{if(!valid||i>=g.nodes.size())throw std::logic_error("invalid state/index");return store.get(i);} S bytes()const{return store.bytes();} S dense_blocks()const{return store.dense_blocks();}
 void full(const std::vector<Rat>&in){if(in.size()!=g.inputs.size())throw std::invalid_argument("inputs");valid=false;std::fill(head.begin(),head.end(),S(-1));tmp.clear();heap.clear();for(auto&b:buckets)b.clear();std::fill(pending.begin(),pending.end(),0);std::vector<Rat>v(g.nodes.size());for(S i=0;i<in.size();++i)v[g.inputs[i]]=in[i];for(S i=0;i<v.size();++i){auto t=g.nodes[i];if(t.op!='I')calc_into(v[i],t.op,v[t.a],v[t.b]);}store.init(v);evaluated=v.size()-in.size();valid=true;}
 void update(const std::vector<std::pair<S,Rat>>&edits,int threads=1,S cutoff=64){if(!valid)throw std::logic_error("invalid state");if(threads<1||threads>64||!cutoff)throw std::invalid_argument("policy");for(S j=0;j<edits.size();++j)if(edits[j].first>=g.inputs.size()||(j&&edits[j-1].first>=edits[j].first))throw std::invalid_argument("edits");valid=false;evaluated=0;scratch_peak=0;for(auto&e:edits){S i=g.inputs[e.first];if(!store.equal(i,e.second)){store.set(i,e.second);for(S c:g.children[i])mark(c);}}
 auto calc_node=[&](S i){return store.calc_node(g.nodes[i]);};auto commit=[&](S i,const Rat&r){pending[i]=0;if(!store.equal(i,r)){store.set(i,r);for(S c:g.children[i])mark(c);}};
 while(!heap.empty()){std::pop_heap(heap.begin(),heap.end(),std::greater<S>());S d=heap.back();heap.pop_back();auto&b=buckets[d];evaluated+=b.size();
 if(threads>1&&b.size()>=cutoff){tmp.resize(b.size());link.resize(b.size());scratch_peak=std::max(scratch_peak,tmp.capacity()*sizeof(Rat)+link.capacity()*sizeof(S)+head.capacity()*sizeof(S)+active.capacity()*sizeof(S)+changed.capacity());std::exception_ptr error;
 #pragma omp parallel for num_threads(threads) schedule(static)
 for(S j=0;j<b.size();++j)try{S i=b[j];tmp[j]=calc_node(i);changed[i]=!store.equal(i,tmp[j]);}catch(...){
 #pragma omp critical(u37_error)
 {if(!error)error=std::current_exception();}}
 if(error)std::rethrow_exception(error);
 active.clear();for(S j=0;j<b.size();++j){S i=b[j];if(changed[i]){S k=store.block_id(i);if(head[k]==S(-1))active.push_back(k);link[j]=head[k];head[k]=j;}}
 #pragma omp parallel for num_threads(threads) schedule(static)
 for(S k=0;k<active.size();++k)try{S block=active[k];for(S j=head[block];j!=S(-1);j=link[j])store.set(b[j],tmp[j]);}catch(...){
 #pragma omp critical(u37_error)
 {if(!error)error=std::current_exception();}}
 for(S k:active)head[k]=S(-1);if(error)std::rethrow_exception(error);
 for(S i:b){pending[i]=0;if(changed[i])for(S c:g.children[i])mark(c);}tmp.clear();
 }else for(S i:b)commit(i,calc_node(i));b.clear();}valid=true;}
 void compact(){if(!valid)throw std::logic_error("invalid state");store.compact();}
};

}
