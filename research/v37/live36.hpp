#pragma once
#include "frontier35.hpp"
#include "packed35.hpp"
namespace u36 {
using namespace u34;
// Internal trusted canonical values only. No public serialized input.
struct Access {
 static std::pair<uint64_t,uint64_t> fields(const Rat&r){if(!r.d)throw std::logic_error("wide");return {u35::zz(r.n),r.d-1};}
 static Rat small(uint64_t n,uint64_t d){return Rat(u35::unzz(n),d+1);}
};
inline uint64_t mask(unsigned w){return w==64?UINT64_MAX:w?(uint64_t(1)<<w)-1:0;}
struct Field {
 unsigned w=0; std::vector<uint64_t> words;
 uint64_t get(S i)const {if(!w)return 0;S p=i*w,k=p/64;unsigned s=p%64;uint64_t x=words[k]>>s;if(s&&w>64-s)x|=words[k+1]<<(64-s);return x&mask(w);}
 void put(S i,uint64_t x){if(!w)return;S p=i*w,k=p/64;unsigned s=p%64;uint64_t m=mask(w);words[k]=(words[k]&~(m<<s))|(x<<s);if(s&&w>64-s){unsigned lo=64-s;uint64_t h=m>>lo;words[k+1]=(words[k+1]&~h)|(x>>lo);}}
 void resize_width(S n,unsigned nw){if(nw==w)return;Field f;f.w=nw;f.words.resize((n*nw+63)/64);for(S i=0;i<n;++i)f.put(i,get(i));*this=std::move(f);}
};
inline unsigned round_width(unsigned w,unsigned quantum){return w?std::min(64u,((w+quantum-1)/quantum)*quantum):0;}
struct Block {
 S n=0; Field a,b;std::vector<Rat> dense;
 bool is_dense()const{return !dense.empty();}
 Rat get(S i)const{return is_dense()?dense[i]:Access::small(a.get(i),b.get(i));}
 const Rat& borrow(S i,Rat&scratch)const{if(is_dense())return dense[i];scratch=Access::small(a.get(i),b.get(i));return scratch;}
 void init(const std::vector<Rat>&v,S start,S count,unsigned quantum){n=count;unsigned x=0,y=0;for(S i=0;i<n;++i){if(!v[start+i].small()){dense.assign(v.begin()+start,v.begin()+start+n);return;}auto f=Access::fields(v[start+i]);x=std::max(x,u35::bits(f.first));y=std::max(y,u35::bits(f.second));}a.resize_width(n,round_width(x,quantum));b.resize_width(n,round_width(y,quantum));for(S i=0;i<n;++i){auto f=Access::fields(v[start+i]);a.put(i,f.first);b.put(i,f.second);}}
 void set(S i,const Rat&r,unsigned quantum){if(is_dense()){dense[i]=r;return;}if(!r.small()){std::vector<Rat>d;d.reserve(n);for(S j=0;j<n;++j)d.push_back(get(j));d[i]=r;dense=std::move(d);a=Field();b=Field();return;}auto f=Access::fields(r);unsigned x=round_width(u35::bits(f.first),quantum),y=round_width(u35::bits(f.second),quantum);if(x>a.w)a.resize_width(n,x);if(y>b.w)b.resize_width(n,y);a.put(i,f.first);b.put(i,f.second);}
 void compact(unsigned q){std::vector<Rat>v;v.reserve(n);for(S i=0;i<n;++i)v.push_back(get(i));Block t;t.init(v,0,n,q);*this=std::move(t);}
 S bytes()const{return a.words.capacity()*8+b.words.capacity()*8+dense.capacity()*sizeof(Rat);}
};
class Store {
 S n,bs;unsigned quantum;std::vector<Block>blocks;
public:
 Store(S count,S block,unsigned q):n(count),bs(block),quantum(q){if(!bs||bs>4096||!q||q>64)throw std::invalid_argument("policy");}
 void init(const std::vector<Rat>&v){if(v.size()!=n)throw std::invalid_argument("length");std::vector<Block> t((n+bs-1)/bs);for(S i=0;i<t.size();++i)t[i].init(v,i*bs,std::min(bs,n-i*bs),quantum);blocks.swap(t);}
 Rat get(S i)const{return blocks.at(i/bs).get(i%bs);}
 void set(S i,const Rat&r){blocks.at(i/bs).set(i%bs,r,quantum);}
 const Rat& borrow(S i,Rat&scratch)const{return blocks.at(i/bs).borrow(i%bs,scratch);}
 Rat calc_node(const Node&t)const{
#ifdef U36_BORROW
 Rat a,b;return Rat::calc(t.op,borrow(t.a,a),borrow(t.b,b));
#else
 return Rat::calc(t.op,get(t.a),get(t.b));
#endif
 }
 bool equal(S i,const Rat&r)const{
#ifdef U36_BORROW
 Rat a;return borrow(i,a)==r;
#else
 return get(i)==r;
#endif
 }
 void compact(){for(auto&b:blocks)b.compact(quantum);}
 S bytes()const{S b=blocks.capacity()*sizeof(Block);for(auto&x:blocks)b+=x.bytes();return b;}
 S block_id(S i)const{return i/bs;} S block_count()const{return blocks.size();}
 S dense_blocks()const{S k=0;for(auto&b:blocks)k+=b.is_dense();return k;}
};
// Sequential packed writes: adjacent fields can share a word, so concurrent writes are forbidden.
class Engine {
 const Graph&g;Store store;std::vector<unsigned char> pending;std::vector<S> heap;bool valid=false;
 void mark(S i){if(!pending[i]){pending[i]=1;heap.push_back(i);std::push_heap(heap.begin(),heap.end(),std::greater<S>());}}
public:
 S evaluated=0;
 Engine(const Graph&g,S block,unsigned q):g(g),store(g.nodes.size(),block,q),pending(g.nodes.size()){heap.reserve(g.nodes.size());}
 Engine(Graph&&,S,unsigned)=delete;
 bool ready()const{return valid;}
 Rat value(S i)const{if(!valid||i>=g.nodes.size())throw std::logic_error("invalid state/index");return store.get(i);}
 S bytes()const{return store.bytes();} S dense_blocks()const{return store.dense_blocks();}
 void full(const std::vector<Rat>&in){if(in.size()!=g.inputs.size())throw std::invalid_argument("inputs");valid=false;heap.clear();std::fill(pending.begin(),pending.end(),0);std::vector<Rat>v(g.nodes.size());for(S i=0;i<in.size();++i)v[g.inputs[i]]=in[i];for(S i=0;i<v.size();++i){auto t=g.nodes[i];if(t.op!='I')calc_into(v[i],t.op,v[t.a],v[t.b]);}store.init(v);evaluated=v.size()-in.size();valid=true;}
 void update(const std::vector<std::pair<S,Rat>>&edits){if(!valid)throw std::logic_error("invalid state");for(S j=0;j<edits.size();++j)if(edits[j].first>=g.inputs.size()||(j&&edits[j-1].first>=edits[j].first))throw std::invalid_argument("edits");valid=false;evaluated=0;for(auto&e:edits){S i=g.inputs[e.first];if(!store.equal(i,e.second)){store.set(i,e.second);for(S c:g.children[i])mark(c);}}while(!heap.empty()){std::pop_heap(heap.begin(),heap.end(),std::greater<S>());S i=heap.back();heap.pop_back();pending[i]=0;auto t=g.nodes[i];auto r=store.calc_node(t);++evaluated;if(!store.equal(i,r)){store.set(i,r);for(S c:g.children[i])mark(c);}}valid=true;}
 void compact(){if(!valid)throw std::logic_error("invalid state");store.compact();}
};
// Level-bucket scheduler. Parallel stage reads a stable store; commit is serial.
class LevelEngine {
 const Graph&g; Store store; std::vector<S>depth,heap;std::vector<std::vector<S>>buckets;std::vector<unsigned char>pending;bool valid=false;
 void mark(S i){if(pending[i])return;pending[i]=1;S d=depth[i];auto&b=buckets[d];if(b.empty()){heap.push_back(d);std::push_heap(heap.begin(),heap.end(),std::greater<S>());}b.push_back(i);}
public:
 S evaluated=0, scratch_peak=0;
 LevelEngine(const Graph&g,S bs,unsigned q):g(g),store(g.nodes.size(),bs,q),depth(g.nodes.size()),buckets(g.levels.size()),pending(g.nodes.size()){for(S d=0;d<g.levels.size();++d){for(S i:g.levels[d])depth[i]=d;buckets[d].reserve(g.levels[d].size());}heap.reserve(buckets.size());}
 LevelEngine(Graph&&,S,unsigned)=delete;
 bool ready()const{return valid;} Rat value(S i)const{if(!valid||i>=g.nodes.size())throw std::logic_error("invalid state/index");return store.get(i);} S bytes()const{return store.bytes();} S dense_blocks()const{return store.dense_blocks();}
 void full(const std::vector<Rat>&in){if(in.size()!=g.inputs.size())throw std::invalid_argument("inputs");valid=false;heap.clear();for(auto&b:buckets)b.clear();std::fill(pending.begin(),pending.end(),0);std::vector<Rat>v(g.nodes.size());for(S i=0;i<in.size();++i)v[g.inputs[i]]=in[i];for(S i=0;i<v.size();++i){auto t=g.nodes[i];if(t.op!='I')calc_into(v[i],t.op,v[t.a],v[t.b]);}store.init(v);evaluated=v.size()-in.size();valid=true;}
 void update(const std::vector<std::pair<S,Rat>>&edits,int threads=1,S cutoff=64){if(!valid)throw std::logic_error("invalid state");if(threads<1||threads>64||!cutoff)throw std::invalid_argument("policy");for(S j=0;j<edits.size();++j)if(edits[j].first>=g.inputs.size()||(j&&edits[j-1].first>=edits[j].first))throw std::invalid_argument("edits");valid=false;evaluated=0;scratch_peak=0;for(auto&e:edits){S i=g.inputs[e.first];if(!store.equal(i,e.second)){store.set(i,e.second);for(S c:g.children[i])mark(c);}}
 auto calc_node=[&](S i){auto t=g.nodes[i];return store.calc_node(t);};auto commit=[&](S i,const Rat&r){pending[i]=0;if(!store.equal(i,r)){store.set(i,r);for(S c:g.children[i])mark(c);}};
 while(!heap.empty()){std::pop_heap(heap.begin(),heap.end(),std::greater<S>());S d=heap.back();heap.pop_back();auto&b=buckets[d];evaluated+=b.size();if(threads>1&&b.size()>=cutoff){std::vector<Rat>tmp(b.size());scratch_peak=std::max(scratch_peak,tmp.capacity()*sizeof(Rat));std::exception_ptr error;
 #pragma omp parallel for num_threads(threads) schedule(static)
 for(S j=0;j<b.size();++j)try{tmp[j]=calc_node(b[j]);}catch(...){
 #pragma omp critical(u36_error)
 {if(!error)error=std::current_exception();}}
 if(error)std::rethrow_exception(error);for(S j=0;j<b.size();++j)commit(b[j],tmp[j]);}else for(S i:b)commit(i,calc_node(i));b.clear();}valid=true;}
 void compact(){if(!valid)throw std::logic_error("invalid state");store.compact();}
};

}
