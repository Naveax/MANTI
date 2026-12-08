#pragma once
#include "engine42.hpp"
#include <algorithm>
#include <memory>
#include <limits>
#include <climits>
namespace u43 {
using V=std::vector<mpz_class>; using P=std::shared_ptr<const V>;
enum class Op {Input, Add, Sub, Mul, Div, Chain};
struct Node {Op op; size_t a=0,b=0;};
struct Step {size_t id,a,b; unsigned depth; Op op;};
struct Stats {size_t executed=0, reused=0, native=0, packed=0, wide_packed=0, gmp=0;};
class Graph {
 std::vector<Node> nodes; std::vector<size_t> outputs; std::vector<Step> plan; std::vector<P> cache; size_t inputs,n; bool use_v42,profile; size_t budget; Stats last{};
 template<class T> V narrow(const V&a,const V&b,unsigned bits,unsigned depth,Stats&s) const {std::vector<T>x(n),y(n);for(size_t i=0;i<n;i++){x[i]=T(a[i].get_ui());y[i]=T(b[i].get_ui());}u42::NarrowPlan<T> p(std::move(x),std::move(y),bits,depth,profile,budget);p.run();if(p.packed_selected())s.packed++;else s.native++;auto r=p.output();V z(n);for(size_t i=0;i<n;i++)mpz_set_ui(z[i].get_mpz_t(),r[i]);return z;}
 V evaluate(const Step&t,const V&a,const V&b,Stats&s)const{
  if(t.op==Op::Chain && use_v42 && n){unsigned bits=0;bool eligible=true;for(size_t i=0;i<n;i++){if(a[i]<0||b[i]<0){eligible=false;break;}auto w=std::max(mpz_sizeinbase(a[i].get_mpz_t(),2),mpz_sizeinbase(b[i].get_mpz_t(),2));if(w>1048576){eligible=false;break;}bits=std::max(bits,unsigned(w));}if(eligible){if(bits<=8)return narrow<uint8_t>(a,b,bits,t.depth,s);if(bits<=16)return narrow<uint16_t>(a,b,bits,t.depth,s);if(bits<=32)return narrow<uint32_t>(a,b,bits,t.depth,s);if(bits<=62)return narrow<uint64_t>(a,b,bits,t.depth,s);if(u42::select_profile(u42::wide_profiles,bits,n,t.depth,budget,profile)){u42::WidePlan p(a,b,bits,t.depth,true,budget);p.run();s.wide_packed++;return p.output();}}}
  s.gmp++;V z(n);for(size_t i=0;i<n;i++){switch(t.op){case Op::Add:z[i]=a[i]+b[i];break;case Op::Sub:z[i]=a[i]-b[i];break;case Op::Mul:z[i]=a[i]*b[i];break;case Op::Div:if(b[i]==0)throw std::domain_error("zero divisor");mpz_tdiv_q(z[i].get_mpz_t(),a[i].get_mpz_t(),b[i].get_mpz_t());break;case Op::Chain:z[i]=a[i];for(unsigned j=0;j<t.depth;j++){mpz_mul_ui(z[i].get_mpz_t(),z[i].get_mpz_t(),3);mpz_add(z[i].get_mpz_t(),z[i].get_mpz_t(),b[i].get_mpz_t());mpz_fdiv_q_2exp(z[i].get_mpz_t(),z[i].get_mpz_t(),2);}break;default:throw std::logic_error("invalid op");}}return z;
 }
 public:
 Graph(std::vector<Node> ns,std::vector<size_t> out,size_t count,size_t size,bool fuse=true,bool backend=false,bool measured=false,size_t packed_budget=SIZE_MAX):nodes(std::move(ns)),outputs(std::move(out)),cache(nodes.size()),inputs(count),n(size),use_v42(backend),profile(measured),budget(packed_budget){static_assert(sizeof(unsigned long)>=8,"LP64 required");if(inputs>nodes.size()||outputs.empty())throw std::invalid_argument("graph shape");std::vector<size_t> uses(nodes.size());std::vector<bool> needed(nodes.size()),skip(nodes.size());for(size_t i=0;i<nodes.size();i++){auto t=nodes[i];if(i<inputs){if(t.op!=Op::Input)throw std::invalid_argument("input prefix");}else if(t.op<Op::Add||t.op>Op::Chain||t.a>=i||t.b>=i)throw std::invalid_argument("topological order/op");}for(auto i:outputs){if(i>=nodes.size())throw std::invalid_argument("output");needed[i]=true;uses[i]++;}for(size_t i=nodes.size();i-->inputs;)if(needed[i]){auto t=nodes[i];needed[t.a]=needed[t.b]=true;uses[t.a]++;uses[t.b]++;}for(size_t i=nodes.size();i-->inputs;)if(needed[i]&&!skip[i]){auto t=nodes[i];Step p{i,t.a,t.b,1,t.op};if(fuse&&t.op==Op::Chain){while(p.a>=inputs&&uses[p.a]==1&&nodes[p.a].op==Op::Chain&&nodes[p.a].b==p.b&&p.depth<UINT_MAX){skip[p.a]=true;p.a=nodes[p.a].a;p.depth++;}}plan.push_back(p);}std::reverse(plan.begin(),plan.end());}
 // Copy only handles; a failed operation never commits a partially updated graph.
 const Stats& run(const std::vector<V>& in,bool incremental=true){if(in.size()!=inputs)throw std::invalid_argument("input count");for(auto&x:in)if(x.size()!=n)throw std::invalid_argument("batch shape");auto next=cache;std::vector<bool> changed(nodes.size());Stats s;for(size_t i=0;i<inputs;i++){if(!incremental||!next[i]||*next[i]!=in[i]){next[i]=std::make_shared<const V>(in[i]);changed[i]=true;}}for(auto&t:plan){if(!incremental||!next[t.id]||changed[t.a]||changed[t.b]){auto v=evaluate(t,*next[t.a],*next[t.b],s);s.executed++;if(!incremental||!next[t.id]||*next[t.id]!=v){next[t.id]=std::make_shared<const V>(std::move(v));changed[t.id]=true;}}else s.reused++;}cache.swap(next);last=s;return last;}
 const V& output(size_t index)const{auto i=outputs.at(index);if(!cache[i])throw std::logic_error("not evaluated");return *cache[i];}
 size_t steps()const{return plan.size();}
};
}
