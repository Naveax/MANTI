#pragma once
#include <gmpxx.h>
#include <vector>
#include <queue>
#include <stdexcept>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <utility>
namespace u33 {
using Z=mpz_class; using S=size_t;
// Canonical signed numerator / 2^scale; cap is a resource policy, not a mantissa limit.
constexpr unsigned scale_limit=1048576;
struct D {
 Z n; unsigned s=0;
 D()=default; D(Z x,unsigned e=0):n(std::move(x)),s(e){if(s>scale_limit)throw std::invalid_argument("scale limit");normalize();}
 void normalize(){if(n==0){s=0;return;} if(s){unsigned k=std::min<mp_bitcnt_t>(s,mpz_scan1(n.get_mpz_t(),0));if(k){mpz_tdiv_q_2exp(n.get_mpz_t(),n.get_mpz_t(),k);s-=k;}}}
 bool operator==(const D&b)const{return s==b.s&&n==b.n;}
 S magnitude_bits()const{return n==0?0:mpz_sizeinbase(n.get_mpz_t(),2);}
};
inline void evaluate(D& o,char op,const D&a,const D&b,unsigned shift,bool fast){
 if(op=='H'){if(shift>scale_limit-a.s)throw std::overflow_error("scale limit");o.n=a.n;o.s=a.s+shift;o.normalize();return;}
 unsigned e=op=='*'?0:std::max(a.s,b.s);
 if(op=='*'){if(b.s>scale_limit-a.s)throw std::overflow_error("scale limit");e=a.s+b.s;}
 if(fast && mpz_fits_slong_p(a.n.get_mpz_t()) && mpz_fits_slong_p(b.n.get_mpz_t())){
  long x=a.n.get_si(),y=b.n.get_si(); __int128 r=0;
  if(op=='*')r=(__int128)x*y;
  else if(e-a.s<=62&&e-b.s<=62){__int128 A=(__int128)x*((__int128)1<<(e-a.s)),B=(__int128)y*((__int128)1<<(e-b.s));r=op=='+'?A+B:A-B;}
  else goto wide;
  if(r>=std::numeric_limits<long>::min()&&r<=std::numeric_limits<long>::max()){o.n=(long)r;o.s=e;o.normalize();return;}
 }
 wide:
 if(op=='*')mpz_mul(o.n.get_mpz_t(),a.n.get_mpz_t(),b.n.get_mpz_t());
 else if(a.s==b.s){if(op=='+')mpz_add(o.n.get_mpz_t(),a.n.get_mpz_t(),b.n.get_mpz_t());else mpz_sub(o.n.get_mpz_t(),a.n.get_mpz_t(),b.n.get_mpz_t());}
 else {Z x=a.n,y=b.n;mpz_mul_2exp(x.get_mpz_t(),x.get_mpz_t(),e-a.s);mpz_mul_2exp(y.get_mpz_t(),y.get_mpz_t(),e-b.s);if(op=='+')mpz_add(o.n.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());else mpz_sub(o.n.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());}
 o.s=e;o.normalize();
}
struct Node{char op;S a=0,b=0;unsigned shift=0;};
struct Graph{
 std::vector<Node> nodes;std::vector<S> inputs;std::vector<std::vector<S>> children;
 explicit Graph(std::vector<Node> ns):nodes(std::move(ns)),children(nodes.size()){
 if(nodes.empty())throw std::invalid_argument("empty");for(S i=0;i<nodes.size();++i){auto t=nodes[i];if(t.op=='I'){inputs.push_back(i);continue;}if(t.op!='+'&&t.op!='-'&&t.op!='*'&&t.op!='H')throw std::invalid_argument("op");if(t.a>=i||(t.op!='H'&&t.b>=i)||t.shift>scale_limit)throw std::invalid_argument("dependency or shift");children[t.a].push_back(i);if(t.op!='H'&&t.a!=t.b)children[t.b].push_back(i);}}
};
struct Engine{
 const Graph&g;bool fast,ready=false;std::vector<D> v;std::vector<unsigned char> queued;std::vector<S> heap;D scratch;S evaluated=0,changed=0;bool switched=false;
 explicit Engine(const Graph& graph,bool native=false):g(graph),fast(native),v(g.nodes.size()),queued(g.nodes.size()){heap.reserve(g.nodes.size());}
 void calc(S i,D&out){auto t=g.nodes[i];evaluate(out,t.op,v[t.a],v[t.op=='H'?t.a:t.b],t.shift,fast);}
 // Full snapshot, validated before mutation. Resource/arithmetic failure invalidates cached state.
 void full(const std::vector<D>&in){if(in.size()!=g.inputs.size())throw std::invalid_argument("input count");ready=false;std::fill(queued.begin(),queued.end(),0);heap.clear();evaluated=changed=0;switched=false;S j=0;for(S i=0;i<v.size();i++){if(g.nodes[i].op=='I')v[i]=in[j++];else{calc(i,v[i]);evaluated++;}}ready=true;}
 // Explicit changed input indices, unique; threshold 0..100 = processed nodes before scan, 101 = heap only.
 void update(const std::vector<std::pair<S,D>>& edits,unsigned threshold=101){
 if(!ready)throw std::logic_error("uninitialized");if(threshold>101)throw std::invalid_argument("threshold");for(S j=0;j<edits.size();j++){if(edits[j].first>=g.inputs.size()||(j&&edits[j-1].first>=edits[j].first))throw std::invalid_argument("input indices must increase");}
 evaluated=changed=0;switched=false;if(edits.empty())return;ready=false;heap.clear(); // queued clean after successful prior update
 auto mark=[&](S i){if(!queued[i]){queued[i]=1;if(!switched){heap.push_back(i);std::push_heap(heap.begin(),heap.end(),std::greater<S>());}}};
 for(auto& e:edits){S i=g.inputs[e.first];if(!(v[i]==e.second)){v[i]=e.second;for(S c:g.children[i])mark(c);}}
 auto visit=[&](S i){queued[i]=0;calc(i,scratch);evaluated++;if(!(scratch==v[i])){std::swap(scratch,v[i]);changed++;for(S c:g.children[i])mark(c);}};
 S limit=(v.size()/100)*threshold+((v.size()%100)*threshold)/100;
 while(!heap.empty()){if(threshold<=100&&evaluated>=limit){S start=heap.front();switched=true;heap.clear();for(S i=start;i<v.size();i++)if(queued[i])visit(i);break;}std::pop_heap(heap.begin(),heap.end(),std::greater<S>());S i=heap.back();heap.pop_back();visit(i);}ready=true;
 }
 const D& value(S i)const{if(!ready)throw std::logic_error("invalid state");return v.at(i);}
};
}
