#pragma once
#include <gmpxx.h>
#include <cstdint>
#include <climits>
#include <numeric>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>
#include <algorithm>
#include <queue>
#include <atomic>
#include <type_traits>
#include <string>
#include <exception>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace u36 { struct Access; }
namespace u34 {
using I=__int128_t; using U=__uint128_t; using Q=mpq_class; using Z=mpz_class; using S=size_t;
static_assert(sizeof(long)==8 && sizeof(void*)==8,"LP64 required");
constexpr uint64_t cap=INT64_MAX;
inline U mag(I n){return n<0?U(-(n+1))+1:U(n);}
inline U gcd(U a,U b){while(b){if(a<=UINT64_MAX&&b<=UINT64_MAX)return std::gcd(uint64_t(a),uint64_t(b));U r=a%b;a=b;b=r;}return a;}
inline Z z128(U x){Z z;mpz_import(z.get_mpz_t(),1,-1,sizeof x,0,0,&x);return z;}
// Canonical small rational: signed symmetric 63-bit numerator, positive 63-bit denominator.
// d==0 tags an owned GMP allocation; zero itself is {0,1}.
class Rat {
 friend struct u36::Access;
 union {int64_t n; Q* p;}; uint64_t d;
 Rat(int64_t a,uint64_t b):n(a),d(b){}
 static Rat wide(Q q){Rat r;r.p=new Q(std::move(q));r.d=0;return r;}
 static Rat normalized(I a,U b){if(!b)throw std::domain_error("zero denominator");if(!a)return Rat();U x=mag(a);if(b!=1){U g=gcd(x,b);x/=g;b/=g;}if(x<=cap&&b<=cap)return Rat(a<0?-int64_t(x):int64_t(x),uint64_t(b));Z z=z128(x);if(a<0)z=-z;Q q(z,z128(b));return wide(std::move(q));}
public:
 Rat():n(0),d(1){} ~Rat(){if(!d)delete p;}
 Rat(const Rat& r):n(0),d(r.d){if(d)n=r.n;else p=new Q(*r.p);}
 Rat(Rat&& r)noexcept:n(0),d(r.d){if(d)n=r.n;else{p=r.p;r.n=0;r.d=1;}}
 Rat&operator=(Rat r)noexcept{swap(r);return *this;}
 void swap(Rat&r)noexcept{if(this==&r)return;Rat t(std::move(r));// moved-from wide is reset; small never owns
 r.d=d;if(d)r.n=n;else r.p=p;d=t.d;if(d)n=t.n;else{p=t.p;t.n=0;t.d=1;}}
 private:
 static Rat canonical(Q q){auto a=mpq_numref(q.get_mpq_t());auto b=mpq_denref(q.get_mpq_t());if(mpz_fits_slong_p(a)&&mpz_fits_ulong_p(b)&&mpz_get_si(a)!=INT64_MIN&&mpz_get_ui(b)<=cap)return Rat(mpz_get_si(a),mpz_get_ui(b));return wide(std::move(q));}
public:
 static Rat from(Q q){if(mpz_sgn(mpq_denref(q.get_mpq_t()))==0)throw std::domain_error("zero denominator");q.canonicalize();return canonical(std::move(q));}
 bool small()const{return d!=0;} Q exact()const{return d?Q(long(n),static_cast<unsigned long>(d)):*p;}
 bool operator==(const Rat&r)const{if(d&&r.d)return n==r.n&&d==r.d;if(!d&&!r.d)return *p==*r.p;return false;} // canonical representation means wide never fits small
 static Rat calc(char op,const Rat&a,const Rat&b){if(a.d&&b.d){I x=a.n,y=b.n;U ad=a.d,bd=b.d;if(op=='+'||op=='-'){if(ad==bd)return normalized(op=='+'?x+y:x-y,ad);I l=x*I(bd),r=y*I(ad);return normalized(op=='+'?l+r:l-r,ad*bd);}if(op=='*')return normalized(x*y,ad*bd);if(op=='/'){if(!y)throw std::domain_error("divide by zero");I l=x*I(bd);return normalized(y<0?-l:l,ad*mag(y));}throw std::invalid_argument("op");}
 Q tx,ty,r;if(a.d)tx=a.exact();if(b.d)ty=b.exact();const Q&x=a.d?tx:*a.p;const Q&y=b.d?ty:*b.p;switch(op){case '+':r=x+y;break;case '-':r=x-y;break;case '*':r=x*y;break;case '/':if(y==0)throw std::domain_error("divide by zero");r=x/y;break;default:throw std::invalid_argument("op");}return canonical(std::move(r));}
};
static_assert(sizeof(Rat)==16,"compact layout");
inline Q calcq(char op,const Q&a,const Q&b){Q r;switch(op){case '+':r=a+b;break;case '-':r=a-b;break;case '*':r=a*b;break;case '/':if(b==0)throw std::domain_error("divide by zero");r=a/b;break;default:throw std::invalid_argument("op");}return r;}
inline Rat calc(char op,const Rat&a,const Rat&b){return Rat::calc(op,a,b);}inline Q calc(char op,const Q&a,const Q&b){return calcq(op,a,b);}
inline void calc_into(Rat&o,char op,const Rat&a,const Rat&b){o=Rat::calc(op,a,b);}
inline void calc_into(Q&o,char op,const Q&a,const Q&b){auto z=o.get_mpq_t();auto x=a.get_mpq_t();auto y=b.get_mpq_t();switch(op){case '+':mpq_add(z,x,y);break;case '-':mpq_sub(z,x,y);break;case '*':mpq_mul(z,x,y);break;case '/':if(mpq_sgn(y)==0)throw std::domain_error("divide by zero");mpq_div(z,x,y);break;default:throw std::invalid_argument("op");}}
struct Node{char op;S a=0,b=0;};
class Graph {public:const std::vector<Node> nodes;std::vector<S> inputs;std::vector<std::vector<S>> children,levels;explicit Graph(std::vector<Node> ns):nodes(std::move(ns)),children(nodes.size()){if(nodes.empty())throw std::invalid_argument("empty");std::vector<S> depth(nodes.size());for(S i=0;i<nodes.size();++i){auto t=nodes[i];if(t.op=='I'){inputs.push_back(i);continue;}if(t.a>=i||t.b>=i||std::string("+-*/").find(t.op)==std::string::npos)throw std::invalid_argument("node");children[t.a].push_back(i);if(t.a!=t.b)children[t.b].push_back(i);depth[i]=1+std::max(depth[t.a],depth[t.b]);if(levels.size()<depth[i])levels.resize(depth[i]);levels[depth[i]-1].push_back(i);}}};
template<class T>class Engine{const Graph& g;std::vector<T>v;std::vector<unsigned char>pending;std::vector<S>heap;bool valid=false;public:S evaluated=0;explicit Engine(const Graph& graph):g(graph),v(g.nodes.size()),pending(g.nodes.size()){heap.reserve(v.size());}Engine(Graph&&)=delete;
const T&value(S i)const{if(!valid)throw std::logic_error("invalid state");return v.at(i);}bool ready()const{return valid;}
void full(const std::vector<T>&in,int threads=1,S cutoff=64){if(in.size()!=g.inputs.size()||threads<1||threads>64||!cutoff)throw std::invalid_argument("input or threads");valid=false;std::fill(pending.begin(),pending.end(),0);heap.clear();evaluated=v.size()-in.size();for(S i=0;i<in.size();++i)v[g.inputs[i]]=in[i];auto run=[&](S i){auto t=g.nodes[i];calc_into(v[i],t.op,v[t.a],v[t.b]);};if(threads==1){for(S i=0;i<v.size();++i)if(g.nodes[i].op!='I')run(i);}else{std::atomic<bool>failed{false};std::exception_ptr error;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) shared(error,failed)
#endif
{for(auto&level:g.levels){if(level.size()>=cutoff){
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
for(S k=0;k<level.size();++k){if(!failed.load(std::memory_order_relaxed))try{run(level[k]);}catch(...){
#ifdef _OPENMP
#pragma omp critical(u34_error)
#endif
{if(!error)error=std::current_exception();failed.store(true,std::memory_order_relaxed);}}}}else{
#ifdef _OPENMP
#pragma omp single
#endif
{if(!failed.load())try{for(S i:level)run(i);}catch(...){error=std::current_exception();failed.store(true);}}}}}
if(error)std::rethrow_exception(error);}valid=true;}
void update(const std::vector<std::pair<S,T>>&edits){if(!valid)throw std::logic_error("invalid state");for(S j=0;j<edits.size();++j)if(edits[j].first>=g.inputs.size()||(j&&edits[j-1].first>=edits[j].first))throw std::invalid_argument("edits");valid=false;evaluated=0;auto mark=[&](S i){if(!pending[i]){pending[i]=1;heap.push_back(i);std::push_heap(heap.begin(),heap.end(),std::greater<S>());}};for(auto&e:edits){S i=g.inputs[e.first];if(!(v[i]==e.second)){v[i]=e.second;for(S c:g.children[i])mark(c);}}T r;while(!heap.empty()){std::pop_heap(heap.begin(),heap.end(),std::greater<S>());S i=heap.back();heap.pop_back();pending[i]=0;auto t=g.nodes[i];calc_into(r,t.op,v[t.a],v[t.b]);++evaluated;if(!(r==v[i])){std::swap(v[i],r);for(S c:g.children[i])mark(c);}}valid=true;}
S small_count()const{if(!valid)throw std::logic_error("invalid state");S c=0;if constexpr(std::is_same_v<T,Rat>)for(auto&x:v)c+=x.small();return c;}
};
}
