#pragma once
#include "dag43.hpp"
#include "contacts46.hpp"
#include "rational34.hpp"
#include <type_traits>
namespace u46 {
using Q=mpq_class; using R=u34::Rat; using S=size_t; using Z=mpz_class;
using V=std::vector<Q>;
enum class Op {Input,Add,Sub,Mul,Div,Affine,Compose,IntChain,Physics,Contact};
struct Node {Op op; S a=0,b=0; unsigned depth=1; contact46::Mode contact_mode=contact46::Mode::SweepX;};
struct Stats {S executed=0,reused=0,affine=0,compose=0,integer=0,physics=0,contacts=0;};
inline Q canonical(Q q){if(mpz_sgn(mpq_denref(q.get_mpq_t()))==0)throw std::domain_error("zero denominator");q.canonicalize();return q;}
template<class T>T make(Q q){if constexpr(std::is_same_v<T,R>)return R::from(std::move(q));else return canonical(std::move(q));}
template<class T>Q exact(const T&x){if constexpr(std::is_same_v<T,R>)return x.exact();else return x;}
template<class T> class Graph {
 using B=std::vector<T>;using P=std::shared_ptr<const B>;
 struct Step {S id;Node t;};
 std::vector<Step> plan;std::vector<S> out,shapes;std::vector<P> cache;S inputs;bool int_backend;int threads;S cutoff;Stats last{};
 static void calc(T&z,char op,const T&a,const T&b){u34::calc_into(z,op,a,b);}
 template<class F> void parallel(S n,F f)const{
  if(threads==1||n<cutoff){for(S i=0;i<n;i++)f(i);return;}
  std::atomic<bool> failed{false};std::exception_ptr error;
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(S i=0;i<n;i++){if(!failed.load(std::memory_order_relaxed)){try{f(i);}catch(...){
   #pragma omp critical(u45_exception)
   {if(!error)error=std::current_exception();}failed.store(true,std::memory_order_relaxed);}}}
  if(error)std::rethrow_exception(error);
 }
 B affine(const B&p,const B&m)const{B z(p.size());parallel(p.size()/3,[&](S j){S i=j*3;T tmp;for(S r=0;r<3;r++){auto&v=z[i+r];v=m[4*r+3];for(S k=0;k<3;k++){calc(tmp,'*',m[4*r+k],p[i+k]);calc(v,'+',v,tmp);}}});return z;}
 // Matrix composition B*A: affine row-major 3x4, implicit bottom row 0,0,0,1.
 static B compose(const B&a,const B&b){B z(12);T tmp;for(S r=0;r<3;r++)for(S c=0;c<4;c++){auto&v=z[4*r+c];if(c==3)v=b[4*r+3];for(S k=0;k<3;k++){calc(tmp,'*',b[4*r+k],a[4*k+c]);calc(v,'+',v,tmp);}}return z;}
 // Semi-implicit Euler for unit-mass independent Duffing oscillators.
 // state=[x0,v0,x1,v1,...], params=[linear stiffness,cubic stiffness,damping,dt].
 B physics(const B&a,const B&b)const{B z(a.size());parallel(a.size()/2,[&](S i){
  const T&x=a[2*i];const T&v=a[2*i+1];T f,t,w;
  calc(f,'*',x,x);calc(f,'*',f,b[1]);calc(f,'+',f,b[0]);calc(f,'*',f,x);
  calc(t,'*',b[2],v);calc(f,'+',f,t);calc(t,'*',b[3],f);
  calc(w,'-',v,t);calc(t,'*',b[3],w);calc(z[2*i],'+',x,t);z[2*i+1]=std::move(w);
 });return z;}
 B evaluate(const Node&t,const B&a,const B&b,Stats&s)const{switch(t.op){case Op::Contact:{s.contacts++;V p;p.reserve(a.size());for(auto& x:a)p.push_back(exact(x));auto result=contact46::run(std::move(p),exact(b[0]),exact(b[1]),t.contact_mode,t.depth);B z;z.reserve(a.size());for(auto& x:result.force)z.push_back(make<T>(std::move(x)));return z;}case Op::Physics:s.physics++;return physics(a,b);case Op::Affine:s.affine++;return affine(a,b);case Op::Compose:s.compose++;return compose(a,b);case Op::IntChain:{s.integer++;u43::V x(a.size()),y(b.size());for(S i=0;i<a.size();i++){Q p=exact(a[i]),q=exact(b[i]);if(p.get_den()!=1||q.get_den()!=1)throw std::domain_error("integer chain requires integers");x[i]=p.get_num();y[i]=q.get_num();}std::vector<u43::Node> ns(2,{u43::Op::Input});for(unsigned j=0;j<t.depth;j++)ns.push_back({u43::Op::Chain,ns.size()-1-(j==0),1});u43::Graph g(std::move(ns),{S(t.depth)+1},2,a.size(),true,int_backend,false);g.run({std::move(x),std::move(y)});B z(a.size());auto&v=g.output(0);for(S i=0;i<a.size();i++)z[i]=make<T>(Q(v[i]));return z;}default:break;}char op;switch(t.op){case Op::Add:op='+';break;case Op::Sub:op='-';break;case Op::Mul:op='*';break;case Op::Div:op='/';break;default:throw std::logic_error("op");}B z(a.size());parallel(a.size(),[&](S i){calc(z[i],op,a[i],b[i]);});return z;}
 public:
 Graph(const std::vector<Node>&ns,std::vector<S> outputs,std::vector<S> input_shapes,bool fuse=true,bool backend=true,int workers=1,S threshold=64):out(std::move(outputs)),shapes(std::move(input_shapes)),inputs(shapes.size()),int_backend(backend),threads(workers),cutoff(threshold){if(threads<1||threads>64||!cutoff)throw std::invalid_argument("threads or cutoff");if(!inputs||inputs>ns.size()||out.empty())throw std::invalid_argument("shape");std::vector<S>uses(ns.size());std::vector<bool>needed(ns.size()),skip(ns.size());for(S i=0;i<ns.size();i++){auto t=ns[i];if(i<inputs){if(t.op!=Op::Input)throw std::invalid_argument("input prefix");continue;}if(t.op<Op::Add||t.op>Op::Contact||t.a>=i||t.b>=i)throw std::invalid_argument("node");S a=shapes[t.a],b=shapes[t.b];if(t.op==Op::Contact){if(a%3||b!=2||!t.depth||t.depth>1024||t.contact_mode<contact46::Mode::Brute||t.contact_mode>contact46::Mode::Grid)throw std::invalid_argument("contact shape");}else if(t.op==Op::Physics){if(a%2||b!=4)throw std::invalid_argument("physics shape");}else if(t.op==Op::Affine){if(a%3||b!=12)throw std::invalid_argument("affine shape");}else if(t.op==Op::Compose){if(a!=12||b!=12)throw std::invalid_argument("matrix shape");}else if(a!=b)throw std::invalid_argument("binary shape");if(t.op==Op::IntChain&&(!t.depth||t.depth>4096))throw std::invalid_argument("depth");shapes.push_back(a);}for(S i:out){if(i>=ns.size())throw std::invalid_argument("output");needed[i]=true;uses[i]++;}for(S i=ns.size();i-->inputs;)if(needed[i]){auto t=ns[i];needed[t.a]=needed[t.b]=true;uses[t.a]++;uses[t.b]++;}
 // Build affine groups backwards, then emit in original topological order.
 std::vector<std::vector<S>> mats(ns.size());std::vector<S>base(ns.size());for(S i=ns.size();i-->inputs;)if(needed[i]&&!skip[i]&&ns[i].op==Op::Affine){auto t=ns[i];base[i]=t.a;mats[i].push_back(t.b);while(fuse&&base[i]>=inputs&&uses[base[i]]==1&&ns[base[i]].op==Op::Affine){S j=base[i];skip[j]=true;mats[i].push_back(ns[j].b);base[i]=ns[j].a;}std::reverse(mats[i].begin(),mats[i].end());}
 for(S i=inputs;i<ns.size();i++)if(needed[i]&&!skip[i]){auto t=ns[i];if(t.op==Op::Affine){S m=mats[i][0];for(S k=1;k<mats[i].size();k++){S id=shapes.size();shapes.push_back(12);plan.push_back({id,{Op::Compose,m,mats[i][k]}});m=id;}t.a=base[i];t.b=m;}plan.push_back({i,t});}cache.resize(shapes.size());}
 const Stats& run(const std::vector<V>&in,bool incremental=true){if(in.size()!=inputs)throw std::invalid_argument("input count");auto next=cache;std::vector<bool>changed(cache.size());Stats s;for(S i=0;i<inputs;i++){if(in[i].size()!=shapes[i])throw std::invalid_argument("input size");B x;x.reserve(in[i].size());for(auto&q:in[i])x.push_back(make<T>(q));if(!incremental||!next[i]||*next[i]!=x){next[i]=std::make_shared<const B>(std::move(x));changed[i]=true;}}for(auto&p:plan){auto t=p.t;if(!incremental||!next[p.id]||changed[t.a]||changed[t.b]){B x=evaluate(t,*next[t.a],*next[t.b],s);s.executed++;if(!incremental||!next[p.id]||*next[p.id]!=x){next[p.id]=std::make_shared<const B>(std::move(x));changed[p.id]=true;}}else s.reused++;}cache.swap(next);last=s;return last;}
 V output(S index)const{auto p=cache[out.at(index)];if(!p)throw std::logic_error("not ready");V z;z.reserve(p->size());for(auto&x:*p)z.push_back(exact(x));return z;}
 S steps()const{return plan.size();}S cached_inline_bytes()const{S n=0;for(auto&p:cache)if(p)n+=p->capacity()*sizeof(T);return n;}
};
}
