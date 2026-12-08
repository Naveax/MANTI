#include "rational34.hpp"
#include "dyad33.hpp"
#include <random>
#include <iostream>
#include <cassert>
using namespace u34;
Q gen(std::mt19937_64&r,int profile){long a=long(r()%2001)-1000;long d=1+long(r()%97);if(profile==0)d=1;if(profile==1)d=1L<<(r()%8);if(profile==3){Z z=a;z<<=128+r()%384;z+=r();Q q(z,Z(d));q.canonicalize();return q;}Q q(a,d);q.canonicalize();return q;}
std::vector<Node> graph(S n,S ni,int shape){std::vector<Node>v(ni,{'I'});std::mt19937_64 r(34002+shape);for(S i=ni;i<n;i++){S a=r()%ni,b=r()%ni;char op="+-*"[r()%3];if(shape==1&&i>=2*ni){a=ni+r()%(i-ni);if(i%5==0)a=r()%ni;}if(shape==2&&i%32!=0&&i>ni){a=i-1;op=i%5==0?'*':'+';}if(i%13==0){op='/';a=r()%ni;b=0;}v.push_back({op,a,b});}return v;}
std::vector<Rat> convert(const std::vector<Q>&x){std::vector<Rat>v;for(auto&q:x)v.push_back(Rat::from(q));return v;}
void check(const Engine<Rat>&a,const Engine<Q>&b,S n){for(S i=0;i<n;i++)assert(a.value(i).exact()==b.value(i));}
int main(){std::mt19937_64 r(34003);S cnt=0,frames=0,compat=0,errors=0;for(int p=0;p<4;p++)for(int sh=0;sh<3;sh++){Graph g(graph(1027,64,sh));Engine<Rat>a(g);Engine<Q>b(g);std::vector<Q>in(64);for(auto&x:in)x=gen(r,p);in[0]=p==0?Q(1):p==1?Q(2):Q(3,7);b.full(in);for(int t=1;t<=4;t++){a.full(convert(in),t,16);check(a,b,g.nodes.size());cnt+=g.nodes.size();frames++;}for(int j=0;j<40;j++){S k=1+r()%63;Q x=gen(r,p);in[k]=x;b.full(in);a.update({{k,Rat::from(x)}});check(a,b,g.nodes.size());cnt+=g.nodes.size();frames++;}try{a.update({{64,Rat()}});assert(false);}catch(const std::invalid_argument&){errors++;}check(a,b,g.nodes.size());cnt+=g.nodes.size();}
// V33 dyadic operations, exact semantics and canonical conversion.
for(int i=0;i<4000;i++){u33::D a(Z(long(r()%200000)-100000),r()%100),b(Z(long(r()%200000)-100000),r()%100),o;char op="+-*H"[r()%4];unsigned shift=r()%100;u33::evaluate(o,op,a,b,shift,true);auto q=[](const u33::D&d){Z den=1;den<<=d.s;Q q(d.n,den);q.canonicalize();return q;};Q x=q(a),y=q(b);if(op=='H'){Z z=1;z<<=shift;y=Q(z);op='/';}assert(Rat::calc(op,Rat::from(x),Rat::from(y)).exact()==q(o));compat++;}
// Million-bit numerator product and downgrade, independent GMP.
Z z=1;z<<=1048575;z+=17;Q x(z,3);x.canonicalize();Rat a=Rat::from(x),b=Rat::calc('*',a,a);assert(b.exact()==x*x);assert(Rat::calc('/',b,b).small());assert(Rat::calc('-',b,b).exact()==0);cnt+=3;
for(int t=1;t<=4;t++){Graph g({{'I'},{'I'},{'/',0,1},{'+',2,0}});Engine<Rat> e(g);e.full({Rat::from(Q(1)),Rat::from(Q(1))},t,1);try{e.update({{1,Rat()}});assert(false);}catch(const std::domain_error&){errors++;}assert(!e.ready());try{e.full({Rat::from(Q(1)),Rat()},t,1);assert(false);}catch(const std::domain_error&){errors++;}assert(!e.ready());e.full({Rat::from(Q(2)),Rat::from(Q(1))},t,1);assert(e.value(3).exact()==4);cnt++;}
std::cout<<"{\"graph_comparisons\":"<<cnt<<",\"frames\":"<<frames<<",\"v33_compatibility\":"<<compat<<",\"rejections\":"<<errors<<",\"mismatches\":0}\n";return 0;}
