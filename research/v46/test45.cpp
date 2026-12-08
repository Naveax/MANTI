#include "graph45.hpp"
#include <iostream>
#include <random>
using namespace u45;
V reference(V a,const V& b){for(S j=0;j<a.size();j+=2){Q x=a[j],v=a[j+1];Q force=b[0]*x+b[1]*x*x*x+b[2]*v;Q w=v-b[3]*force;a[j]=x+b[3]*w;a[j+1]=w;}return a;}
int main(){std::mt19937_64 rng(4501);S checks=0,frames=0,rollback=0;for(unsigned p=0;p<3;p++)for(int threads=1;threads<=4;threads++){
 S n=67;std::vector<Node> nodes={{Op::Input},{Op::Input},{Op::Input},{Op::Physics,0,1},{Op::Physics,3,1},{Op::Div,4,2}};
 Graph<R> r(nodes,{3,4,5},{2*n,4,2*n},true,true,threads,1);Graph<Q> q(nodes,{3,4,5},{2*n,4,2*n},true,true,threads,1);
 V a(2*n),b={Q(1,4),Q(1,16),Q(1,8),Q(1,16)},den(2*n,Q(1));for(auto& x:a){x=Q(long(rng()%17)-8, p?7:1);x.canonicalize();if(p==2){Z d=Z(1)<<129;x+=Q(d+1,d);}}
 for(int f=0;f<12;f++){if(f%3==0)a[rng()%a.size()]+=Q(1,8);if(f%3==1){b[2]=Q(f+1,32);b[2].canonicalize();}r.run({a,b,den});q.run({a,b,den});V x=reference(a,b),y=reference(x,b);for(S k=0;k<3;k++){const V& expected=k==0?x:y;if(r.output(k)!=expected||q.output(k)!=expected)throw std::runtime_error("physics mismatch");checks+=4*n;}frames++;if(f%3==0){auto old=r.output(2);auto bad=den;bad[rng()%bad.size()]=0;try{r.run({a,b,bad});throw std::logic_error("missing rejection");}catch(const std::domain_error&){}if(r.output(2)!=old)throw std::runtime_error("rollback");rollback++;}}
 } std::cout<<"frames="<<frames<<" checks="<<checks<<" rollback="<<rollback<<"\n";
 // independent Python fixture stream: four parameter values, two input values, two outputs.
 for(unsigned bits=1;bits<=256;bits++){Z d=Z(1)<<bits;V a={Q(d+1,d),Q(-3,7)},b={Q(3,7),Q(1,17),Q(1,9),Q(1,16)};a[0].canonicalize();Graph<R> g({{Op::Input},{Op::Input},{Op::Physics,0,1}}, {2},{2,4},true,true,2,1);g.run({a,b});for(auto x:a)std::cout<<x<<' ';for(auto x:b)std::cout<<x<<' ';for(auto x:g.output(0))std::cout<<x<<' ';std::cout<<'\n';}
}
