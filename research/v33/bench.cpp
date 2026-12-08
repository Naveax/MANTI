#include "dyad33.hpp"
#include <random>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <cassert>
using namespace u33;using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){int seed=argc>1?atoi(argv[1]):330;bool training=argc<3;std::mt19937_64 rng(seed);constexpr S N=4099,R=256;std::cout<<"profile,k,mode,ns,evaluated,comparisons\n";for(int p=0;p<6;p++){
 std::mt19937_64 topology(992+p/2);std::vector<Node> ns(R,{'I'});for(S i=R;i<N;i++){S a,b;char op;switch(p/2){case 0:a=topology()%R;b=topology()%R;op=i%4==0?'*':i%4==1?'H':i%4==2?'+':'-';break;case 1:a=i==R?0:i-1;b=topology()%R;op=i%7==0?'H':i%2?'+':'-';break;default:a=topology()%i;b=i%5==0?a:topology()%i;op=i%3==0?'H':i%3==1?'+':'-';break;}ns.push_back({op,a,b,op=='H'?unsigned(i%5):0});}Graph g(ns);
 auto sample=[&](){Z x=(long)(rng()%8191)-4095;if(p%2){x<<=84;x+=(long)(rng()%65535);}return D(x,unsigned(rng()%9));};std::vector<D> base;for(S i=0;i<R;i++)base.push_back(sample());
 for(S k:{0,1,4,16,64,256}){std::vector<S> ids(R);std::iota(ids.begin(),ids.end(),0);std::shuffle(ids.begin(),ids.end(),rng);ids.resize(k);std::sort(ids.begin(),ids.end());auto next=base;std::vector<std::pair<S,D>> fwd,back;for(S id:ids){next[id]=sample();fwd.emplace_back(id,next[id]);back.emplace_back(id,base[id]);}Engine ref(g,false);ref.full(next);
 std::vector<int> modes;if(training){modes={-2,-1};for(int m=0;m<204;m++)modes.push_back(m);}else{ // read fixed policy from stdin, 2 full baselines + winner per profile/change count
 int m;std::cin>>m;modes={-2,-1,m};std::sort(modes.begin(),modes.end());modes.erase(std::unique(modes.begin(),modes.end()),modes.end());}
 std::shuffle(modes.begin(),modes.end(),rng);
 for(int m:modes){bool native=m==-1||m>=102;unsigned threshold=m<0?0:m%102;Engine e(g,native);e.full(base);std::vector<double> times;S eval=0;int reps=training?3:15;for(int j=0;j<reps;j++){bool forward=j%2==0;auto start=Clock::now();if(m<0)e.full(forward?next:base);else e.update(forward?fwd:back,threshold);auto end=Clock::now();times.push_back(std::chrono::duration<double,std::nano>(end-start).count());eval+=e.evaluated;}for(S i=0;i<N;i++)if(!(e.value(i)==ref.value(i))){std::cerr<<"mismatch "<<p<<' '<<k<<' '<<m<<' '<<i<<'\n';return 1;}std::sort(times.begin(),times.end());std::cout<<p<<','<<k<<','<<m<<','<<std::setprecision(12)<<times[times.size()/2]<<','<<double(eval)/reps<<','<<N<<'\n';}
 }
}}
