#include "graph45.hpp"
#include <iostream>
#include <random>
#include <chrono>
#include <array>
using namespace u45; using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){std::mt19937_64 rng(argc>1?std::stoul(argv[1]):4502);S checks=0;std::cout<<"profile,count,update,backend,threads,ns,inline_bytes\n";
for(int p=0;p<3;p++)for(S n:{64,512,4096}){V a(2*n),b={Q(1,4),Q(1,16),Q(1,8),Q(1,16)};for(auto& x:a){x=Q(long(rng()%17)-8,p?7:1);x.canonicalize();if(p==2){Z d=Z(1)<<129;x+=Q(d+1,d);}}
std::vector<Node> nodes={{Op::Input},{Op::Input},{Op::Physics,0,1}};std::vector<Graph<Q>> q;std::vector<Graph<R>> r;for(int t=1;t<=4;t++){q.emplace_back(nodes,std::vector<S>{2},std::vector<S>{2*n,4},true,true,t,1);r.emplace_back(nodes,std::vector<S>{2},std::vector<S>{2*n,4},true,true,t,1);}
for(int u=0;u<3;u++){std::array<std::vector<long long>,8> times;std::array<S,8> mem{};for(int rep=0;rep<5;rep++){V x=a,y=b;Q dx(rep+1,8),dy(rep+1,32);dx.canonicalize();dy.canonicalize();if(u==0)for(auto& v:x)v+=dx;if(u==1)y[2]+=dy;for(int t=0;t<4;t++){q[t].run({a,b},false);r[t].run({a,b},false);}std::vector<V> in={x,y};std::array<int,8> order={0,1,2,3,4,5,6,7};std::shuffle(order.begin(),order.end(),rng);std::array<V,8> out;for(auto k:order){auto start=Clock::now();if(k<4){q[k].run(in);out[k]=q[k].output(0);}else{r[k-4].run(in);out[k]=r[k-4].output(0);}times[k].push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());mem[k]=k<4?q[k].cached_inline_bytes():r[k-4].cached_inline_bytes();}for(int k=1;k<8;k++){if(out[k]!=out[0])throw std::runtime_error("bench mismatch");checks+=2*n;}}
for(int k=0;k<8;k++){auto& t=times[k];std::sort(t.begin(),t.end());std::cout<<p<<','<<n<<','<<u<<','<<(k<4?"gmp":"compact")<<','<<k%4+1<<','<<t[2]<<','<<mem[k]<<'\n';}}}std::cerr<<"checks="<<checks<<'\n';}
