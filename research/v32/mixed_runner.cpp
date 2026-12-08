#include "exact32.hpp"
#include <iostream>
#include <chrono>
#include <random>
#include <map>
#include <numeric>
int main(){try{S n,ni,reps;std::cin>>n>>ni>>reps;if(!std::cin||!n||!reps)throw std::runtime_error("header");std::vector<Node>ns(n);for(auto&x:ns)std::cin>>x.op>>x.a>>x.b;Graph g(ns);std::vector<Z>in(ni);for(auto&x:in){std::string s;std::cin>>s;if(x.set_str(s,16)!=0)throw std::runtime_error("number");}g.validate(in);S nt;std::cin>>nt;std::vector<int>ts(nt);for(auto&t:ts)std::cin>>t;if(!std::cin)throw std::runtime_error("read");
 // Independent uniform GMP engine with no mixed dispatch.
 std::vector<Z>ref(n);auto baseline=[&]{S j=0;for(S i=0;i<n;i++){auto x=ns[i];if(x.op=='I')ref[i]=in[j++];else calcZ(ref[i],x.op,ref[x.a],ref[x.op=='S'?x.a:x.b],x.b);}};baseline();
 std::vector<Engine>eng;eng.reserve(nt);for(int t:ts){eng.emplace_back(g,t);eng.back().run(in);for(S i=0;i<n;i++)if(eng.back().value(i)!=ref[i])throw std::runtime_error("mismatch");}
 // Compare every value to Python outside this process; timing interleaved, median per run.
 std::cout<<"VALUES";for(auto&x:ref)std::cout<<' '<<x.get_str(16);std::cout<<'\n';
 S maxb=*std::max_element(g.bounds.begin(),g.bounds.end());std::vector<uint64_t>d64(n);std::vector<U>d128(n);std::vector<uint64_t>in64;std::vector<U>in128;if(maxb<=128){for(auto&x:in){in128.push_back(narrow(x));if(maxb<=64)in64.push_back(uint64_t(in128.back()));}}
 auto dense=[&](auto&v,const auto&iv){using T=typename std::decay_t<decltype(v)>::value_type;S j=0;for(S i=0;i<n;i++){auto x=ns[i];v[i]=x.op=='I'?iv[j++]:calc<T>(x.op,v[x.a],x.op=='S'?0:v[x.b],x.b);}};
 if(maxb<=128){dense(d128,in128);for(S i=0;i<n;i++)if(d128[i]!=narrow(ref[i]))throw std::runtime_error("dense128 mismatch");}if(maxb<=64){dense(d64,in64);for(S i=0;i<n;i++)if(d64[i]!=uint64_t(narrow(ref[i])))throw std::runtime_error("dense64 mismatch");}
 S nc=nt+1+(maxb<=128)+(maxb<=64);std::vector<std::vector<double>>times(nc);std::vector<S>order(nc);std::iota(order.begin(),order.end(),0);std::mt19937 rng(32);volatile unsigned long sink=0;
 for(S r=0;r<reps;r++){std::shuffle(order.begin(),order.end(),rng);for(S k:order){auto a=std::chrono::steady_clock::now();if(k==nt)baseline();else if(k==nt+1)dense(d128,in128);else if(k==nt+2)dense(d64,in64);else eng[k].run_prevalidated(in);auto b=std::chrono::steady_clock::now();times[k].push_back(std::chrono::duration<double,std::nano>(b-a).count());sink+=k==nt?ref.back().get_ui():k==nt+1?static_cast<unsigned long>(d128.back()):k==nt+2?d64.back():eng[k].value(n-1).get_ui();}}
 for(S k=0;k<nc;k++){auto v=times[k];std::sort(v.begin(),v.end());std::cout<<(k==nt?-2:k==nt+1?-4:k==nt+2?-3:ts[k])<<' '<<v[v.size()/2]<<' '<<(k==nt?n*sizeof(Z):k==nt+1?n*16:k==nt+2?n*8:eng[k].payload());for(auto t:times[k])std::cout<<' '<<t;std::cout<<'\n';}return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
