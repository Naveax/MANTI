#include "packed35.hpp"
#include <random>
#include <chrono>
#include <iostream>
#include <cassert>
using namespace u35;
volatile uint64_t sink;
int main(int argc,char**argv){std::mt19937_64 r(std::stoull(argv[1]));std::cout<<"min,width,ns,bytes,checks\n";for(unsigned b=0;b<=64;++b){std::vector<uint64_t> v(4099);for(auto&x:v)x=b==64?r():b?r()&((uint64_t(1)<<b)-1):0;if(b)v[0]=uint64_t(1)<<(b-1);std::vector<unsigned> ws;for(unsigned w=b;w<=64;++w)ws.push_back(w);std::shuffle(ws.begin(),ws.end(),r);for(unsigned w:ws){auto f=Field::pack(v,w);for(size_t i=0;i<v.size();++i)assert(f.get(i)==v[i]);std::vector<double>t;for(int rep=0;rep<7;++rep){auto st=std::chrono::steady_clock::now();uint64_t s=0;for(size_t i=0;i<v.size();++i)s+=f.get(i);sink=s;auto end=std::chrono::steady_clock::now();t.push_back(std::chrono::duration<double,std::nano>(end-st).count());}std::sort(t.begin(),t.end());std::cout<<b<<','<<w<<','<<t[3]<<','<<8*f.words.size()<<','<<v.size()<<'\n';}}}
