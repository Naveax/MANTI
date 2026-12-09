#include "launch_policy.hpp"
#include "../v86/batch.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag86;
void ck(bool v){if(!v)throw std::runtime_error("V87 parity or policy");}
int main(int argc,char** argv){
 bool gpu=argc>1&&std::string(argv[1])=="gpu";bool bench=argc>1&&std::string(argv[1])=="benchmark";
 using manti::dag87::select;using manti::dag87::Limits;
 ck(select(0,256,{},4096)==256);ck(select(0,0,{},4096)==128);
 ck(select(0,1024,{32,512,100},4096)==512);ck(select(0,0,{32,64,100},100)==64);
 unsigned rejected=0;for(unsigned b:{1u,33u,2048u})try{select(b,0,{},4096);throw std::logic_error("illegal accepted");}catch(const std::range_error&){++rejected;}
 try{select(128,0,{32,1024,1},129);throw std::logic_error("grid overflow");}catch(const std::range_error&){++rejected;}
 ck(rejected==4);
 if(gpu&&!gpu_available()){std::cout<<"physical GPU UNVERIFIED\n";return 77;}
 std::size_t checks=0,domain=0;
 for(unsigned id=0;id<fixture_count;++id){
  auto f=fixture(id);manti::dag66::Engine ref(f.graph,f.outputs);
  std::vector<unsigned> blocks{128,0};if(gpu){blocks.push_back(64);blocks.push_back(256);}
  for(unsigned block:blocks){
   Batch batch(id,{gpu?Mode::cuda:Mode::host_model,1u<<20,257,block});
   for(unsigned phase=0;phase<2;++phase){
    std::mt19937 rng((phase?871987:870087)+id);
    for(unsigned n:{1u,31u,32u,63u,64u,127u,128u,255u,256u,257u,513u}){
     Rows rows,expected;
     for(unsigned i=0;i<n;++i){std::vector<Q> row;for(auto x:ref.inputs()){(void)x;row.push_back(i%11==0?manti::dag69::rational(INT64_MIN):i%13==0?manti::dag69::rational(INT64_MAX):i%7==0?Q(1,3):Q(static_cast<long>(rng()%100)+1));}ref.reset(row);expected.push_back(ref.outputs());rows.push_back(std::move(row));}
     auto t=std::chrono::steady_clock::now();auto got=batch.evaluate(rows);auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
     ck(got.outputs==expected);checks+=n*f.outputs.size();
     if(gpu&&got.stats.chunks){ck(got.stats.block_threads>0);if(block)ck(got.stats.block_threads==block);}
     else ck(!got.stats.block_threads);
     if(bench||gpu)std::cout<<"sample,"<<id<<','<<phase<<','<<n<<','<<block<<','<<got.stats.block_threads<<','<<us<<','<<(gpu?"EXECUTED":"UNVERIFIED")<<'\n';
    }
   }
   if(id==0){try{batch.evaluate({{1,2,0}});throw std::logic_error("domain accepted");}catch(const std::domain_error&){++domain;}ck(batch.evaluate({{1,2,3}}).outputs==Rows{{3,9,3}});}
  }
 }
 std::cout<<"checks="<<checks<<" domain="<<domain<<" rejects="<<rejected<<" physical="<<(gpu?"EXECUTED":"UNVERIFIED")<<'\n';
}
