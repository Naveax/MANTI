#include "dispatch.hpp"
#include <iostream>
#include <random>
using namespace manti::dag85;
using manti::dag79::Q;
void ck(bool b){if(!b)throw std::runtime_error("V85 acceptance");}
int main(int argc,char** argv){
 std::string mode=argc>1?argv[1]:"host";
 bool gpu=mode=="gpu"||mode=="gpu-benchmark",bench=mode=="benchmark"||mode=="gpu-benchmark";
 if(gpu&&!manti::dag80::gpu_available()){std::cout<<"physical GPU UNVERIFIED\n";return 77;}
 Rates rates;ck(rates.split(100)==50);rates.cpu=9;rates.accelerator=1;ck(rates.split(100)==90);rates.cpu=1;rates.accelerator=9;ck(rates.split(100)==10);
 std::size_t checks=0,split_rows=0;
 for(unsigned id=0;id<manti::dag82::fixture_count;++id){
  auto f=manti::dag82::fixture(id);manti::dag66::Engine ref(f.graph,f.outputs);
  auto oracle=manti::dag74::make_session(manti::dag74::Route::gmp,f.graph,f.outputs,{});
  auto expected_for=[&](const Rows& r){return oracle->evaluate(r);};
  auto host=std::make_shared<manti::dag80::PersistentBatch>(f.graph,f.outputs,manti::dag80::Options{manti::dag80::Mode::host_model,65536,127});
  auto cpu=std::make_shared<manti::dag77::Workspace>(f.graph,f.outputs);
  Call c=[cpu](const Rows& rows){Rows result;for(auto& row:rows)result.push_back(cpu->evaluate(row).outputs);return result;};
  Dispatcher model(c,[host](const Rows& r){return host->evaluate(r).outputs;},{8,0.25});
  auto real=make(f.graph,f.outputs,{gpu,65536,127},{8,0.25});
  std::mt19937 rng(850085+id);
  for(unsigned phase=0;phase<2;++phase){
   if(phase)rng.seed(851985+id);
   for(unsigned n:{0u,1u,7u,8u,33u,128u,257u}){
    Rows rows;for(unsigned i=0;i<n;++i){std::vector<Q> row;for(std::size_t j=0;j<ref.inputs().size();++j){
     if(i%11==0)row.emplace_back(manti::dag69::rational(INT64_MAX));
     else if(i%13==0)row.emplace_back(manti::dag69::rational(INT64_MIN));
     else row.emplace_back(1+static_cast<long>(rng()%100),1+rng()%5);
    }rows.push_back(std::move(row));}
    auto expected=expected_for(rows);auto a=model.evaluate(rows),b=real->evaluate(rows);
    ck(a.outputs==expected&&b.outputs==expected);ck(a.stats.cpu_rows+a.stats.accelerator_rows==n);ck(b.stats.cpu_rows+b.stats.accelerator_rows==n);
    if(n>=8)ck(a.stats.accelerator_rows>0);else ck(!a.stats.accelerator_rows);
    if(!gpu)ck(!b.stats.accelerator_rows);
    split_rows+=b.stats.accelerator_rows;checks+=2*n*f.outputs.size();
   }
  }
  if(id==0){
   for(unsigned pos:{0u,15u}){Rows bad(16,{1,2,3});bad[pos][2]=0;bool rejected=false;try{model.evaluate(bad);}catch(const std::domain_error&){rejected=true;}ck(rejected);ck(model.evaluate(Rows(16,{1,2,3})).outputs==expected_for(Rows(16,{1,2,3}))); }
  }
  if(bench){
   for(unsigned n:{64u,256u,1024u,4096u}){
    Rows rows(n,std::vector<Q>(ref.inputs().size(),Q(3)));auto expected=expected_for(rows);
    for(unsigned trial=0;trial<5;++trial){
     auto t=std::chrono::steady_clock::now();auto a=real->evaluate(rows);
     double hybrid=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
     t=std::chrono::steady_clock::now();auto b=c(rows);double cpu_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
     ck(a.outputs==expected&&b==expected);std::cout<<"bench,"<<id<<','<<n<<','<<trial<<','<<cpu_ms<<','<<hybrid<<','<<a.stats.accelerator_rows<<','<<gpu<<'\n';
    }
   }
  }
 }
 Dispatcher failed([](const Rows& r){return r;},[](const Rows&)->Rows{throw std::runtime_error("injected accelerator failure");},{2,.25});
 Rows input{{1},{2},{3},{4}};auto a=failed.evaluate(input);ck(a.outputs==input&&a.stats.retired&&a.stats.replayed_rows==2);auto b=failed.evaluate(input);ck(b.outputs==input&&b.stats.cpu_rows==4&&b.stats.replayed_rows==0);
 std::cout<<"checks="<<checks<<" physical_split_rows="<<split_rows<<" physical="<<(gpu?"EXECUTED":"UNVERIFIED")<<'\n';
}
