#pragma once
#include "../v84/catalog.hpp"
#include <future>
#include <mutex>
namespace manti::dag85 {
using dag79::Rows;using dag79::Builder;using dag79::Id;
using Call=runtime75::Call<Rows,Rows>;
struct Policy {std::size_t minimum_batch=64; double alpha=0.25;};
struct Rates {
 double cpu=0,accelerator=0; // observed milliseconds per row
 std::size_t split(std::size_t n)const {
  if(n<2)return 0;
  double f=cpu>0&&accelerator>0?cpu/(cpu+accelerator):0.5;
  f=std::max(0.05,std::min(0.95,f));
  return std::max<std::size_t>(1,std::min(n-1,static_cast<std::size_t>(n*f)));
 }
 void observe(double& rate,double ms,std::size_t n,double alpha){
  if(n&&std::isfinite(ms)&&ms>0){double v=ms/n;rate=rate>0?(1-alpha)*rate+alpha*v:v;}
 }
};
struct Stats {std::size_t cpu_rows=0,accelerator_rows=0,replayed_rows=0;bool retired=false;double cpu_ms=0,accelerator_ms=0;};
struct Result {Rows outputs;Stats stats;};
class Dispatcher {
 Call cpu_,accelerator_;Policy policy_;Rates rates_;bool retired_=false;std::mutex lock_;
 using Clock=std::chrono::steady_clock;
 struct Timed {Rows outputs;double ms;};
 static Timed run(const Call& f,const Rows& r){
  auto t=Clock::now();auto out=f(r);
  if(out.size()!=r.size())throw std::logic_error("route row count");
  return {std::move(out),std::chrono::duration<double,std::milli>(Clock::now()-t).count()};
 }
public:
 Dispatcher(Call cpu,Call accelerator={},Policy p={}):cpu_(std::move(cpu)),accelerator_(std::move(accelerator)),policy_(p){
  if(!cpu_||p.minimum_batch<2||!std::isfinite(p.alpha)||p.alpha<=0||p.alpha>1)throw std::invalid_argument("dispatch policy");
 }
 Result evaluate(const Rows& rows){
  std::lock_guard<std::mutex> guard(lock_);Result out;
  auto n=rows.size();auto k=accelerator_&&!retired_&&n>=policy_.minimum_batch?rates_.split(n):0;
  if(!k){auto c=run(cpu_,rows);out.outputs=std::move(c.outputs);out.stats.cpu_rows=n;out.stats.cpu_ms=c.ms;out.stats.retired=retired_;return out;}
  Rows left(rows.begin(),rows.end()-k),right(rows.end()-k,rows.end());
  auto task=std::async(std::launch::async,[&]{return run(accelerator_,right);});
  Timed c,a;std::exception_ptr cpu_error;
  try{c=run(cpu_,left);}catch(...){cpu_error=std::current_exception();}
  try{a=task.get();}catch(const std::runtime_error&){
   // A failed accelerator session is never reused. Replay through the exact CPU route.
   retired_=true;if(!cpu_error){a=run(cpu_,right);out.stats.replayed_rows=k;}
  }
  if(cpu_error)std::rethrow_exception(cpu_error);
  out.stats.cpu_rows=n-k+out.stats.replayed_rows;
  out.stats.accelerator_rows=retired_?0:k;out.stats.retired=retired_;
  out.stats.cpu_ms=c.ms+(retired_?a.ms:0);out.stats.accelerator_ms=retired_?0:a.ms;
  if(!retired_){rates_.observe(rates_.cpu,c.ms,n-k,policy_.alpha);rates_.observe(rates_.accelerator,a.ms,k,policy_.alpha);}
  out.outputs=std::move(c.outputs);out.outputs.insert(out.outputs.end(),std::make_move_iterator(a.outputs.begin()),std::make_move_iterator(a.outputs.end()));return out;
 }
};
// Production accelerator is physical CUDA only. Host emulation is explicitly test-only.
inline std::unique_ptr<Dispatcher> make(const Builder& b,const std::vector<Id>& out,const dag74::Options& o={},Policy p={}){
 auto cpu=std::make_shared<dag77::Workspace>(b,out);
 Call c=[cpu](const Rows& rows){Rows result;result.reserve(rows.size());for(auto& row:rows)result.push_back(cpu->evaluate(row).outputs);return result;};
 Call a;
 if(o.enable_gpu&&dag80::gpu_available()){
  try{auto gpu=std::make_shared<dag80::PersistentBatch>(b,out,dag80::Options{dag80::Mode::cuda,o.buffer_budget,o.max_rows});
   if(gpu->capacity_rows())a=[gpu](const Rows& rows){return gpu->evaluate(rows).outputs;};
  }catch(const std::range_error&){/* budget excludes accelerator */}
 }
 return std::make_unique<Dispatcher>(std::move(c),std::move(a),p);
}
}
