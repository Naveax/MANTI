#include "partition.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::dag83;using Clock=std::chrono::steady_clock;
int main(int argc,char**){
 bool gpu=argc>1;if(gpu&&!manti::dag80::gpu_available())return 77;
 Builder b;auto x=b.input(),y=b.input(),three=b.constant(3),two=b.constant(2),a=x;
 for(unsigned k=0;k<16;++k){a=b.binary(Op::add,a,three);a=b.binary(Op::mul,a,two);}
 auto f=b.binary(Op::div,y,three),r=b.binary(Op::mul,f,three),out=b.binary(Op::add,a,r);
 std::vector<Id> outputs{out};auto p=partition(b,outputs,32);
 manti::dag74::Options o{gpu,64u<<20,4096};auto native=manti::dag69::avx2_available()?Route::avx2:Route::native4;
 std::vector<Route> schedule(p.regions.size(),Route::regional4);schedule.front()=gpu?Route::compact_cuda:native;
 Session mixed(p,schedule,o);manti::dag69::Batch ref(b,outputs);
 auto simd=manti::dag69::avx2_available()?manti::dag69::Mode::avx2:manti::dag69::Mode::native4;
 std::mt19937 rng(830084);std::cout<<"rows,mixed,route,repeat,us,boundary_values,peak_live_values\n";
 for(unsigned n:{128u,1024u,4096u})for(bool fractional:{false,true}){
    Rows rows;for(unsigned i=0;i<n;++i)rows.push_back({Q(i%127),Q(fractional&&i%2==0?1:3)});
    auto expected=ref.evaluate(rows).outputs;std::vector<unsigned> order{0,1,2};
    for(unsigned k=0;k<10;++k){std::shuffle(order.begin(),order.end(),rng);for(auto route:order){
        auto t=Clock::now();Rows result;Stats s;
        if(route==0)result=ref.evaluate(rows).outputs;
        else if(route==1)result=ref.evaluate(rows,simd).outputs;
        else{auto r=mixed.evaluate(rows);result=std::move(r.outputs);s=r.stats;}
        auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();if(result!=expected)throw std::runtime_error("parity");
        if(k)std::cout<<n<<','<<fractional<<','<<route<<','<<k-1<<','<<us<<','<<s.boundary_values<<','<<s.peak_live_values<<'\n';
    }}
 }
}
