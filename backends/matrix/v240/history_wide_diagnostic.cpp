// Separate diagnostic experiment; never included in acceptance benchmark.
#include "full_matrix.hpp"
#include <sys/resource.h>
#include <time.h>
#include <chrono>
#include <random>
#include <iostream>
using namespace manti::matrix240full;
static long long cpu(){timespec t{};if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t))throw std::runtime_error("thread clock");return 1000000000LL*t.tv_sec+t.tv_nsec;}
static rusage usage(){rusage u{};if(getrusage(RUSAGE_THREAD,&u))throw std::runtime_error("thread usage");return u;}
template<class Engine> static void measure(unsigned route,unsigned p,unsigned calls,unsigned rep,Shape s,const Values& b,const std::vector<Values>& a,const std::vector<Values>& expected){
 Workspace w;Stats st;auto r0=usage();auto c0=cpu();auto t0=std::chrono::steady_clock::now();
 Engine q(s,b);auto tp=std::chrono::steady_clock::now();
 for(unsigned i=0;i<calls;++i)q.multiply_into(a[i],w,st);
 auto t1=std::chrono::steady_clock::now();auto c1=cpu();auto r1=usage();
 if(q.output(w)!=expected[calls-1])throw std::runtime_error("diagnostic final parity");
 auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(t1-t0).count();
 auto prep=std::chrono::duration_cast<std::chrono::nanoseconds>(tp-t0).count();
 std::cout<<p<<','<<calls<<','<<rep<<','<<route<<','<<ns<<','<<prep<<','<<c1-c0<<','<<r1.ru_minflt-r0.ru_minflt<<','<<r1.ru_majflt-r0.ru_majflt<<','<<r1.ru_nvcsw-r0.ru_nvcsw<<','<<r1.ru_nivcsw-r0.ru_nivcsw<<','<<st.isa<<'\n';
}
int main(){
 Shape s{256,256,256};std::mt19937_64 rng(227001),order(227002);
 std::cout<<"period,calls,rep,route,wall_ns,prep_ns,thread_cpu_ns,minor_faults,major_faults,voluntary_cs,involuntary_cs,isa\n";
 for(unsigned p:{4u}){
   Values b(s.k*s.n);for(std::size_t k=0;k<s.k;++k){for(unsigned j=0;j<p;++j)b[k*s.n+j]=j==0?1048576:I(rng()%2097153)-1048576;for(std::size_t j=p;j<s.n;++j)b[k*s.n+j]=b[k*s.n+j%p];}
   if(p==8)for(std::size_t k=0;k<s.k;++k)for(std::size_t j=4;j<s.n;j+=8)b[k*s.n+j]=2;
   std::vector<Values> a(4,Values(s.m*s.k)),e(4,Values(s.m*s.n));
   for(unsigned q=0;q<4;++q){for(auto& x:a[q])x=I(rng()%2097153)-1048576;
      for(std::size_t i=0;i<s.m;++i)for(unsigned j=0;j<p;++j){I z=0;for(std::size_t k=0;k<s.k;++k)z+=a[q][i*s.k+k]*b[k*s.n+j];for(std::size_t k=j;k<s.n;k+=p)e[q][i*s.n+k]=z;}}
   PreparedRight x(s,b);manti::matrix227::PreparedRight y(s,b);Workspace w,u;Stats st,ps;
   for(unsigned q=0;q<4;++q){x.multiply_into(a[q],w,st);y.multiply_into(a[q],u,ps);if(x.output(w)!=e[q]||y.output(u)!=e[q])throw std::runtime_error("diagnostic preflight");}
   for(unsigned calls:{1u,4u})for(unsigned rep=0;rep<30;++rep){
       if(order()&1){measure<PreparedRight>(0,p,calls,rep,s,b,a,e);measure<manti::matrix227::PreparedRight>(1,p,calls,rep,s,b,a,e);}
       else{measure<manti::matrix227::PreparedRight>(1,p,calls,rep,s,b,a,e);measure<PreparedRight>(0,p,calls,rep,s,b,a,e);}
   }
 }
 std::cout<<"ALL_WIDE_DIAGNOSTIC_PARITY_PASS\n";
}
