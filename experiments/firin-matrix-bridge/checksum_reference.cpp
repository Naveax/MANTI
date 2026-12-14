#include "../../backends/matrix/v239/matrix.hpp"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <time.h>
#include <sys/syscall.h>
#include <unistd.h>
using I=std::int64_t;
using U=std::uint64_t;
static U stamp(){timespec t{};if(syscall(SYS_clock_gettime,CLOCK_MONOTONIC_RAW,&t))std::exit(77);return U(t.tv_sec)*1000000000+t.tv_nsec;}
int main(int argc,char**argv){
 if(argc!=4)return 64;
 const unsigned n=std::strtoul(argv[1],nullptr,10),period=std::strtoul(argv[2],nullptr,10),p=period?period:n;
 if(!n||n>32||!p||p>n||n%p)return 64;
 const bool manti=!strcmp(argv[3],"manti");
 manti::matrix239::Values a(n*n),b(n*n),c(n*n);
 if(fread(a.data(),sizeof(I),n*n,stdin)!=n*n||fread(b.data(),sizeof(I),n*n,stdin)!=n*n)return 74;
 for(auto v:a)if(v<-1048576||v>1048576)return 65;
 for(auto v:b)if(v<-1048576||v>1048576)return 65;
 if(period)for(unsigned i=0;i<n;++i)for(unsigned j=p;j<n;++j)if(b[i*n+j]!=b[i*n+j%p])return 65;
 U start=stamp();
 if(manti){manti::matrix239::PreparedRight q({n,n,n},b);manti::matrix239::Workspace w;manti::matrix239::Stats st;q.multiply_into(a,w,st);c=q.output(w);}
 else for(unsigned i=0;i<n;++i){for(unsigned j=0;j<p;++j){I x=0;for(unsigned k=0;k<n;++k)x+=a[i*n+k]*b[k*n+j];c[i*n+j]=x;}for(unsigned j=p;j<n;++j)c[i*n+j]=c[i*n+j%p];}
 U hash=1469598103934665603ULL;for(auto v:c)hash=(hash^U(v))*1099511628211ULL;
 U elapsed=stamp()-start;
 if(fwrite(&hash,8,1,stdout)!=1||fwrite(&elapsed,8,1,stdout)!=1)return 74;
}
