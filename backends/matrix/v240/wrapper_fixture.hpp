#pragma once
#include "matrix.hpp"
#include "fixture.hpp"
namespace manti::matrix240wrapperfixture {
using namespace manti::matrix240;
inline Values random_b(Shape s,unsigned mode,std::mt19937_64&rng){
 Values b(s.k*s.n);
 if(mode==0){for(auto& x:b)x=I(rng()%255)-127;}
 else if(mode==1){for(auto& x:b)x=I(rng()%2097153)-1048576;}
 else if(mode==2){for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=j%4==0?I(k%15+1):I(j%4);}
 else if(mode==3){for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=(k%2?1:-1)*I(j%7+1);}
 else if(mode==4){b.back()=1;}
 else if(mode==5){for(auto& x:b)x=I(rng()%255)-127;for(std::size_t k=0;k<s.k/2;++k)std::fill_n(b.data()+k*s.n,s.n,0);}
 else if(mode==6){for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=(k%2?1:4)*I(j%7+1);}
 else if(mode==7){for(auto& x:b)x=I(rng()%255)-127;if(s.k>=2)for(std::size_t j=0;j<s.n;++j){I x=I(rng()%85)-42;b[j]=x;b[s.n+j]=2*x;}}
 return b;
}
}
