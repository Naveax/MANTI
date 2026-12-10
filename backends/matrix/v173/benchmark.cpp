#include "blas.hpp"
#include "../v161/matrix.hpp"
#include "../v162/matrix.hpp"
#include "../v165/matrix.hpp"
#include "../v167/matrix.hpp"
#include "../v168/matrix.hpp"
#include "../v169/matrix.hpp"
#include "../v170/matrix.hpp"
#include "../v171/matrix.hpp"
#include <chrono>
#include <random>
#include <numeric>
#include <iostream>
using namespace manti::matrix173;
using Clock=std::chrono::steady_clock;
Values run(unsigned route,Shape s,const Values& a,const Values& b,unsigned& isa){
    using namespace manti;
    switch(route){
    case 0:return matrix161::full({s.m,s.k,s.n},a,b);
    case 1:return matrix161::transposed({s.m,s.k,s.n},a,b);
    case 2:return matrix162::blocked({s.m,s.k,s.n},a,b);
    case 3:case 4:return matrix165::packed({s.m,s.k,s.n},a,b,route==4,isa);
    case 5:case 6:return matrix167::narrow({s.m,s.k,s.n},a,b,route==6,isa);
    case 7:case 8:return matrix166::outer({s.m,s.k,s.n},a,b,route==8,isa);
    case 9:case 10:return matrix168::unified({s.m,s.k,s.n},a,b,route==10,isa);
    case 11:case 12:return matrix169::lane_dot({s.m,s.k,s.n},a,b,route==12,isa);
    case 13:return matrix170::lane_dot({s.m,s.k,s.n},a,b,true,isa);
    case 14:return matrix170::chunk({s.m,s.k,s.n},a,b,true,isa);
    case 15:return matrix171::chunk({s.m,s.k,s.n},a,b,true,isa);
    case 16:return matrix171::columns({s.m,s.k,s.n},a,b,true,isa);
    case 17:case 18:return matrix172::paired(s,a,b,true,route==18,isa);
    case 19:return multiply<2>(s,a,b,true,isa);
    case 20:return multiply<4>(s,a,b,true,isa);
    case 21:return blas_full(s,a,b);
    default:throw std::logic_error("route");
    }
}
int main(){
    std::mt19937_64 rng(1730201),order(1730202);
    std::cout<<"n,profile,route,rep,ns,isa\n";
    for(std::size_t n:{16u,64u,128u,256u})for(unsigned p=0;p<8;++p){
        const I mag[]={63,1023,2047,4095,8191,16383,32767,I(1)<<20};
        Shape s{n,n,n};Values a(n*n),b(n*n);
        for(auto& x:a)x=I(rng()%(2*mag[p]+1))-mag[p];
        for(auto& x:b)x=I(rng()%(2*mag[p]+1))-mag[p];
        a[0]=b[0]=mag[p];
        auto expected=manti::matrix172::full(s,a,b);
        for(unsigned rep=0;rep<10;++rep){
            std::array<unsigned,22> routes{};std::iota(routes.begin(),routes.end(),0);std::shuffle(routes.begin(),routes.end(),order);
            for(unsigned route:routes){
                unsigned isa=0;auto start=Clock::now();auto out=run(route,s,a,b,isa);
                auto ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                if(out!=expected)throw std::runtime_error("benchmark parity");
                if(rep)std::cout<<n<<','<<p<<','<<route<<','<<rep-1<<','<<ns<<','<<isa<<'\n';
            }
        }
    }
    std::cout<<"ALL_PARITY_PASS\n";
}
