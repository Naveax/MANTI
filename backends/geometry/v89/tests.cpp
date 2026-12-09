#include "geometry.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <random>
#include <iostream>
using namespace manti::geometry89;
namespace ref=manti::geometry71;
using W=boost::multiprecision::int256_t;
void ck(bool b){if(!b)throw std::runtime_error("V89 parity");}
template<std::size_t N,std::size_t K> auto wide(const std::array<std::array<I,N>,K>& a){
    std::array<std::array<W,N>,K> out;
    for(std::size_t i=0;i<K;++i)for(std::size_t j=0;j<N;++j)out[i][j]=a[i][j];
    return out;
}
int main(){
    std::mt19937_64 rng(890089);std::size_t checks=0,native=0,other=0;
    const I edge[]={INT64_MIN,INT64_MAX,-(I(1)<<40),(I(1)<<40),-bound3-1,-bound3,-bound3+1,bound3-1,bound3,bound3+1,-bound2-1,-bound2,bound2-1,bound2,0,1,-1};
    for(unsigned profile=0;profile<4;++profile){
        std::vector<Case3> rows;std::vector<int> expected;Stats s;
        for(unsigned k=0;k<8192;++k){
            Case3 a{};for(auto& p:a)for(auto& v:p){
                if(profile==0)v=I(rng()%(2*bound3))-bound3;
                else if(profile==1)v=edge[rng()%(sizeof(edge)/sizeof(edge[0]))];
                else if(profile==2)v=I(rng()%(2*bound2))-bound2;
                else v=static_cast<I>(rng());
            }
            if(k%17==0)a[3]=a[2];
            auto w=wide(a);int sign=ref::sign(ref::det3(w[0],w[1],w[2],w[3]));
            ck(orientation3(a,&s)==sign);
            ck(ref::orientation3(a[0],a[1],a[2],a[3],ref::Mode::gmp)==sign);
            auto d0=ref::dist2(w[0],w[1]),d1=ref::dist2(w[2],w[3]);
            ck(compare_distance(a,&s)==(d0>d1)-(d0<d1));checks+=3;
            rows.push_back(a);expected.push_back(sign);
            std::array<P2<I>,4> p{};for(unsigned i=0;i<4;++i)p[i]={a[i][0],a[i][1]};
            auto pwide=wide(p);Case2 tri{p[0],p[1],p[2]};
            ck(orientation2(tri,&s)==ref::sign(ref::det2(pwide[0],pwide[1],pwide[2])));
            ck(intersects(p,&s)==ref::segments(pwide[0],pwide[1],pwide[2],pwide[3]));
            ck(locate(p,&s)==ref::triangle(pwide[0],pwide[1],pwide[2],pwide[3]));
            auto u=ref::dist2(pwide[0],pwide[1]),v=ref::dist2(pwide[2],pwide[3]);
            ck(compare_distance(p,&s)==(u>v)-(u<v));checks+=4;
        }
        native+=s.native64;other+=s.other;
        for(auto mode:{Mode::per_case,Mode::batch_probe}){Stats t;ck(batch3(rows,mode,&t)==expected);ck(t.native64+t.other==rows.size());if(profile==0)ck(t.native64==rows.size()&&t.batch64==(mode==Mode::batch_probe));checks+=rows.size();}
    }
    ck(batch3({}).empty());
    Case3 a{};a[0][0]=-bound3;ck(small(a,bound3));a[0][0]=bound3;ck(!small(a,bound3));a[0][0]=INT64_MIN;ck(!small(a,bound3));
    ck(native&&other);std::cout<<"checks="<<checks<<" native64="<<native<<" other="<<other<<" profiles=4\n";
}
