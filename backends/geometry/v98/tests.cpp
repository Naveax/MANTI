#include "geometry.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <random>
#include <iostream>
using namespace manti::geometry98;
using W=boost::multiprecision::int256_t;
void ck(bool b){if(!b)throw std::runtime_error("V98 parity");}
int independent(const Case3& a){
    std::array<std::array<W,3>,4> p{};
    for(unsigned i=0;i<4;++i)for(unsigned j=0;j<3;++j)p[i][j]=a[i][j];
    W x=p[1][0]-p[0][0],y=p[1][1]-p[0][1],z=p[1][2]-p[0][2];
    W u=p[2][0]-p[0][0],v=p[2][1]-p[0][1],w=p[2][2]-p[0][2];
    W a0=p[3][0]-p[0][0],b=p[3][1]-p[0][1],c=p[3][2]-p[0][2];
    W d=x*(v*c-w*b)-y*(u*c-w*a0)+z*(u*b-v*a0);return (d>0)-(d<0);
}
int main(){
    std::mt19937_64 rng(980098);std::size_t checks=0,blocks=0,native=0,fallback=0,tail=0;unsigned modes=0;
    std::vector<Mode> enabled;for(auto m:{Mode::scalar,Mode::avx2,Mode::avx512f,Mode::avx512dq})if(available(m))enabled.push_back(m);
    modes=enabled.size();
    I edge[]={INT64_MIN,INT64_MAX,-(I(1)<<40),(I(1)<<40),-16385,-16384,-16383,16383,16384,16385,-524289,-524288,524287,524288,0,1,-1};
    for(unsigned profile=0;profile<5;++profile){
        Rows rows(16387);Signs expected;
        for(unsigned i=0;i<rows.size();++i){
            auto& a=rows[i];for(auto& p:a)for(auto& v:p){
                if(profile==0)v=I(rng()%32768)-16384;
                else if(profile==1)v=I(rng()%1048576)-524288;
                else if(profile==2)v=edge[rng()%(sizeof(edge)/sizeof(*edge))];
                else if(profile==3)v=i%8?I(rng()%2001)-1000:static_cast<I>(rng());
                else v=static_cast<I>(rng());
            }
            if(i%17==0)a[3]=a[2];
            expected.push_back(independent(a));
        }
        for(auto m:enabled){
            Stats s;ck(batch3(rows,m,&s)==expected);
            ck(s.native+s.fallback+s.tail==rows.size());
            if(m!=Mode::scalar&&profile==0)ck(s.fallback==0&&s.native>0);
            if(m==Mode::avx512dq&&profile==1)ck(s.fallback==0);
            if(m!=Mode::scalar&&profile==4)ck(s.fallback>0);
            checks+=rows.size();blocks+=s.blocks;native+=s.native;fallback+=s.fallback;tail+=s.tail;
            for(unsigned n=0;n<17;++n){Rows tiny(rows.begin(),rows.begin()+n);ck(batch3(tiny,m)==Signs(expected.begin(),expected.begin()+n));checks+=n;}
        }
    }
    unsigned rejects=0;try{batch3({},static_cast<Mode>(99));throw std::logic_error("invalid ISA accepted");}catch(const std::invalid_argument&){++rejects;}
    std::cout<<"checks="<<checks<<" modes="<<modes<<" blocks="<<blocks<<" native="<<native<<" fallback="<<fallback<<" tail="<<tail<<" rejects="<<rejects<<"\n";
}
