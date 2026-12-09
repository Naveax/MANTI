#include "candidate.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <random>
#include <iostream>
using namespace manti::geometry101;
using OracleWide=boost::multiprecision::int256_t;
void ck(bool b){if(!b)throw std::runtime_error("V101 parity");}
int oracle(const Case3& a){
    std::array<std::array<OracleWide,3>,4> p{};
    for(unsigned i=0;i<4;++i)for(unsigned j=0;j<3;++j)p[i][j]=a[i][j];
    OracleWide x=p[1][0]-p[0][0],y=p[1][1]-p[0][1],z=p[1][2]-p[0][2];
    OracleWide u=p[2][0]-p[0][0],v=p[2][1]-p[0][1],w=p[2][2]-p[0][2];
    OracleWide r=p[3][0]-p[0][0],s=p[3][1]-p[0][1],t=p[3][2]-p[0][2];
    OracleWide d=x*(v*t-w*s)-y*(u*t-w*r)+z*(u*s-v*r);return (d>0)-(d<0);
}
int main(){
    std::mt19937_64 rng(1010101);std::size_t checks=0;Stats sum;
    auto check=[&](const Rows& rows,bool gmp){
        Signs ref;for(auto& a:rows){ref.push_back(oracle(a));
            if(gmp)ck(ref.back()==manti::geometry71::orientation3(a[0],a[1],a[2],a[3],manti::geometry71::Mode::gmp));}
        for(auto mode:{Mode::fixed,Mode::filtered,Mode::adaptive}){
            Stats s;ck(batch3(rows,mode,&s)==ref);ck(s.native64+s.certified+s.fixed+s.gmp==rows.size());
            checks+=rows.size();sum.native64+=s.native64;sum.certified+=s.certified;sum.fixed+=s.fixed;sum.gmp+=s.gmp;
        }
    };
    I edge[]={INT64_MIN,INT64_MIN+1,INT64_MAX,INT64_MAX-1,-(I(1)<<62),(I(1)<<62),-524288,524287,-1,0,1};
    for(unsigned profile=0;profile<6;++profile){
        Rows rows(16387);
        for(unsigned i=0;i<rows.size();++i){
            auto& a=rows[i];I origin=i%2?INT64_MAX-10000:INT64_MIN+10000;
            for(auto& p:a)for(auto& v:p){
                if(profile==0)v=static_cast<I>(rng());
                else if(profile==1)v=edge[rng()%(sizeof(edge)/sizeof(*edge))];
                else if(profile==2)v=I(rng()%1048576)-524288;
                else if(profile==3)v=origin+I(rng()%1000);
                else if(profile==4)v=i%8?I(rng()%2001)-1000:static_cast<I>(rng());
                else v=static_cast<I>(rng());
            }
            if(profile==5||i%17==0)a[3]=a[2];
        }check(rows,true);
    }
    // Exact +/-1 determinants amid enormous terms; translation and permutation.
    Rows near;
    for(unsigned k=20;k<=62;++k){
        I m=I(1)<<k;
        Case3 a{{{0,0,0},{m,m-1,0},{m+1,m,0},{0,0,1}}};
        ck(oracle(a)==1);near.push_back(a);std::swap(a[1],a[2]);ck(oracle(a)==-1);near.push_back(a);
        for(auto& p:a)for(auto& v:p)v+=INT64_MIN+1;near.push_back(a);
    }
    near.push_back(Case3{{{INT64_MIN,INT64_MIN,INT64_MIN},{INT64_MAX,INT64_MIN,INT64_MIN},{INT64_MIN,INT64_MAX,INT64_MIN},{INT64_MIN,INT64_MIN,INT64_MAX}}});
    check(near,true);check({},false);
    auto saved=std::fegetround();
    unsigned rounding=0;
    for(int mode:{FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}){
        if(std::fesetround(mode)==0){Stats s;auto r=batch3(near,Mode::filtered,&s);ck(s.certified==0);for(unsigned i=0;i<near.size();++i)ck(r[i]==oracle(near[i]));checks+=near.size();++rounding;}
    }
    ck(std::fesetround(saved)==0);
    std::vector<Candidate> candidates;append(candidates);ck(candidates.size()==3);
    for(auto& c:candidates){auto r=c.factory()(near);for(unsigned i=0;i<near.size();++i)ck(r[i]==oracle(near[i]));checks+=near.size();}
    unsigned rejects=0;try{batch3({},static_cast<Mode>(99));throw std::logic_error("mode");}catch(const std::invalid_argument&){++rejects;}
    ck(sum.native64>0&&(sum.fixed+sum.gmp)>0);if(filter_available())ck(sum.certified>0);
    std::cout<<"checks="<<checks<<" native64="<<sum.native64<<" certified="<<sum.certified<<" fixed="<<sum.fixed<<" gmp="<<sum.gmp<<" rounding="<<rounding<<" rejects="<<rejects<<"\n";
}
