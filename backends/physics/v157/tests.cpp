#include "session.hpp"
#include "../v154/session.hpp"
#include <random>
#include <iostream>
#include <gmpxx.h>
#include <string>
#include <array>
using namespace manti::physics157;
void check(bool b,int line){if(!b)throw std::runtime_error("V157 parity at line "+std::to_string(line));}
#define ck(expr) check((expr),__LINE__)
// Independent arbitrary precision force oracle; not the production pair function.
Points oracle(const Points& p,I r){
    std::vector<std::array<mpz_class,3>> sums(p.size());
    auto z=[](I x){return mpz_class(std::to_string(x));};
    mpz_class rr=z(r)*z(r);
    for(std::size_t i=0;i<p.size();++i)for(std::size_t j=i+1;j<p.size();++j){
        std::array<mpz_class,3> d{z(p[i].x)-z(p[j].x),z(p[i].y)-z(p[j].y),z(p[i].z)-z(p[j].z)};
        mpz_class d2=d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
        if(d2>=rr)continue;
        for(unsigned a=0;a<3;++a){mpz_class v=(rr-d2)*d[a];sums[i][a]+=v;sums[j][a]-=v;}
    }
    Points out;for(auto& s:sums)out.push_back({std::stoll(s[0].get_str()),std::stoll(s[1].get_str()),std::stoll(s[2].get_str())});
    return out;
}
int main(){
    std::mt19937_64 rng(1550101);std::uint64_t checks=0,rigid=0,avoided=0,rebases=0,rejects=0;
    for(I origin:{I(0),-(I(1)<<40)+4096,(I(1)<<40)-4096})for(auto mode:{Mode::frame,Mode::fixed,Mode::sparse})for(unsigned n:{0u,1u,2u,17u,48u,129u}){
        Session s;Points p;
        for(unsigned j=0;j<n;++j)p.push_back({origin+I(j%8)*7,origin+I(j/8)*7,origin});
        I r=64;
        auto verify=[&](Mode m){
            auto a=s.update(p,r,m);ck(a.force==oracle(p,r));checks+=3*p.size();
            ck(a.stats.touched_cells<=2*a.stats.crossings);
            auto pairs=std::uint64_t(p.size())*(p.size()?p.size()-1:0)/2;
            ck(a.stats.old_visits+a.stats.old_cancelled<=pairs&&a.stats.new_visits+a.stats.new_cancelled<=pairs);
            return a;
        };
        ck(verify(mode).stats.rebuilt);
        for(unsigned k=1;k<=48;++k){
            if(k%8==1||k%8==2){for(auto& x:p){x.x+=65;x.y-=63;x.z+=1;}}
            else if(k%8==3&&n){p[0].x+=1;}
            else if(k%8==4&&n){for(auto& x:p){x.x-=64;x.y+=62;}p[0].z+=2;}
            else if(k%8==5&&n){p[n/2].x-=65;p[0].y+=2;}
            else if(k%8==6){for(unsigned j=0;j<n;j+=3)p[j].x+=I(rng()%7)-3;}
            else if(k%8==7&&n>1)std::swap(p.front(),p.back());
            auto a=verify(mode);
            if(mode!=Mode::fixed&&n&&(k%8==1||k%8==2)){
                ck(a.stats.rigid_reused&&!a.stats.index_rebuilt&&!a.stats.rebuilt&&a.stats.old_visits==0&&a.stats.new_visits==0);++rigid;
            }
            if(mode!=Mode::fixed&&n>1&&k%8==3){ck(!a.stats.rebuilt&&!a.stats.index_rebuilt&&a.stats.dirty==1);++avoided;}
            if(mode!=Mode::fixed&&n>=17&&k%8==4&&n/2!=0){ck(a.stats.frame_shifted&&!a.stats.rebuilt&&a.stats.dirty==1);++avoided;}
            if(mode==Mode::sparse&&a.stats.sparse_publish){ck(a.stats.point_writes==a.stats.dirty);ck(a.stats.dirty<=n/16+1);}
            auto same=verify(mode);ck(same.stats.dirty==0&&!same.stats.rebuilt);
            if(n&&k%8==2){
                auto bad=p;bad[0].x=INT64_MAX;
                try{s.update(bad,r,mode);throw std::logic_error("coordinate accepted");}catch(const std::range_error&){++rejects;}
                ck(verify(mode).stats.dirty==0);
            }
        }
        // Explicit policy switch with nonzero frame, radius and size changes.
        verify(mode==Mode::frame?Mode::fixed:Mode::frame);
        ++r;ck(verify(mode).stats.rebuilt);
        p.push_back({origin,origin,origin});ck(verify(mode).stats.rebuilt);
        try{s.update(p,0,mode);throw std::logic_error("radius accepted");}catch(const std::invalid_argument&){++rejects;}
        ck(verify(mode).stats.dirty==0);
    }
    // Large offset across the entire legal world, then local overflow.
    // The world input remains legal. Rebase exactly, do not clamp or wrap.
    const I L=manti::cuda58::coordinate_limit;
    for(I sign:{I(-1),I(1)}){
        Session s;Points p(32);
        for(unsigned i=0;i<p.size();++i)p[i]={sign*(L-I(i)-1),0,0};
        ck(s.update(p,64).force==oracle(p,64));
        for(auto& x:p)x.x-=sign*(2*L-128);
        auto a=s.update(p,64);ck(a.stats.rigid_reused&&!a.stats.rebuilt&&a.force==oracle(p,64));
        p[0].x+=sign*3;
        a=s.update(p,64);ck(a.stats.rebased&&a.stats.rebuilt&&a.stats.index_rebuilt&&a.force==oracle(p,64));++rebases;
        p[1].x+=sign*1;
        a=s.update(p,64);ck(!a.stats.rebased&&!a.stats.rebuilt&&a.force==oracle(p,64));
        checks+=12*p.size();
    }
    // Sparse path: one/two dirty IDs, crossing swaps, equal displacement,
    // different displacement, dense fallback and isolated returned output.
    Session sparse;Points q;
    for(unsigned i=0;i<128;++i)q.push_back({I(i%16)*4,I(i/16)*4,0});
    ck(sparse.update(q,64,Mode::sparse).force==oracle(q,64));
    for(auto& x:q){x.x+=65;x.y-=63;}
    ck(sparse.update(q,64,Mode::sparse).stats.rigid_reused);
    std::size_t sparse_cases=0;
    for(unsigned k=0;k<24;++k){
        q[0].x+=65;q[1].x+=k%2?65:-65;
        if(k%3==0)std::swap(q[2],q[3]);
        auto a=sparse.update(q,64,Mode::sparse);
        ck(a.force==oracle(q,64)&&a.stats.sparse_publish&&a.stats.point_writes==a.stats.dirty&&!a.stats.rebuilt);
        ck(a.stats.dirty==(k%3==0?4u:2u));++sparse_cases;
        a.force[0]={123,456,789};ck(sparse.update(q,64,Mode::sparse).force==oracle(q,64));
        checks+=6*q.size();
    }
    for(unsigned i=0;i<32;++i)q[i].y+=17;
    auto dense=sparse.update(q,64,Mode::sparse);ck(!dense.stats.sparse_publish&&dense.force==oracle(q,64));
    std::cout<<"sparse_cases="<<sparse_cases<<"\\n";
    Session empty;ck(empty.update({},64).stats.rebuilt);ck(!empty.update({},64).stats.rebuilt);
    try{empty.update({},64,static_cast<Mode>(99));throw std::logic_error("mode accepted");}catch(const std::invalid_argument&){++rejects;}
    ck(rigid>0&&avoided>0&&rebases==2);
    std::cout<<"checks="<<checks<<" rigid="<<rigid<<" avoided="<<avoided<<" rebases="<<rebases<<" rejects="<<rejects<<"\n";
}
