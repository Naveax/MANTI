#include "coverage.hpp"
#include <random>
#include <iostream>
using namespace manti::geometry142;
using manti::geometry140::ByteRows;using manti::geometry140::scalar;using manti::geometry140::summarize_bytes;
void ck(bool b){if(!b)throw std::runtime_error("V142 parity");}
int main(){
    std::mt19937_64 rng(1420101);std::size_t checks=0,rejects=0;
    for(unsigned n:{0u,1u,7u,8u,9u,15u,16u,17u,31u,32u,33u,63u,64u,65u,257u,1025u})
        for(unsigned k:{0u,1u,2u,8u,32u})for(unsigned profile=0;profile<7;++profile){
            ByteRows rows(k,Bytes(n));Summary ref;ref.rows.resize(k);
            std::vector<bool> covered(n,false);
            for(unsigned i=0;i<k;++i)for(unsigned j=0;j<n;++j){
                unsigned c=profile<4?profile:profile==4?unsigned(rng()%4):profile==5?(i+j)%4:(j%17?0:2);
                rows[i][j]=static_cast<std::uint8_t>(c);++ref.rows[i][c];covered[j]=covered[j]||c==1||c==2;
            }
            for(bool v:covered)ref.covered+=v;
            ck(summarize_resident(manti::geometry139::encode_rows(rows),n)==ref);
            ck(summarize_bytes(rows,n)==ref);ck(scalar(rows,n)==ref);checks+=3*(4*k+1);
        }
    // All ordered two-row code pairs, including degenerate exclusion.
    for(unsigned x=0;x<4;++x)for(unsigned y=0;y<4;++y){
        ByteRows rows{{static_cast<std::uint8_t>(x)},{static_cast<std::uint8_t>(y)}};
        ck(summarize_resident(manti::geometry139::encode_rows(rows),1).covered==unsigned(x==1||x==2||y==1||y==2));++checks;
    }
    for(Point lo:{Point{INT64_MIN,INT64_MAX-16384},Point{0,0},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384};
        for(unsigned n:{0u,1u,7u,8u,9u,31u,255u,256u,257u,513u,1025u})
            for(unsigned count:{0u,1u,2u,8u,32u}){
                Queries q;
                for(unsigned j=0;j<n;++j){
                    unsigned g=j/256;
                    if(g==0)q.push_back({lo[0]+10+I(j%64),lo[1]+10+I(j%64)});
                    else if(g==1)q.push_back({hi[0]-I(j%64),hi[1]-I(j%64)});
                    else if(g==2)q.push_back({lo[0]+I(j%256),lo[1]});
                    else q.push_back(j%3?Point{lo[0]+I(rng()%16385),lo[1]+I(rng()%16385)}:Point{INT64_MAX,INT64_MAX});
                }
                std::vector<Triangle> ts;ByteRows ref;
                for(unsigned k=0;k<count;++k){
                    Triangle t;for(auto& p:t)p={lo[0]+I(rng()%16385),lo[1]+I(rng()%16385)};
                    if(k%4==0)t[2]=t[1];
                    if(k%4==1)t={{{lo[0],lo[1]},{hi[0],lo[1]},{lo[0],hi[1]}}};
                    ts.push_back(t);ref.emplace_back();
                    for(auto p:q)ref.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));
                }
                const auto expected=scalar(ref,n);Batch b(lo,hi,ts,RepeatPolicy::adaptive);
                for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                    if(mode==Mode::avx2&&!native_available())continue;
                    ck(b.summarize(q,mode)==expected);checks+=4*count+1;
                }
            }
    }
    // Exact uniform blocks at asymmetric int64 endpoints, full blocks,
    // partial blocks, degenerate rows, boundary and exterior precedence.
    for(Point lo:{Point{INT64_MIN,INT64_MAX-16384},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384};
        Triangle a{{lo,{hi[0],lo[1]},{lo[0],hi[1]}}},b{{a[2],a[1],a[0]}},d{{lo,lo,hi}};
        std::vector<Triangle> ts{a,b,d};
        Queries q;
        const Point inside{lo[0]+10,lo[1]+10},boundary{lo[0]+10,lo[1]},outside{INT64_MAX,INT64_MAX};
        for(auto p:{inside,boundary,outside,inside,hi})for(unsigned j=0;j<256;++j)q.push_back(p);
        // Block 3 passes the cheap sample but is not uniform.
        q[3*256+1]=hi;q[3*256+254]=lo;
        for(unsigned j=0;j<73;++j)q.push_back(boundary);
        ByteRows ref;
        for(auto t:ts){ref.emplace_back();for(auto p:q)ref.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));}
        const auto expected=scalar(ref,q.size());
        for(auto policy:{RepeatPolicy::off,RepeatPolicy::adaptive}){
            Batch batch(lo,hi,ts,policy);
            for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                if(mode==Mode::avx2&&!native_available())continue;
                RepeatStats stats;ck(batch.summarize(q,mode,&stats)==expected);checks+=4*ts.size()+1;
                if(mode!=Mode::scalar&&native_available()){
                    if(policy==RepeatPolicy::adaptive)ck(stats.uniform_blocks==5&&stats.uniform_points==1096&&stats.plain_blocks==1);
                    else ck(stats.uniform_blocks==0&&stats.uniform_points==0&&stats.plain_blocks==6);
                }else ck(stats.uniform_blocks==0&&stats.uniform_points==0&&stats.plain_blocks==0);
            }
        }
        // No false acceptance of same x with a different y or vice versa.
        for(unsigned axis=0;axis<2;++axis){
            Queries mixed(256,inside);mixed[127][axis]=hi[axis];
            ByteRows ref2;for(auto t:ts){ref2.emplace_back();for(auto p:mixed)ref2.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));}
            RepeatStats stats;ck(Batch(lo,hi,ts,RepeatPolicy::adaptive).summarize(mixed,Mode::adaptive,&stats)==scalar(ref2,mixed.size()));
            ck(stats.uniform_blocks==0);checks+=4*ts.size()+1;
        }
    }
    auto invalid=[&](auto fn){try{fn();throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}};
    invalid([&]{summarize_resident(Planes{manti::geometry139::PlaneRow(1)},2);});
    invalid([&]{summarize_bytes({Bytes(1)},2);});
    for(unsigned v=4;v<256;++v)for(unsigned j:{0u,31u,32u}){
        ByteRows rows(2,Bytes(33));rows[1][j]=static_cast<std::uint8_t>(v);
        invalid([&]{summarize_bytes(rows,33);});
    }
    invalid([&]{Batch bad({0,0},{16385,1},{});});
    Batch b({0,0},{1,1},{});invalid([&]{b.summarize({},static_cast<Mode>(99));});
    invalid([&]{Batch bad({0,0},{1,1},{},static_cast<RepeatPolicy>(99));});
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<"\n";
}
