#include "coverage.hpp"
#include <random>
#include <iostream>
using namespace manti::geometry140;
void ck(bool b){if(!b)throw std::runtime_error("V140 parity");}
int main(){
    std::mt19937_64 rng(1400101);std::size_t checks=0,rejects=0;
    for(unsigned n:{0u,1u,7u,8u,9u,15u,16u,17u,31u,32u,33u,63u,64u,65u,257u,1025u})
        for(unsigned k:{0u,1u,2u,8u,32u})for(unsigned profile=0;profile<7;++profile){
            ByteRows rows(k,Bytes(n));Summary ref;ref.rows.resize(k);
            std::vector<bool> covered(n,false);
            for(unsigned i=0;i<k;++i)for(unsigned j=0;j<n;++j){
                unsigned c=profile<4?profile:profile==4?unsigned(rng()%4):profile==5?(i+j)%4:(j%17?0:2);
                rows[i][j]=static_cast<std::uint8_t>(c);++ref.rows[i][c];covered[j]=covered[j]||c==1||c==2;
            }
            for(bool v:covered)ref.covered+=v;
            ck(summarize(manti::geometry139::encode_rows(rows),n)==ref);
            ck(summarize_bytes(rows,n)==ref);ck(scalar(rows,n)==ref);checks+=3*(4*k+1);
        }
    // All ordered two-row code pairs, including degenerate exclusion.
    for(unsigned x=0;x<4;++x)for(unsigned y=0;y<4;++y){
        ByteRows rows{{static_cast<std::uint8_t>(x)},{static_cast<std::uint8_t>(y)}};
        ck(summarize(manti::geometry139::encode_rows(rows),1).covered==unsigned(x==1||x==2||y==1||y==2));++checks;
    }
    auto invalid=[&](auto fn){try{fn();throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}};
    invalid([&]{summarize(Planes{PlaneRow(1)},2);});
    invalid([&]{summarize_bytes({Bytes(1)},2);});
    for(unsigned v=4;v<256;++v)for(unsigned j:{0u,31u,32u}){
        ByteRows rows(2,Bytes(33));rows[1][j]=static_cast<std::uint8_t>(v);
        invalid([&]{summarize_bytes(rows,33);});
    }
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<"\n";
}
