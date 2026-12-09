#pragma once
#include "catalog.hpp"
#include <array>
#include <unordered_map>
namespace manti::runtime100 {
namespace classic {
// Independent fixture-specific closed forms evaluated as raw integer
// numerator/denominator arithmetic. No MANTI symbolic planner used.
// Original arbitrary rational representation is accepted, including negative
// denominator; one final normalization. Validate before any GMP arithmetic.
inline Rows raw_formula(unsigned kind,const Rows& rows){
    if(kind>2)throw std::invalid_argument("fixture");
    Rows result;result.reserve(rows.size());mpz_class tmp,aux;
    for(auto& row:rows){
        if(row.size()!=kind+1)throw std::invalid_argument("shape");
        for(auto& v:row)if(mpz_sgn(mpq_denref(v.get_mpq_t()))==0)throw std::domain_error("zero denominator");
        Q out;auto n=mpq_numref(out.get_mpq_t()),d=mpq_denref(out.get_mpq_t());
        auto xn=mpq_numref(row[0].get_mpq_t()),xd=mpq_denref(row[0].get_mpq_t());
        if(kind==0){
            mpz_mul_ui(n,xn,65536);mpz_addmul_ui(n,xd,196605);mpz_set(d,xd);
        }else{
            auto yn=mpq_numref(row[1].get_mpq_t()),yd=mpq_denref(row[1].get_mpq_t());
            mpz_mul(d,xd,yd);mpz_mul(n,xn,yn);
            if(kind==1){
                mpz_mul_ui(n,n,3);mpz_addmul_ui(n,d,4095);
                mpz_mul(tmp.get_mpz_t(),xd,yn);mpz_submul_ui(n,tmp.get_mpz_t(),24570);
                mpz_mul_ui(d,d,12288);
            }else{
                auto zn=mpq_numref(row[2].get_mpq_t()),zd=mpq_denref(row[2].get_mpq_t());
                mpz_mul(n,n,zd);mpz_mul_ui(n,n,6561);
                mpz_mul(tmp.get_mpz_t(),d,zn);mpz_addmul_ui(n,tmp.get_mpz_t(),9840);
                mpz_mul(tmp.get_mpz_t(),xd,yn);mpz_mul(tmp.get_mpz_t(),tmp.get_mpz_t(),zd);
                mpz_submul_ui(n,tmp.get_mpz_t(),3280);mpz_mul(d,d,zd);
            }
        }
        if(mpz_cmp_ui(d,1)!=0)out.canonicalize();
        std::vector<Q> r;r.push_back(std::move(out));result.push_back(std::move(r));
    }return result;
}
using Cell=std::array<I,3>;
struct Hash{
    std::size_t operator()(const Cell& k)const noexcept{
        std::uint64_t h=UINT64_C(14695981039346656037);
        for(auto x:k){h^=static_cast<std::uint64_t>(x);h*=UINT64_C(1099511628211);}
        return static_cast<std::size_t>(h);
    }
};
inline I floor_cell(I x,I r){I q=x/r;return q-(x%r<0);}
inline Cell key(cuda58::Point p,I r){return {floor_cell(p.x,r),floor_cell(p.y,r),floor_cell(p.z,r)};}
// Independent owner-computes hash grid, with identical strict force law.
// Reuses only the original validated force primitive and thread launcher.
inline Points hash_grid(const Contact& c,unsigned workers){
    cuda58::validate(c.points,c.radius);
    std::unordered_map<Cell,std::vector<std::size_t>,Hash> mutable_index;
    mutable_index.reserve(c.points.size());std::vector<Cell> keys;keys.reserve(c.points.size());
    for(std::size_t i=0;i<c.points.size();++i){keys.push_back(key(c.points[i],c.radius));mutable_index[keys.back()].push_back(i);}
    const auto& index=mutable_index;Points out(c.points.size());
    auto w=runtime94::workers_for(c.points.size(),{workers,256});
    runtime94::parallel(w,[&](unsigned k){
        for(auto i=runtime94::boundary(c.points.size(),k,w);i<runtime94::boundary(c.points.size(),k+1,w);++i){
            auto a=keys[i];cuda58::Point sum{};
            for(I x=-1;x<=1;++x)for(I y=-1;y<=1;++y)for(I z=-1;z<=1;++z){
                auto it=index.find({a[0]+x,a[1]+y,a[2]+z});if(it==index.end())continue;
                for(auto j:it->second)if(i!=j)cuda58::add(sum,cuda58::contribution(c.points[i],c.points[j],c.radius));
            }out[i]=sum;
        }
    });return out;
}
// Algorithm-matched control: same known exact O(N) moment method where
// the whole scene qualifies, independent hash-grid otherwise. Not a claim
// of independent implementation of V92's mathematical shortcut.
inline Points moment_or_grid(const Contact& c){
    cuda58::validate(c.points,c.radius);
    auto b=physics92::bounds(c.points);
    if(physics92::complete(b,b,c.radius))return physics92::aggregate(c.points,c.radius).force;
    return hash_grid(c,4);
}
}
}
