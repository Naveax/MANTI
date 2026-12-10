#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include <utility>
namespace manti::matrix161 {
using I=std::int64_t;
using Values=std::vector<I>;
constexpr std::size_t max_dim=512;
constexpr I limit=I(1)<<20;
struct Shape{
    std::size_t m,k,n;
    bool operator==(const Shape& b)const noexcept{return m==b.m&&k==b.k&&n==b.n;}
};
inline void validate(Shape s,const Values& a,const Values& b){
    if(!s.m||!s.k||!s.n||s.m>max_dim||s.k>max_dim||s.n>max_dim||a.size()!=s.m*s.k||b.size()!=s.k*s.n)
        throw std::invalid_argument("matrix shape");
    for(const auto* v:{&a,&b})for(auto x:*v)if(x< -limit||x>limit)throw std::range_error("matrix value");
}
// All accepted inputs have magnitude <= 2^20 and k <= 512.
// Full dot <= 2^49; delta <= 2^21; sequential delta intermediates
// bounded by |AB| + 2*k*2^41 <= 5*2^49 < 2^63.
inline Values full_unchecked(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k){
        const I x=a[i*s.k+k];
        for(std::size_t j=0;j<s.n;++j)c[i*s.n+j]+=x*b[k*s.n+j];
    }
    return c;
}
inline Values full(Shape s,const Values& a,const Values& b){
    validate(s,a,b);return full_unchecked(s,a,b);
}
inline Values transposed(Shape s,const Values& a,const Values& b){
    validate(s,a,b);Values bt(s.k*s.n),c(s.m*s.n);
    for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)bt[j*s.k+k]=b[k*s.n+j];
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        I x=0;for(std::size_t k=0;k<s.k;++k)x+=a[i*s.k+k]*bt[j*s.k+k];c[i*s.n+j]=x;
    }
    return c;
}
enum class Mode{rebuild,affected,delta,adaptive};
struct Stats{
    std::uint64_t changes_a=0,changes_b=0,products=0;
    Mode route=Mode::rebuild;
};
struct Result{Values values;Stats stats;};
struct Change{std::size_t index;I delta;};
class Session{
    Shape shape_{0,0,0};Values a_,b_,c_;
public:
    Result update(Shape s,const Values& a,const Values& b,Mode mode=Mode::adaptive){
        validate(s,a,b);
        if(mode!=Mode::rebuild&&mode!=Mode::affected&&mode!=Mode::delta&&mode!=Mode::adaptive)
            throw std::invalid_argument("matrix mode");
        Result out;
        const auto dense=std::uint64_t(s.m)*s.k*s.n;
        if(!(shape_==s)||mode==Mode::rebuild){
            out.values=full_unchecked(s,a,b);out.stats.products=dense;
        }else{
            std::vector<Change> da,db;
            std::vector<unsigned char> rows(s.m),cols(s.n);
            std::size_t nr=0,nc=0;
            for(std::size_t i=0;i<a.size();++i)if(a[i]!=a_[i]){
                da.push_back({i,a[i]-a_[i]});auto row=i/s.k;
                if(!rows[row]){rows[row]=1;++nr;}
            }
            for(std::size_t i=0;i<b.size();++i)if(b[i]!=b_[i]){
                db.push_back({i,b[i]-b_[i]});auto col=i%s.n;
                if(!cols[col]){cols[col]=1;++nc;}
            }
            out.stats.changes_a=da.size();out.stats.changes_b=db.size();
            const auto dcost=std::uint64_t(da.size())*s.n+std::uint64_t(db.size())*s.m;
            const auto acost=(std::uint64_t(nr)*s.n+std::uint64_t(s.m-nr)*nc)*s.k;
            if(mode==Mode::adaptive){
                // Conservative uncalibrated cost guard: strided B updates
                // can be costlier, so weight them twice. No correctness effect.
                const auto weight=std::uint64_t(da.size())*s.n+2*std::uint64_t(db.size())*s.m;
                mode=weight<dense/2&&weight<=acost?Mode::delta:acost<dense/2?Mode::affected:Mode::rebuild;
            }
            out.stats.route=mode;
            if(mode==Mode::rebuild){out.values=full_unchecked(s,a,b);out.stats.products=dense;}
            else{
                out.values=c_;
                if(da.empty()&&db.empty())return out;
                if(mode==Mode::affected){
                    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j)if(rows[i]||cols[j]){
                        I x=0;for(std::size_t k=0;k<s.k;++k)x+=a[i*s.k+k]*b[k*s.n+j];
                        out.values[i*s.n+j]=x;
                    }
                    out.stats.products=acost;
                }else{
                    // A'B' = AB + (A'-A)B + A'(B'-B).
                    // Old B in first pass, NEW A in second includes
                    // cross term exactly once. No approximate update.
                    for(auto d:da){
                        auto i=d.index/s.k,k=d.index%s.k;
                        for(std::size_t j=0;j<s.n;++j)out.values[i*s.n+j]+=d.delta*b_[k*s.n+j];
                    }
                    for(auto d:db){
                        auto k=d.index/s.n,j=d.index%s.n;
                        for(std::size_t i=0;i<s.m;++i)out.values[i*s.n+j]+=a[i*s.k+k]*d.delta;
                    }
                    out.stats.products=dcost;
                }
            }
        }
        // All allocations before publication; outputs own independent storage.
        Values na=a,nb=b,nc=out.values;
        a_.swap(na);b_.swap(nb);c_.swap(nc);shape_=s;
        return out;
    }
};
}
