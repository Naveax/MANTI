#pragma once
#include "../v77/liveness.hpp"
#include "../v69/batch.hpp"
#include <cstdint>
#include <numeric>
#include <variant>
#if !defined(__SIZEOF_INT128__)
#error "V90 requires int128; use existing GMP routes on other compilers"
#endif
namespace manti::dag90 {
using dag66::Q;using dag66::Id;using dag66::Op;using dag66::Builder;using dag69::Rows;
using I=std::int64_t;using W=__int128;using U=unsigned __int128;
inline constexpr I limit=(I(1)<<62)-1;
struct Small {I n=0,d=1;};
inline U magnitude(W x)noexcept{return x<0?U(0)-static_cast<U>(x):static_cast<U>(x);}
inline U gcd(U a,U b)noexcept{
    if((a>>64)==0&&(b>>64)==0)return std::gcd(static_cast<std::uint64_t>(a),static_cast<std::uint64_t>(b));
    while(b){U r=a%b;a=b;b=r;if((a>>64)==0&&(b>>64)==0)return std::gcd(static_cast<std::uint64_t>(a),static_cast<std::uint64_t>(b));}
    return a;
}
inline void set_z(mpz_ptr out,W x){
    auto v=magnitude(x);std::uint64_t limbs[]={static_cast<std::uint64_t>(v),static_cast<std::uint64_t>(v>>64)};
    mpz_import(out,2,-1,sizeof(limbs[0]),0,0,limbs);if(x<0)mpz_neg(out,out);
}
inline bool read_small(mpz_srcptr z,I& x){
    if(mpz_sizeinbase(z,2)>62)return false;
    if constexpr(sizeof(long)>=sizeof(I)){x=static_cast<I>(mpz_get_si(z));}
    else {std::uint64_t mag=0;std::size_t count=0;mpz_export(&mag,&count,-1,sizeof(mag),0,0,z);x=mpz_sgn(z)<0?-static_cast<I>(mag):static_cast<I>(mag);}
    return true;
}
struct Counters {std::size_t native_ops=0,gmp_ops=0,promoted=0,narrowed=0;};
class Number {
    std::variant<Small,Q> data_{Small{}};
    explicit Number(Small s):data_(s){}
    explicit Number(Q q):data_(std::move(q)){}
    static Number canonical_result(Q q){
        I n,d;
        if(read_small(mpq_numref(q.get_mpq_t()),n)&&read_small(mpq_denref(q.get_mpq_t()),d))return Number(Small{n,d});
        return Number(std::move(q));
    }
    static Number normalize(W n,W d){
        // For native operands each absolute component < 2^62. Products
        // < 2^124 and a sum/difference < 2^125: all signed int128 safe.
        if(!d)throw std::domain_error("division by zero");
        if(!n)return Number(Small{});
        if(d<0){n=-n;d=-d;}
        if(d!=1){auto g=gcd(magnitude(n),static_cast<U>(d));if(g!=1){n/=static_cast<W>(g);d/=static_cast<W>(g);}}
        if(magnitude(n)<=static_cast<U>(limit)&&d<=limit)return Number(Small{static_cast<I>(n),static_cast<I>(d)});
        Q q;set_z(mpq_numref(q.get_mpq_t()),n);set_z(mpq_denref(q.get_mpq_t()),d);
        // Already canonical: positive denominator, gcd=1.
        return Number(std::move(q));
    }
public:
    Number()=default;
    bool small()const noexcept{return std::holds_alternative<Small>(data_);}
    static Number from(const Q& q){
        auto n=mpq_numref(q.get_mpq_t()),d=mpq_denref(q.get_mpq_t());
        if(mpz_sgn(d)==0)throw std::domain_error("zero denominator");
        I a,b;
        if(read_small(n,a)&&read_small(d,b)){
            if(b==1)return Number(Small{a,1});
            return normalize(a,b);
        }
        return canonical_result(dag66::canonical(q));
    }
    Q rational()const{
        if(!small())return std::get<Q>(data_);
        auto x=std::get<Small>(data_);
        if constexpr(sizeof(long)>=sizeof(I))return Q(static_cast<long>(x.n),static_cast<unsigned long>(x.d));
        else{Q q;set_z(mpq_numref(q.get_mpq_t()),x.n);set_z(mpq_denref(q.get_mpq_t()),x.d);return q;}
    }
    static Number calculate(Op op,const Number& a,const Number& b,Counters& s){
        if(a.small()&&b.small()){
            auto x=std::get<Small>(a.data_),y=std::get<Small>(b.data_);
            W n=0,d=1;
            switch(op){
                case Op::add:if(x.d==y.d){n=W(x.n)+y.n;d=x.d;}else{n=W(x.n)*y.d+W(y.n)*x.d;d=W(x.d)*y.d;}break;
                case Op::sub:if(x.d==y.d){n=W(x.n)-y.n;d=x.d;}else{n=W(x.n)*y.d-W(y.n)*x.d;d=W(x.d)*y.d;}break;
                case Op::mul:n=W(x.n)*y.n;d=W(x.d)*y.d;break;
                case Op::div:if(!y.n)throw std::domain_error("division by zero");n=W(x.n)*y.d;d=W(x.d)*y.n;break;
                default:throw std::invalid_argument("arithmetic");
            }
            auto r=normalize(n,d);++s.native_ops;if(!r.small())++s.promoted;return r;
        }
        auto r=canonical_result(dag66::apply(op,a.rational(),b.rational()));++s.gmp_ops;if(r.small())++s.narrowed;return r;
    }
};
struct Result {Rows outputs;Counters stats;};
class Batch {
    dag77::Plan plan_;std::vector<Number> constants_,slots_;
public:
    Batch(const Builder& b,const std::vector<Id>& out):plan_(b,out),constants_(plan_.instructions().size()),slots_(plan_.stats().slots){
        for(std::size_t i=0;i<constants_.size();++i)if(plan_.instructions()[i].op==Op::constant)constants_[i]=Number::from(plan_.instructions()[i].value);
    }
    const auto& inputs()const noexcept{return plan_.inputs();}
    const auto& plan_stats()const noexcept{return plan_.stats();}
private:
    template<class Emit> Counters execute(const Rows& rows,std::size_t lo,std::size_t hi,Emit emit){
        if(lo>hi||hi>rows.size())throw std::out_of_range("row range");
        for(auto i=lo;i<hi;++i)if(rows[i].size()!=inputs().size())throw std::invalid_argument("input count");
        Counters s;
        for(auto row_index=lo;row_index<hi;++row_index){
            const auto& row=rows[row_index];
            for(std::size_t i=0;i<constants_.size();++i){
                const auto& n=plan_.instructions()[i];Number next;
                if(n.op==Op::input)next=Number::from(row[n.a]);
                else if(n.op==Op::constant)next=constants_[i];
                else next=Number::calculate(n.op,slots_[n.a],slots_[n.b],s);
                slots_[n.dst]=std::move(next);
            }
            std::vector<Q> out;out.reserve(plan_.output_slots().size());
            for(auto i:plan_.output_slots())out.push_back(slots_[i].rational());

            emit(row_index,std::move(out));
        }return s;
    }
public:
    Result evaluate(const Rows& rows){
        Result result;result.outputs.reserve(rows.size());
        result.stats=execute(rows,0,rows.size(),[&](std::size_t,std::vector<Q>&& row){result.outputs.push_back(std::move(row));});
        return result;
    }
    // The caller must provide a separate pre-sized output batch and exclusive
    // ownership of [lo,hi). On failure that range may be partially written.
    // A transactional caller publishes results only after all workers succeed.
    Counters evaluate_into(const Rows& rows,std::size_t lo,std::size_t hi,Rows& dst){
        if(&rows==&dst||dst.size()!=rows.size())throw std::invalid_argument("output storage");
        return execute(rows,lo,hi,[&](std::size_t i,std::vector<Q>&& row){dst[i]=std::move(row);});
    }
};
}
