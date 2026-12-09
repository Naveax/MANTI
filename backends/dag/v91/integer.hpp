#pragma once
#include "../v77/liveness.hpp"
#include "../v69/batch.hpp"
#include <array>
#include <variant>
#include <cstdint>
#if !defined(__SIZEOF_INT128__)
#error "V91 requires unsigned int128"
#endif
namespace manti::dag91 {
using dag66::Q;using dag66::Id;using dag66::Op;using dag66::Builder;using dag69::Rows;
using U=std::uint64_t;using W=unsigned __int128;
struct UInt {
    std::array<U,4> limb{};
    bool zero()const noexcept{return !(limb[0]|limb[1]|limb[2]|limb[3]);}
    unsigned used()const noexcept{for(unsigned i=4;i>0;--i)if(limb[i-1])return i;return 0;}
};
inline int cmp(const UInt& a,const UInt& b)noexcept{
    for(unsigned i=4;i>0;--i)if(a.limb[i-1]!=b.limb[i-1])return a.limb[i-1]<b.limb[i-1]?-1:1;return 0;
}
inline bool add(const UInt& a,const UInt& b,UInt& out)noexcept{
    UInt t;W carry=0;unsigned n=std::max(a.used(),b.used());
    for(unsigned i=0;i<n;++i){W s=W(a.limb[i])+b.limb[i]+carry;t.limb[i]=U(s);carry=s>>64;}
    if(carry){if(n==4)return false;t.limb[n]=U(carry);}
    out=t;return true;
}
// Precondition: a >= b.
inline UInt subtract(const UInt& a,const UInt& b)noexcept{
    UInt t;U borrow=0;
    for(unsigned i=0;i<4;++i){U x=a.limb[i],y=b.limb[i],v=x-y;t.limb[i]=v-borrow;borrow=U(x<y)|U(v<borrow);}
    return t;
}
inline bool multiply(const UInt& a,const UInt& b,UInt& out)noexcept{
    UInt t;unsigned n=a.used(),m=b.used();
    if(!n||!m){out=t;return true;}
    if(n+m>5)return false;
    for(unsigned i=0;i<n;++i){
        W carry=0;
        for(unsigned j=0;j<m;++j){
            unsigned k=i+j;
            if(k>=4){if(carry||(a.limb[i]&&b.limb[j]))return false;continue;}
            // (2^64-1)^2 + two (2^64-1) terms <= 2^128-1.
            W s=W(a.limb[i])*b.limb[j]+t.limb[k]+carry;
            t.limb[k]=U(s);carry=s>>64;
        }
        if(carry){if(i+m>=4)return false;t.limb[i+m]=U(carry);}
    }
    out=t;return true;
}
inline bool divide_word(const UInt& a,U b,UInt& out)noexcept{
    if(!b)return false;UInt t;W rem=0;
    for(unsigned i=a.used();i>0;--i){W v=(rem<<64)|a.limb[i-1];t.limb[i-1]=U(v/b);rem=v%b;}
    if(rem)return false;out=t;return true;
}
inline unsigned bits(const UInt& a)noexcept{
    unsigned n=a.used();return n?(n-1)*64+64-static_cast<unsigned>(__builtin_clzll(a.limb[n-1])):0;
}
inline UInt shift_left(const UInt& a,unsigned s)noexcept{
    // Only called when bits(a)+s <= 256.
    UInt t;unsigned words=s/64,rest=s%64;
    for(unsigned i=0;i<4-words;++i){unsigned k=i+words;t.limb[k]|=a.limb[i]<<rest;
        if(rest&&k+1<4)t.limb[k+1]|=a.limb[i]>>(64-rest);}
    return t;
}
inline bool divide(const UInt& a,const UInt& b,UInt& out)noexcept{
    if(b.zero())return false;
    if(b.used()==1)return divide_word(a,b.limb[0],out);
    if(a.zero()){out={};return true;}
    if(cmp(a,b)<0)return false;
    UInt r=a,t;unsigned shift=bits(a)-bits(b);
    // Exact integer division only; nonintegral quotient uses GMP rational.
    for(unsigned i=shift+1;i>0;--i){unsigned s=i-1;auto d=shift_left(b,s);
        if(cmp(r,d)>=0){r=subtract(r,d);t.limb[s/64]|=U(1)<<(s%64);}}
    if(!r.zero())return false;out=t;return true;
}
struct Integer {UInt mag;bool neg=false;};
inline Integer normalized(Integer x)noexcept{if(x.mag.zero())x.neg=false;return x;}
inline bool read_integer(const Q& q,Integer& out){
    if(mpz_cmp_ui(mpq_denref(q.get_mpq_t()),1)!=0)return false;
    auto n=mpq_numref(q.get_mpq_t());if(mpz_sizeinbase(n,2)>256)return false;
    Integer t;std::size_t count=0;mpz_export(t.mag.limb.data(),&count,-1,sizeof(U),0,0,n);
    t.neg=mpz_sgn(n)<0;out=normalized(t);return true;
}
inline Q to_q(const Integer& x){
    Q q;auto n=mpq_numref(q.get_mpq_t());mpz_import(n,x.mag.used(),-1,sizeof(U),0,0,x.mag.limb.data());
    if(x.neg)mpz_neg(n,n);return q;
}
inline bool calculate_integer(Op op,const Integer& a,const Integer& b,Integer& out){
    Integer t;
    if(op==Op::add||op==Op::sub){
        bool bn=b.neg^(op==Op::sub);
        if(a.neg==bn){if(!add(a.mag,b.mag,t.mag))return false;t.neg=a.neg;}
        else if(cmp(a.mag,b.mag)>=0){t.mag=subtract(a.mag,b.mag);t.neg=a.neg;}
        else{t.mag=subtract(b.mag,a.mag);t.neg=bn;}
    }else if(op==Op::mul){if(!multiply(a.mag,b.mag,t.mag))return false;t.neg=a.neg^b.neg;}
    else if(op==Op::div){
        if(b.mag.zero())throw std::domain_error("division by zero");
        if(!divide(a.mag,b.mag,t.mag))return false;t.neg=a.neg^b.neg;
    }else throw std::invalid_argument("arithmetic");
    out=normalized(t);return true;
}
struct Stats {std::size_t native64=0,native128=0,native256=0,gmp=0,narrowed=0;};
class Number {
    std::variant<Integer,Q> data_{Integer{}};
    explicit Number(Integer x):data_(x){}
    explicit Number(Q x):data_(std::move(x)){}
    static Number from_canonical(Q q){Integer x;if(read_integer(q,x))return Number(x);return Number(std::move(q));}
public:
    Number()=default;
    static Number from(const Q& q){
        if(mpz_sgn(mpq_denref(q.get_mpq_t()))==0)throw std::domain_error("zero denominator");
        Integer x;if(read_integer(q,x))return Number(x);
        return from_canonical(dag66::canonical(q));
    }
    bool native()const noexcept{return std::holds_alternative<Integer>(data_);}
    Q rational()const{return native()?to_q(std::get<Integer>(data_)):std::get<Q>(data_);}
    static Number calculate(Op op,const Number& a,const Number& b,Stats& s){
        if(a.native()&&b.native()){
            Integer x;auto& aa=std::get<Integer>(a.data_);auto& bb=std::get<Integer>(b.data_);
            if(calculate_integer(op,aa,bb,x)){
                auto w=std::max({aa.mag.used(),bb.mag.used(),x.mag.used()});
                if(w<=1)++s.native64;else if(w<=2)++s.native128;else ++s.native256;
                return Number(x);
            }
        }
        ++s.gmp;auto x=from_canonical(dag66::apply(op,a.rational(),b.rational()));if(x.native())++s.narrowed;return x;
    }
};
struct Result{Rows outputs;Stats stats;};
class Batch {
    dag77::Plan plan_;std::vector<Number> slots_,constants_;
public:
    Batch(const Builder& b,const std::vector<Id>& out):plan_(b,out),slots_(plan_.stats().slots),constants_(plan_.instructions().size()){
        for(std::size_t i=0;i<constants_.size();++i)if(plan_.instructions()[i].op==Op::constant)constants_[i]=Number::from(plan_.instructions()[i].value);
    }
    const auto& inputs()const noexcept{return plan_.inputs();}
    const auto& plan_stats()const noexcept{return plan_.stats();}
private:
    template<class Emit> Stats execute(const Rows& rows,std::size_t lo,std::size_t hi,Emit emit){
        if(lo>hi||hi>rows.size())throw std::out_of_range("row range");
        for(auto i=lo;i<hi;++i)if(rows[i].size()!=inputs().size())throw std::invalid_argument("input count");
        Stats s;
        for(auto row_index=lo;row_index<hi;++row_index){
            const auto& row=rows[row_index];
            for(std::size_t i=0;i<constants_.size();++i){const auto& n=plan_.instructions()[i];Number next;
                if(n.op==Op::input)next=Number::from(row[n.a]);
                else if(n.op==Op::constant)next=constants_[i];
                else next=Number::calculate(n.op,slots_[n.a],slots_[n.b],s);
                slots_[n.dst]=std::move(next);}
            std::vector<Q> result;result.reserve(plan_.output_slots().size());
            for(auto i:plan_.output_slots())result.push_back(slots_[i].rational());

            emit(row_index,std::move(result));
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
    Stats evaluate_into(const Rows& rows,std::size_t lo,std::size_t hi,Rows& dst){
        if(&rows==&dst||dst.size()!=rows.size())throw std::invalid_argument("output storage");
        return execute(rows,lo,hi,[&](std::size_t i,std::vector<Q>&& row){dst[i]=std::move(row);});
    }
};
}
