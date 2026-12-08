#pragma once
#include "../v66/exact_dag.hpp"
#include <cstdint>
#include <memory>
#include <type_traits>
#include <variant>
#if !defined(__SIZEOF_INT128__) || !(defined(__GNUC__) || defined(__clang__))
#error "V68 currently requires checked GCC/Clang int128 arithmetic; V66 remains portable GMP fallback"
#endif
namespace manti::dag68 {
using dag66::Q;using dag66::Op;
using Wide=__int128;using UWide=unsigned __int128;
inline constexpr UWide sign_bit=UWide(1)<<127;
inline constexpr Wide wide_max=static_cast<Wide>(sign_bit-1);
inline constexpr Wide wide_min=-wide_max-1;
class Number {
    using Big=std::unique_ptr<Q>;
    using Storage=std::variant<std::int8_t,std::int16_t,std::int32_t,std::int64_t,Wide,Big>;
    Storage data_{std::int8_t(0)};
    static_assert(std::is_nothrow_swappable_v<Storage>,"transactional commit");
    static Q to_q(Wide x){
        UWide mag=x<0?UWide(0)-static_cast<UWide>(x):static_cast<UWide>(x);
        std::uint64_t limbs[2]={static_cast<std::uint64_t>(mag),static_cast<std::uint64_t>(mag>>64)};
        mpz_class z;mpz_import(z.get_mpz_t(),2,-1,sizeof(limbs[0]),0,0,limbs);
        if(x<0)z=-z;return Q(z);
    }
    static Number narrow(Wide x){
        Number n;
        if(x>=INT8_MIN&&x<=INT8_MAX)n.data_=static_cast<std::int8_t>(x);
        else if(x>=INT16_MIN&&x<=INT16_MAX)n.data_=static_cast<std::int16_t>(x);
        else if(x>=INT32_MIN&&x<=INT32_MAX)n.data_=static_cast<std::int32_t>(x);
        else if(x>=INT64_MIN&&x<=INT64_MAX)n.data_=static_cast<std::int64_t>(x);
        else n.data_=x;
        return n;
    }
    Wide integer()const{
        return std::visit([](const auto& x)->Wide{using T=std::decay_t<decltype(x)>;
            if constexpr(std::is_same_v<T,Big>)throw std::logic_error("not native integer");
            else return static_cast<Wide>(x);},data_);
    }
    template<class T> static bool native(Op op,T a,T b,T& out){
        switch(op){
            case Op::add:return !__builtin_add_overflow(a,b,&out);
            case Op::sub:return !__builtin_sub_overflow(a,b,&out);
            case Op::mul:return !__builtin_mul_overflow(a,b,&out);
            case Op::div:{
                if(!b)throw std::domain_error("division by zero");
                const T min=sizeof(T)==16?static_cast<T>(wide_min):static_cast<T>(INT64_MIN);
                if(a==min&&b==-1)return false;
                if(a%b)return false;out=a/b;return true;
            }
            default:throw std::invalid_argument("arithmetic operation");
        }
    }
public:
    Number()=default;
    Number(const Number& other){
        std::visit([this](const auto& x){using T=std::decay_t<decltype(x)>;
            if constexpr(std::is_same_v<T,Big>)data_=std::make_unique<Q>(*x);else data_=x;},other.data_);
    }
    Number(Number&& other) noexcept:data_(std::move(other.data_)){other.data_.template emplace<std::int8_t>(0);}
    Number& operator=(Number x) noexcept{swap(x);return *this;}
    void swap(Number& other)noexcept{data_.swap(other.data_);}
    unsigned width()const noexcept{constexpr unsigned widths[]={8,16,32,64,128,0};return widths[data_.index()];}
    static Number from(Q q){
        q=dag66::canonical(std::move(q));
        if(mpz_cmp_ui(mpq_denref(q.get_mpq_t()),1)==0){
            auto z=mpq_numref(q.get_mpq_t());bool neg=mpz_sgn(z)<0;
            if(mpz_sizeinbase(z,2)<=128){
                std::uint64_t limbs[2]={};std::size_t count=0;
                mpz_export(limbs,&count,-1,sizeof(limbs[0]),0,0,z);
                UWide mag=(static_cast<UWide>(limbs[1])<<64)|limbs[0];
                if(mag<sign_bit||(neg&&mag==sign_bit)){
                    Wide x=neg?(mag==sign_bit?wide_min:-static_cast<Wide>(mag)):static_cast<Wide>(mag);
                    return narrow(x);
                }
            }
        }
        Number n;n.data_=std::make_unique<Q>(std::move(q));return n;
    }
    Q rational()const{if(!width())return *std::get<Big>(data_);return to_q(integer());}
    friend bool operator==(const Number& a,const Number& b){
        if(a.width()&&b.width())return a.integer()==b.integer();
        if(a.width()||b.width())return false; // canonical Big values cannot fit native integer
        return *std::get<Big>(a.data_)==*std::get<Big>(b.data_);
    }
    friend bool operator!=(const Number& a,const Number& b){return !(a==b);}
    friend Number calculate(Op op,const Number& a,const Number& b){
        if(a.width()&&b.width()){
            auto x=a.integer(),y=b.integer();
            if(a.width()<=64&&b.width()<=64){
                std::int64_t out=0;
                if(native(op,static_cast<std::int64_t>(x),static_cast<std::int64_t>(y),out))return narrow(out);
            }
            Wide out=0;if(native(op,x,y,out))return narrow(out);
        }
        return from(dag66::apply(op,a.rational(),b.rational()));
    }
};
}
