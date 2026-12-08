#pragma once
#include "contact_filter8.hpp"
#include <variant>
#include <vector>
#include <limits>
#include <type_traits>
#include <stdexcept>
#include <utility>
namespace manti::detail {
class CompactAxis {
    using Storage=std::variant<std::vector<std::int8_t>,std::vector<std::int16_t>,std::vector<std::int32_t>,std::vector<std::int64_t>>;
    Storage data_;
    static unsigned required(std::int64_t x) noexcept {
        if(x>=INT8_MIN&&x<=INT8_MAX)return 0;
        if(x>=INT16_MIN&&x<=INT16_MAX)return 1;
        if(x>=INT32_MIN&&x<=INT32_MAX)return 2;
        return 3;
    }
    template<class T> void promote(){
        auto next=std::visit([](const auto& v){return std::vector<T>(v.begin(),v.end());},data_);
        data_=std::move(next);
    }
    friend class CompactCoordinates;
    void reset(const std::vector<ContactPoint>& p,unsigned axis){
        unsigned width=0;for(const auto& v:p){auto w=required(v[axis]);if(w>width)width=w;}
        Storage next;
        switch(width){
            case 0:next=std::vector<std::int8_t>(p.size());break;
            case 1:next=std::vector<std::int16_t>(p.size());break;
            case 2:next=std::vector<std::int32_t>(p.size());break;
            default:next=std::vector<std::int64_t>(p.size());break;
        }
        std::visit([&](auto& v){using T=typename std::decay_t<decltype(v)>::value_type;for(std::size_t i=0;i<p.size();++i)v[i]=static_cast<T>(p[i][axis]);},next);
        data_=std::move(next);
    }
    void reserve_value(std::int64_t value){
        auto w=required(value);if(w<=data_.index())return;
        if(w==1)promote<std::int16_t>();else if(w==2)promote<std::int32_t>();else promote<std::int64_t>();
    }
    void write(std::size_t i,std::int64_t value) noexcept {
        std::visit([&](auto& v){using T=typename std::decay_t<decltype(v)>::value_type;v[i]=static_cast<T>(value);},data_);
    }
    std::int64_t get(std::size_t i)const noexcept {return std::visit([&](const auto& v){return static_cast<std::int64_t>(v[i]);},data_);}
    unsigned bits()const noexcept {return 8u<<data_.index();}
    std::size_t bytes()const noexcept{return std::visit([](const auto& v){return v.capacity()*sizeof(typename std::decay_t<decltype(v)>::value_type);},data_);}
    template<std::size_t N> void load(const std::array<std::size_t,N>& js,std::array<ContactPoint,N>& out,unsigned axis)const noexcept {
        std::visit([&](const auto& v){for(std::size_t i=0;i<N;++i)out[i][axis]=v[js[i]];},data_);
    }
};
class CompactCoordinates {
    std::array<CompactAxis,3> axes_;
    std::size_t size_=0;
public:
    void reset(const std::vector<ContactPoint>& p){
        CompactCoordinates next;for(unsigned t=0;t<3;++t)next.axes_[t].reset(p,t);next.size_=p.size();*this=std::move(next);
    }
    void set(std::size_t i,const ContactPoint& p){
        if(i>=size_)throw std::out_of_range("compact coordinate index");
        for(unsigned t=0;t<3;++t)axes_[t].reserve_value(p[t]);
        for(unsigned t=0;t<3;++t)axes_[t].write(i,p[t]);
    }
    ContactPoint get(std::size_t i)const {
        if(i>=size_)throw std::out_of_range("compact coordinate index");
        return {axes_[0].get(i),axes_[1].get(i),axes_[2].get(i)};
    }
    std::array<unsigned,3> bits()const noexcept{return {axes_[0].bits(),axes_[1].bits(),axes_[2].bits()};}
    std::size_t inline_bytes()const noexcept{return axes_[0].bytes()+axes_[1].bytes()+axes_[2].bytes();}
    // Internal hot path: indices already validated by spatial grid.
    template<std::size_t N> std::array<ContactPoint,N> load(const std::array<std::size_t,N>& js)const noexcept{
        std::array<ContactPoint,N> out{};for(unsigned t=0;t<3;++t)axes_[t].load(js,out,t);return out;
    }
};
}
