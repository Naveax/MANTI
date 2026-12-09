#pragma once
#include "catalog.hpp"
#include <random>
namespace manti::runtime95 {
struct Fixture{Builder graph;std::vector<Id> outputs;};
inline Fixture fixture(unsigned kind){
    using dag66::Op;Builder b;auto x=b.input(),v=x;
    if(kind==0){auto c=b.constant(3),two=b.constant(2);for(unsigned k=0;k<16;++k){v=b.binary(Op::add,v,c);v=b.binary(Op::mul,v,two);v=b.binary(Op::sub,v,c);}}
    else if(kind==1){auto y=b.input();v=b.binary(Op::mul,x,y);auto c=b.constant(Q(1,3)),two=b.constant(2);for(unsigned k=0;k<12;++k){v=b.binary(Op::add,v,c);v=b.binary(Op::div,v,two);v=b.binary(Op::sub,v,y);}}
    else if(kind==2){auto y=b.input(),c=b.input();v=b.binary(Op::mul,x,y);auto three=b.constant(3);for(unsigned k=0;k<8;++k){v=b.binary(Op::add,v,c);v=b.binary(Op::mul,v,three);v=b.binary(Op::sub,v,y);}}
    else throw std::invalid_argument("fixture");return {std::move(b),{v}};
}
inline Rows input(unsigned kind,unsigned n,unsigned mix,std::mt19937_64& rng){
    Rows rows;mpz_class big=1;big<<=160;
    for(unsigned i=0;i<n;++i){
        Q x(static_cast<long>(rng()%127)-63),y(static_cast<long>(rng()%127)-63),z(static_cast<long>(rng()%127)-63);
        if(kind==1||mix==1){x/=1+rng()%7;y/=1+rng()%11;}
        if(kind==2){mpz_class a=1,b=1;a<<=(mix==2?240:120);b<<=(mix==2?120:60);x+=Q(a);y+=Q(b);}
        else if(mix==2&&i%8==0)x+=Q(big);
        if(kind==0)rows.push_back({x});else if(kind==1)rows.push_back({x,y});else rows.push_back({x,y,z});
    }return rows;
}
inline Rows reference(const Fixture& f,const Rows& rows){
    dag66::Engine e(f.graph,f.outputs);Rows out;out.reserve(rows.size());
    for(auto& row:rows){e.reset(row);out.push_back(e.outputs());}return out;
}
// Independent algebraically collapsed GMP expressions, with canonical input.
inline Rows formula(unsigned kind,const Rows& rows){
    Rows out;out.reserve(rows.size());
    for(auto& row:rows){
        auto x=dag66::canonical(row.at(0));Q v;
        if(kind==0)v=65536*x+196605;
        else{auto y=dag66::canonical(row.at(1));
            if(kind==1)v=(x*y+4095*(Q(1,3)-2*y))/4096;
            else{auto c=dag66::canonical(row.at(2));v=6561*x*y+3280*(3*c-y);}}
        out.push_back({std::move(v)});
    }return out;
}
inline Contact scene(unsigned n,I spacing,std::mt19937_64& rng){
    Contact c;for(unsigned i=0;i<n;++i)c.points.push_back({I(i%16)*spacing+I(rng()%3),I((i/16)%16)*spacing+I(rng()%3),I(i/256)*spacing+I(rng()%3)});return c;
}
}
