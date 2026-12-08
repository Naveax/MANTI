#pragma once
#include <gmpxx.h>
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <type_traits>
namespace manti::geometry71 {
using I=std::int64_t;using Z=mpz_class;
template<class T> using P2=std::array<T,2>;
template<class T> using P3=std::array<T,3>;
enum class Mode {gmp,adaptive};
enum class Location {outside,boundary,inside,degenerate};
struct Stats {std::size_t native=0,gmp=0;};
inline Z integer(I v){
    auto mag=v<0?std::uint64_t(0)-static_cast<std::uint64_t>(v):static_cast<std::uint64_t>(v);
    Z z;mpz_import(z.get_mpz_t(),1,-1,sizeof(mag),0,0,&mag);if(v<0)z=-z;return z;
}
template<class T,std::size_t N> std::array<T,N> convert(const std::array<I,N>& p){
    std::array<T,N> r{};
    for(std::size_t i=0;i<N;++i){if constexpr(std::is_same_v<T,Z>)r[i]=integer(p[i]);else r[i]=static_cast<T>(p[i]);}
    return r;
}
template<class T> int sign(const T& v){return (v>0)-(v<0);}
template<class T> T det2(const P2<T>& a,const P2<T>& b,const P2<T>& c){
    T x=b[0]-a[0],y=b[1]-a[1],u=c[0]-a[0],v=c[1]-a[1];return T(x*v-y*u);
}
template<class T> T det3(const P3<T>& a,const P3<T>& b,const P3<T>& c,const P3<T>& d){
    T x=b[0]-a[0],y=b[1]-a[1],z=b[2]-a[2];
    T u=c[0]-a[0],v=c[1]-a[1],w=c[2]-a[2];
    T p=d[0]-a[0],q=d[1]-a[1],r=d[2]-a[2];
    return T(x*(v*r-w*q)-y*(u*r-w*p)+z*(u*q-v*p));
}
template<class T,std::size_t N> T dist2(const std::array<T,N>& a,const std::array<T,N>& b){
    T sum=0;for(std::size_t i=0;i<N;++i){T d=a[i]-b[i];sum+=d*d;}return sum;
}
template<class T> bool on_segment(const P2<T>& a,const P2<T>& b,const P2<T>& p){
    return sign(det2(a,b,p))==0&&p[0]>=std::min(a[0],b[0])&&p[0]<=std::max(a[0],b[0])&&p[1]>=std::min(a[1],b[1])&&p[1]<=std::max(a[1],b[1]);
}
template<class T> bool segments(const P2<T>& a,const P2<T>& b,const P2<T>& c,const P2<T>& d){
    int x=sign(det2(a,b,c)),y=sign(det2(a,b,d)),u=sign(det2(c,d,a)),v=sign(det2(c,d,b));
    return (x*y<0&&u*v<0)||(!x&&on_segment(a,b,c))||(!y&&on_segment(a,b,d))||(!u&&on_segment(c,d,a))||(!v&&on_segment(c,d,b));
}
template<class T> Location triangle(const P2<T>& a,const P2<T>& b,const P2<T>& c,const P2<T>& p){
    int o=sign(det2(a,b,c));if(!o)return Location::degenerate;
    int x=sign(det2(a,b,p))*o,y=sign(det2(b,c,p))*o,z=sign(det2(c,a,p))*o;
    if(x<0||y<0||z<0)return Location::outside;
    return !x||!y||!z?Location::boundary:Location::inside;
}
// Conservative coordinate bounds. 2D products < 2^123; 3D triple products <=2^123,
// sum of six terms <2^126. Squared distances sum <2^125. No checked overflow needed.
template<std::size_t N> bool bounded(const std::array<I,N>& p,I bound){
    for(auto x:p)if(x<-bound||x>bound)return false;return true;
}
template<std::size_t N,class... P> bool eligible(Mode mode,I bound,const std::array<I,N>& first,const P&... rest){
#if defined(__SIZEOF_INT128__)
    return mode==Mode::adaptive&&bounded(first,bound)&&(bounded(rest,bound)&&...);
#else
    (void)mode;(void)bound;(void)first;return false;
#endif
}
inline constexpr I bound2=I(1)<<60,bound3=I(1)<<40;
inline int orientation2(const P2<I>& a,const P2<I>& b,const P2<I>& c,Mode m=Mode::adaptive,Stats* s=nullptr){
#if defined(__SIZEOF_INT128__)
    if(eligible(m,bound2,a,b,c)){if(s)++s->native;return sign(det2(convert<__int128>(a),convert<__int128>(b),convert<__int128>(c)));}
#endif
    if(s)++s->gmp;return sign(det2(convert<Z>(a),convert<Z>(b),convert<Z>(c)));
}
inline int orientation3(const P3<I>& a,const P3<I>& b,const P3<I>& c,const P3<I>& d,Mode m=Mode::adaptive,Stats* s=nullptr){
#if defined(__SIZEOF_INT128__)
    if(eligible(m,bound3,a,b,c,d)){if(s)++s->native;return sign(det3(convert<__int128>(a),convert<__int128>(b),convert<__int128>(c),convert<__int128>(d)));}
#endif
    if(s)++s->gmp;return sign(det3(convert<Z>(a),convert<Z>(b),convert<Z>(c),convert<Z>(d)));
}
template<std::size_t N> int compare_distance(const std::array<I,N>& a,const std::array<I,N>& b,const std::array<I,N>& c,const std::array<I,N>& d,Mode m=Mode::adaptive,Stats* s=nullptr){
    static_assert(N==2||N==3,"dimension");
#if defined(__SIZEOF_INT128__)
    if(eligible(m,bound2,a,b,c,d)){if(s)++s->native;auto x=dist2(convert<__int128>(a),convert<__int128>(b)),y=dist2(convert<__int128>(c),convert<__int128>(d));return (x>y)-(x<y);}
#endif
    if(s)++s->gmp;auto x=dist2(convert<Z>(a),convert<Z>(b)),y=dist2(convert<Z>(c),convert<Z>(d));return (x>y)-(x<y);
}
inline bool intersects(const P2<I>& a,const P2<I>& b,const P2<I>& c,const P2<I>& d,Mode m=Mode::adaptive,Stats* s=nullptr){
#if defined(__SIZEOF_INT128__)
    if(eligible(m,bound2,a,b,c,d)){if(s)++s->native;return segments(convert<__int128>(a),convert<__int128>(b),convert<__int128>(c),convert<__int128>(d));}
#endif
    if(s)++s->gmp;return segments(convert<Z>(a),convert<Z>(b),convert<Z>(c),convert<Z>(d));
}
inline Location locate(const P2<I>& a,const P2<I>& b,const P2<I>& c,const P2<I>& p,Mode m=Mode::adaptive,Stats* s=nullptr){
#if defined(__SIZEOF_INT128__)
    if(eligible(m,bound2,a,b,c,p)){if(s)++s->native;return triangle(convert<__int128>(a),convert<__int128>(b),convert<__int128>(c),convert<__int128>(p));}
#endif
    if(s)++s->gmp;return triangle(convert<Z>(a),convert<Z>(b),convert<Z>(c),convert<Z>(p));
}
}
