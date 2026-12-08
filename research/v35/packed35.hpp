#pragma once
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <limits>
#include <algorithm>
namespace u35 {
inline unsigned bits(uint64_t v){return v?64-__builtin_clzll(v):0;}
inline uint64_t zz(int64_t v){return (uint64_t(v)<<1)^uint64_t(-(v<0));}
inline int64_t unzz(uint64_t v){return v&1?-int64_t(v>>1)-1:int64_t(v>>1);}
struct Field {
 size_t n=0;unsigned w=0;std::vector<uint64_t> words;
 static Field pack(const std::vector<uint64_t>&v,unsigned w){if(w>64||v.size()>(SIZE_MAX-63)/64)throw std::invalid_argument("width/length");Field f;f.n=v.size();f.w=w;f.words.resize((v.size()*w+63)/64);for(size_t i=0;i<v.size();++i){auto x=v[i];if(bits(x)>w)throw std::invalid_argument("overflow");if(!w)continue;size_t p=i*w,k=p/64;unsigned s=p%64;f.words[k]|=x<<s;if(s&&w>64-s)f.words[k+1]|=x>>(64-s);}return f;}
 uint64_t get(size_t i)const{if(i>=n)throw std::out_of_range("index");if(!w)return 0;size_t p=i*w,k=p/64;unsigned s=p%64;uint64_t x=words[k]>>s;if(s&&w>64-s)x|=words[k+1]<<(64-s);return w==64?x:x&((uint64_t(1)<<w)-1);}
};
struct SmallBlock {Field numer,denom;static SmallBlock pack(const std::vector<int64_t>&n,const std::vector<uint64_t>&d,unsigned a,unsigned b){if(n.size()!=d.size())throw std::invalid_argument("length");std::vector<uint64_t>x,y; x.reserve(n.size());y.reserve(n.size());for(size_t i=0;i<n.size();++i){if(!d[i]||d[i]>INT64_MAX||n[i]==INT64_MIN)throw std::invalid_argument("small rational");x.push_back(zz(n[i]));y.push_back(d[i]-1);}return {Field::pack(x,a),Field::pack(y,b)};}std::pair<int64_t,uint64_t>get(size_t i)const{return {unzz(numer.get(i)),denom.get(i)+1};}size_t payload()const{return 8*(numer.words.size()+denom.words.size());}};
}
