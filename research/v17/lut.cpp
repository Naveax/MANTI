#include <cstdint>
#include <cstddef>
extern "C" void lut_div(const uint8_t*a,const uint8_t*b,uint8_t*q,uint8_t*r,const uint16_t*table,size_t n,unsigned bits){for(size_t i=0;i<n;i++){uint16_t v=table[(unsigned(a[i])<<bits)|b[i]];q[i]=uint8_t(v);r[i]=uint8_t(v>>8);}}
