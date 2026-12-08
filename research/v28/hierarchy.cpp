#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
template<class F> int evaluate(size_t n,const int32_t* parent,const uint32_t* order,const F* local,const F* previous,const F* world,F* out,bool force,size_t* counts){
 std::vector<uint8_t> dirty(n,0);counts[0]=counts[1]=0;
 if(!force && !memcmp(local,previous,n*12*sizeof(F))){memcpy(out,world,n*12*sizeof(F));return 1;}
 if(!force)memcpy(out,world,n*12*sizeof(F));
 for(size_t z=0;z<n;++z){size_t i=order[z];int32_t p=parent[i];const F*l=local+12*i;F*o=out+12*i;
 if(!force && !(p>=0&&dirty[p]) && !memcmp(l,previous+12*i,12*sizeof(F)))continue;
 ++counts[0];if(p<0)memcpy(o,l,12*sizeof(F));else{const F*a=out+12*size_t(p);for(int r=0;r<3;++r)for(int c=0;c<4;++c){F v=(a[4*r]*l[c]+a[4*r+1]*l[4+c])+a[4*r+2]*l[8+c];o[4*r+c]=c==3?v+a[4*r+3]:v;}}
 for(int k=0;k<12;++k)if(!std::isfinite(o[k])||std::abs(o[k])>F(1e10))return 0;
 dirty[i]=force||memcmp(o,world+12*i,12*sizeof(F));counts[1]+=dirty[i];
 }return 1;
}
extern "C" int hierarchy(int d,size_t n,const int32_t*p,const uint32_t*order,const void*l,const void*prev,const void*w,void*out,int force,size_t*counts){try{if(d==4)return evaluate(n,p,order,(const float*)l,(const float*)prev,(const float*)w,(float*)out,force,counts);if(d==8)return evaluate(n,p,order,(const double*)l,(const double*)prev,(const double*)w,(double*)out,force,counts);return 0;}catch(...){return 0;}}
