#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
// Unsigned modular arithmetic. L little-endian limbs; 32-bit limbs portable to CUDA.
template<class W, class D, int L> struct Wide {
 W v[L]{};
 static constexpr unsigned B=sizeof(W)*8, N=B*L;
 HD static Wide add(const Wide&a,const Wide&b){Wide r; D c=0;for(int i=0;i<L;i++){D t=D(a.v[i])+b.v[i]+c;r.v[i]=W(t);c=t>>B;}return r;}
 HD static Wide sub(const Wide&a,const Wide&b){Wide r;W c=0;for(int i=0;i<L;i++){W t=a.v[i]-b.v[i];W d=t-c;c=(a.v[i]<b.v[i])|(t<c);r.v[i]=d;}return r;}
 HD static Wide mul(const Wide&a,const Wide&b){Wide r;for(int i=0;i<L;i++){D c=0;for(int j=0;j<L-i;j++){D t=D(a.v[i])*b.v[j]+r.v[i+j]+c;r.v[i+j]=W(t);c=t>>B;}}return r;}
 HD static Wide bit(const Wide&a,const Wide&b,int op){Wide r;for(int i=0;i<L;i++)r.v[i]=op==3?a.v[i]^b.v[i]:op==4?a.v[i]&b.v[i]:a.v[i]|b.v[i];return r;}
 HD static Wide shift(const Wide&a,unsigned s,bool left){Wide r;if(s>=N)return r;unsigned k=s/B,t=s%B;for(unsigned i=0;i<L;i++){if(left){if(i>=k){r.v[i]=a.v[i-k]<<t;if(t&&i>k)r.v[i]|=a.v[i-k-1]>>(B-t);}}else if(i+k<L){r.v[i]=a.v[i+k]>>t;if(t&&i+k+1<L)r.v[i]|=a.v[i+k+1]<<(B-t);}}return r;}
 HD static bool less(const Wide&a,const Wide&b){for(int i=L-1;i>=0;i--){if(a.v[i]!=b.v[i])return a.v[i]<b.v[i];}return false;}
 HD static bool zero(const Wide&a){for(int i=0;i<L;i++)if(a.v[i])return false;return true;}
 HD static Wide divide(const Wide&a,const Wide&b,bool rem){Wide q,r;if(zero(b))return q;for(int i=N-1;i>=0;i--){bool carry=r.v[L-1]>>(B-1);r=shift(r,1,true);r.v[0]|=(a.v[i/B]>>(i%B))&1;if(carry||!less(r,b)){r=sub(r,b);q.v[i/B]|=W(1)<<(i%B);}}return rem?r:q;}
 HD static unsigned length(const Wide&a){for(int i=L-1;i>=0;i--)if(a.v[i]){W x=a.v[i];unsigned n=0;while(x){x>>=1;n++;}return i*B+n;}return 0;}
 HD static Wide div_aligned(const Wide&a,const Wide&b,bool rem){Wide q;if(zero(b))return q;if(less(a,b))return rem?a:q;
 // Exact power-of-two case: quotient shift, remainder low-bit mask via subtraction.
 int at=-1;for(int i=0;i<L;i++)if(b.v[i]){if(at>=0 || (b.v[i]&(b.v[i]-1))!=0){at=-2;break;}at=i;}
 if(at>=0){unsigned k=unsigned(at)*B;W w=b.v[at];while(w>1){w>>=1;k++;}q=shift(a,k,false);return rem?sub(a,shift(q,k,true)):q;}
 // fast single-limb divisor
 bool single=true;for(int i=1;i<L;i++)if(b.v[i])single=false;
 if(single){D c=0;for(int i=L-1;i>=0;i--){D t=(c<<B)|a.v[i];q.v[i]=W(t/b.v[0]);c=t%b.v[0];}if(rem){Wide r;r.v[0]=W(c);return r;}return q;}
 Wide r=a;int k=int(length(a))-int(length(b));Wide d=shift(b,k,true);for(;k>=0;k--){if(!less(r,d)){r=sub(r,d);q.v[k/B]|=W(1)<<(k%B);}d=shift(d,1,false);}return rem?r:q;}
 HD static Wide eval(const Wide&a,const Wide&b,unsigned s,int op){switch(op){case 0:return add(a,b);case 1:return sub(a,b);case 2:return mul(a,b);case 3:case 4:case 5:return bit(a,b,op);case 6:return shift(a,s,true);case 7:return shift(a,s,false);case 8:return divide(a,b,false);case 9:return divide(a,b,true);default:return {};}}
};
