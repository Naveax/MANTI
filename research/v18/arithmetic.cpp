#include <gmpxx.h>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cstring>
using U=uint64_t; using W=__uint128_t;
static_assert(sizeof(mp_limb_t)==8 && GMP_NUMB_BITS==64);
static void school(const U*a,const U*b,U*c,size_t n,size_t m){
 std::fill(c,c+n+m,0);for(size_t i=0;i<n;i++){W carry=0;for(size_t j=0;j<m;j++){W v=W(a[i])*b[j]+c[i+j]+carry;c[i+j]=U(v);carry=v>>64;}c[i+m]=U(carry);}}
static mpz_class import(const U*a,size_t n){mpz_class x;mpz_import(x.get_mpz_t(),n,-1,8,0,0,a);return x;}
static mpz_class lo(const mpz_class&x,size_t k){mpz_class y;mpz_fdiv_r_2exp(y.get_mpz_t(),x.get_mpz_t(),k);return y;}
static mpz_class hi(const mpz_class&x,size_t k){mpz_class y;mpz_fdiv_q_2exp(y.get_mpz_t(),x.get_mpz_t(),k);return y;}
static mpz_class kar(const mpz_class&a,const mpz_class&b,size_t cutoff){
 size_t n=std::max(mpz_sizeinbase(a.get_mpz_t(),2),mpz_sizeinbase(b.get_mpz_t(),2));if(n<=cutoff||a==0||b==0)return a*b;
 size_t k=(n+1)/2;auto a0=lo(a,k),a1=hi(a,k),b0=lo(b,k),b1=hi(b,k);mpz_class z0=kar(a0,b0,cutoff),z2=kar(a1,b1,cutoff),z1=kar(a0+a1,b0+b1,cutoff)-z0-z2;mpz_class result=z0+(z1<<k)+(z2<<(2*k));return result;
}
// Toom-3: evaluate at 0,1,-1,2,infinity; exact interpolation.
static mpz_class toom(const mpz_class&a,const mpz_class&b,size_t cutoff){
 size_t n=std::max(mpz_sizeinbase(a.get_mpz_t(),2),mpz_sizeinbase(b.get_mpz_t(),2));if(n<=cutoff||a==0||b==0)return a*b;
 size_t k=(n+2)/3;auto a0=lo(a,k),a1=lo(hi(a,k),k),a2=hi(a,2*k),b0=lo(b,k),b1=lo(hi(b,k),k),b2=hi(b,2*k);
 // One-level Toom, optimized GMP children; avoids negative recursion complications.
 mpz_class c0=a0*b0,c4=a2*b2,p1=(a0+a1+a2)*(b0+b1+b2),pm=(a0-a1+a2)*(b0-b1+b2),p2=(a0+2*a1+4*a2)*(b0+2*b1+4*b2);
 mpz_class s=(p1-pm)/2,c2=(p1+pm)/2-c0-c4,c3=((p2-c0-4*c2-16*c4)/2-s)/3,c1=s-c3;
 mpz_class result=c0+(c1<<k)+(c2<<(2*k))+(c3<<(3*k))+(c4<<(4*k));return result;
}
extern "C" void multiply(const U*a,const U*b,U*c,size_t count,size_t n,size_t m,int mode,size_t cutoff){
 for(size_t i=0;i<count;i++){const U*x=a+i*n,*y=b+i*m;U*z=c+i*(n+m);
 if(mode==0)school(x,y,z,n,m);else if(mode==1){if(n>=m)mpn_mul(z,x,n,y,m);else mpn_mul(z,y,m,x,n);}else {auto X=import(x,n),Y=import(y,m);mpz_class Z;if(mode==2)Z=X*Y;else if(mode==3)Z=kar(X,Y,cutoff);else Z=toom(X,Y,cutoff);std::fill(z,z+n+m,0);size_t used;mpz_export(z,&used,-1,8,0,0,Z.get_mpz_t());}}}
// Prefix scan of per-word generate/propagate. CPU implementation is sequential across scan stages.
extern "C" void add_batch(const U*a,const U*b,U*c,U*carry,size_t count,size_t n,int mode){
 std::vector<unsigned char> g(n),p(n);
 for(size_t k=0;k<count;k++){const U*x=a+k*n,*y=b+k*n;U*z=c+k*n;U q=0;
 if(mode==0){for(size_t i=0;i<n;i++){W s=W(x[i])+y[i]+q;z[i]=U(s);q=s>>64;}}
 else if(mode==1){q=mpn_add_n(z,x,y,n);}
 else {for(size_t i=0;i<n;i++){z[i]=x[i]+y[i];g[i]=z[i]<x[i];p[i]=z[i]==UINT64_MAX;}for(size_t d=1;d<n;d*=2){for(size_t i=n;i-->d;){g[i]=g[i]|(p[i]&g[i-d]);p[i]&=p[i-d];}}for(size_t i=1;i<n;i++)z[i]+=g[i-1];q=g[n-1];}carry[k]=q;}}
