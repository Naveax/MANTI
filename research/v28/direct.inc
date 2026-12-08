// Load one SIMD batch without materializing a coordinate tile. No FP reassociation.
using V=std::conditional_t<sizeof(F)==4,__m256,__m256d>;
static constexpr size_t lanes=32/sizeof(F);
static V loadvec(const Stream& stream,const Block& b,size_t i){
 const uint8_t*p=stream.buf.data()+b.p;size_t j=i-b.start;
 if(b.raw){auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+j*sizeof(F)));if constexpr(sizeof(F)==4)return _mm256_castsi256_ps(v);else return _mm256_castsi256_pd(v);}
 if(!b.b){if constexpr(sizeof(F)==4)return _mm256_castsi256_ps(_mm256_set1_epi32(uint32_t(b.base)));else return _mm256_castsi256_pd(_mm256_set1_epi64x(b.base));}
 if constexpr(sizeof(F)==4){if(b.b<=25){auto bit=_mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(int(j)),_mm256_setr_epi32(0,1,2,3,4,5,6,7)),_mm256_set1_epi32(b.b));auto v=_mm256_i32gather_epi32(reinterpret_cast<const int*>(p),_mm256_srli_epi32(bit,3),1);v=_mm256_and_si256(_mm256_srlv_epi32(v,_mm256_and_si256(bit,_mm256_set1_epi32(7))),_mm256_set1_epi32((1u<<b.b)-1));v=_mm256_xor_si256(_mm256_sllv_epi32(v,_mm256_set1_epi32(b.s)),_mm256_set1_epi32(uint32_t(b.base)));return _mm256_castsi256_ps(v);}}
 else{if(b.b<=57){size_t k=j*b.b;auto bit=_mm256_setr_epi64x(k,k+b.b,k+2*b.b,k+3*b.b);auto v=_mm256_i64gather_epi64(reinterpret_cast<const long long*>(p),_mm256_srli_epi64(bit,3),1);v=_mm256_and_si256(_mm256_srlv_epi64(v,_mm256_and_si256(bit,_mm256_set1_epi64x(7))),_mm256_set1_epi64x((uint64_t(1)<<b.b)-1));v=_mm256_xor_si256(_mm256_sllv_epi64(v,_mm256_set1_epi64x(b.s)),_mm256_set1_epi64x(b.base));return _mm256_castsi256_pd(v);}}
 alignas(32) U u[lanes];stream.decode(b,i,lanes,u);auto v=_mm256_load_si256(reinterpret_cast<const __m256i*>(u));if constexpr(sizeof(F)==4)return _mm256_castsi256_ps(v);else return _mm256_castsi256_pd(v);
}
static V splat(F v){if constexpr(sizeof(F)==4)return _mm256_set1_ps(v);else return _mm256_set1_pd(v);}
static V mul(V a,V b){if constexpr(sizeof(F)==4)return _mm256_mul_ps(a,b);else return _mm256_mul_pd(a,b);}
static V add(V a,V b){if constexpr(sizeof(F)==4)return _mm256_add_ps(a,b);else return _mm256_add_pd(a,b);}
static void store(F* p,V v){if constexpr(sizeof(F)==4)_mm256_storeu_ps(p,v);else _mm256_storeu_pd(p,v);}
void group_direct(size_t q,const F*m,F*out){size_t i=off[q],e=off[q+1];if(i==e)return;const F*W=w.data()+4*q;const uint32_t*K=j.data()+4*q;
 if(constant[q]){F o[3];point(values.data()+3*q,o,m,W,K);for(;i<e;++i)memcpy(out+3*size_t(ids[i]),o,sizeof(o));return;}
 size_t a=locate(model.x,i),b=locate(model.y,i),c=locate(model.z,i);const F* mat[4]={m+12*size_t(K[0]),m+12*size_t(K[1]),m+12*size_t(K[2]),m+12*size_t(K[3])};
 while(i<e){const auto&X=model.x.blocks[a];const auto&Y=model.y.blocks[b];const auto&Z=model.z.blocks[c];size_t end=std::min({e,X.start+X.n,Y.start+Y.n,Z.start+Z.n});
 if(!X.raw&&!Y.raw&&!Z.raw&&!X.b&&!Y.b&&!Z.b){U u[3]={U(X.base),U(Y.base),U(Z.base)};F p[3],o[3];memcpy(p,u,sizeof(p));point(p,o,m,W,K);for(;i<end;++i)memcpy(out+3*size_t(ids[i]),o,sizeof(o));}
 else{for(;i+lanes<=end;i+=lanes){V A=loadvec(model.x,X,i),B=loadvec(model.y,Y,i),C=loadvec(model.z,Z,i),r[3];for(int k=0;k<4;++k){auto weight=splat(W[k]);for(int d=0;d<3;++d){auto t=mat[k]+4*d;auto v=mul(add(add(add(mul(A,splat(t[0])),mul(B,splat(t[1]))),mul(C,splat(t[2]))),splat(t[3])),weight);r[d]=k?add(r[d],v):v;}}alignas(32) F v[3][lanes];for(int d=0;d<3;++d)store(v[d],r[d]);if(ordered){auto dst=out+3*i;for(size_t h=0;h<lanes;++h){dst[3*h]=v[0][h];dst[3*h+1]=v[1][h];dst[3*h+2]=v[2][h];}}else{for(size_t h=0;h<lanes;++h){auto dst=out+3*size_t(ids[i+h]);dst[0]=v[0][h];dst[1]=v[1][h];dst[2]=v[2][h];}}}
 // Decode the tail in one bounded chunk, not one call per coordinate.
 if(i<end){U u[3][lanes];size_t count=end-i;model.x.decode(X,i,count,u[0]);model.y.decode(Y,i,count,u[1]);model.z.decode(Z,i,count,u[2]);for(size_t h=0;h<count;++h){U bits[3]={u[0][h],u[1][h],u[2][h]};F p[3];memcpy(p,bits,sizeof(p));point(p,out+3*size_t(ids[i+h]),m,W,K);}i=end;}}
 if(i==X.start+X.n)++a;if(i==Y.start+Y.n)++b;if(i==Z.start+Z.n)++c;
 }}
