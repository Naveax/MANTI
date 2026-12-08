#include "fused.cpp"
#include <cmath>
#include <memory>
#include <numeric>
template<class F> inline void point(const F* p,F* out,const F* m,const F* w,const uint32_t* j){
 for(int k=0;k<4;++k){const F* a=m+12*size_t(j[k]);for(int d=0;d<3;++d){const F* b=a+4*d;F t=(((p[0]*b[0]+p[1]*b[1])+p[2]*b[2])+b[3])*w[k];if(k==0)out[d]=t;else out[d]=out[d]+t;}}
}
struct IncBase{virtual ~IncBase()=default;virtual void update(const void*,void*,double,size_t,unsigned,size_t*,size_t*)=0;virtual size_t bytes()const=0;virtual bool valid(const void*)const=0;};
template<class F,class U> struct Inc:IncBase{
 Model model; size_t N,G,J;std::vector<F>w,old;std::vector<uint32_t>j,ids,rev,dirty;std::vector<size_t>off,ro;std::vector<uint8_t>mark,constant;std::vector<F> values;bool ready=false;bool ordered=true;
 Inc(const uint8_t*a,size_t al,const uint8_t*b,size_t bl,const uint8_t*c,size_t cl,size_t n,size_t g,size_t nj,const F*W,const uint32_t*K,const uint32_t*I,const size_t*O):model(a,al,b,bl,c,cl,n),N(n),G(g),J(nj),w(W,W+4*g),old(12*nj),j(K,K+4*g),ids(I,I+n),off(O,O+g+1),ro(nj+1),mark(g),constant(g),values(3*g){
 if(model.x.n!=N||model.x.d!=sizeof(F)||off[0]!=0||off.back()!=N)throw std::runtime_error("shape");
 std::vector<uint8_t>seen(N);for(size_t idx=0;idx<N;++idx){auto i=ids[idx];ordered&=(i==idx);if(i>=N||seen[i]++)throw std::runtime_error("permutation");}for(size_t q=0;q<G;++q){if(off[q]>off[q+1])throw std::runtime_error("offset");for(int k=0;k<4;++k){auto v=j[4*q+k];if(v>=J)throw std::runtime_error("joint");if(off[q]!=off[q+1])++ro[v+1];}}
 for(size_t t=1;t<=J;++t)ro[t]+=ro[t-1];rev.resize(ro.back());auto p=ro;for(size_t q=0;q<G;++q)if(off[q]!=off[q+1])for(int k=0;k<4;++k)rev[p[j[4*q+k]]++]=q;dirty.reserve(G);
 // Detect constant groups once in original IEEE bit representation.
 for(size_t q=0;q<G;++q){if(off[q]==off[q+1])continue;bool same=true;int d=0;for(auto stream:{&model.x,&model.y,&model.z}){U first=0,buf[256];size_t i=off[q],bi=locate(*stream,i);stream->decode(stream->blocks[bi],i,1,&first);memcpy(values.data()+3*q+d,&first,sizeof(F));++d;while(i<off[q+1]&&same){auto&bl=stream->blocks[bi];size_t k=std::min({size_t(256),off[q+1]-i,bl.start+bl.n-i});stream->decode(bl,i,k,buf);for(size_t h=0;h<k;++h)if(buf[h]!=first){same=false;break;}i+=k;if(i==bl.start+bl.n)++bi;}}constant[q]=same;}

 }
 #include "kernel.inc"
 static size_t locate(const Stream&s,size_t i){auto it=std::upper_bound(s.blocks.begin(),s.blocks.end(),i,[](size_t v,const Block&b){return v<b.start;});return size_t(it-s.blocks.begin()-1);}
 void group_tile(size_t q,const F*m,F*out,size_t tile){size_t i=off[q],e=off[q+1];if(i==e)return;if(constant[q]){F o[3];point(values.data()+3*q,o,m,w.data()+4*q,j.data()+4*q);for(;i<e;++i)memcpy(out+3*size_t(ids[i]),o,sizeof(o));return;}size_t a=locate(model.x,i),b=locate(model.y,i),c=locate(model.z,i);constexpr size_t T=2048;alignas(32) U ux[T],uy[T],uz[T];alignas(32) F x[T],y[T],z[T],r[T],s[T],t[T];const F* W=w.data()+4*q;const uint32_t*K=j.data()+4*q;
 while(i<e){auto&X=model.x.blocks[a];auto&Y=model.y.blocks[b];auto&Z=model.z.blocks[c];size_t k=std::min({tile,e-i,X.start+X.n-i,Y.start+Y.n-i,Z.start+Z.n-i});
 if(!X.raw&&!Y.raw&&!Z.raw&&!X.b&&!Y.b&&!Z.b){U v[3]={U(X.base),U(Y.base),U(Z.base)};F p[3],o[3];memcpy(p,v,sizeof(p));point(p,o,m,W,K);for(size_t h=0;h<k;++h)memcpy(out+3*size_t(ids[i+h]),o,sizeof(o));}
 else{model.x.decode(X,i,k,ux);model.y.decode(Y,i,k,uy);model.z.decode(Z,i,k,uz);memcpy(x,ux,k*sizeof(F));memcpy(y,uy,k*sizeof(F));memcpy(z,uz,k*sizeof(F));kernel(k,m,W,K,x,y,z,r,s,t);for(size_t h=0;h<k;++h){auto dst=out+3*size_t(ids[i+h]);dst[0]=r[h];dst[1]=s[h];dst[2]=t[h];}}
 i+=k;if(i==X.start+X.n)++a;if(i==Y.start+Y.n)++b;if(i==Z.start+Z.n)++c;
 }}
 #include "direct.inc"
 void update(const void*M,void*Y,double threshold,size_t tile,unsigned mask,size_t* affected,size_t*computed)override{const F*m=(const F*)M;F*out=(F*)Y;*affected=*computed=0;if(ready&&!memcmp(old.data(),m,old.size()*sizeof(F)))return;bool full=!ready;dirty.clear();size_t count=0;if(!full){std::fill(mark.begin(),mark.end(),0);for(size_t k=0;k<J;++k)if(memcmp(m+12*k,old.data()+12*k,12*sizeof(F)))for(size_t h=ro[k];h<ro[k+1];++h){auto q=rev[h];if(!mark[q]){mark[q]=1;dirty.push_back(q);count+=off[q+1]-off[q];}}full=count&&double(count)>=threshold*double(N);}*affected=ready?count:N;double frac=double(*affected)/double(N);unsigned bucket=frac<=.05?0:frac<=.25?1:frac<=.75?2:3;bool direct=(mask>>bucket)&1;auto run=[&](size_t q){if(direct)group_direct(q,m,out);else group_tile(q,m,out,tile);};if(full){for(size_t q=0;q<G;++q)run(q);*computed=N;}else{std::sort(dirty.begin(),dirty.end());for(auto q:dirty)run(q);*computed=count;}memcpy(old.data(),m,old.size()*sizeof(F));ready=true;}
 bool valid(const void*M)const override{const F*m=(const F*)M;if(ready&&!memcmp(old.data(),m,old.size()*sizeof(F)))return true;for(size_t i=0;i<old.size();++i)if(!std::isfinite(m[i])||std::abs(m[i])>F(1e10))return false;return true;}
 size_t bytes()const override{size_t n=sizeof(*this);for(auto s:{&model.x,&model.y,&model.z})n+=s->buf.capacity()+s->blocks.capacity()*sizeof(Block);return n+(w.capacity()+old.capacity()+values.capacity())*sizeof(F)+(j.capacity()+ids.capacity()+rev.capacity()+dirty.capacity())*4+(off.capacity()+ro.capacity())*sizeof(size_t)+mark.capacity()+constant.capacity();}
};
extern "C" {
void* inc_create(const uint8_t*a,size_t al,const uint8_t*b,size_t bl,const uint8_t*c,size_t cl,int d,size_t n,size_t g,size_t nj,const void*w,const uint32_t*j,const uint32_t*ids,const size_t*off){try{if(d==4)return new Inc<float,uint32_t>(a,al,b,bl,c,cl,n,g,nj,(const float*)w,j,ids,off);if(d==8)return new Inc<double,uint64_t>(a,al,b,bl,c,cl,n,g,nj,(const double*)w,j,ids,off);return nullptr;}catch(...){return nullptr;}}
void inc_close(void*p){delete (IncBase*)p;}
int inc_update(void*p,const void*m,void*y,double threshold,size_t tile,unsigned mask,size_t*a,size_t*c){auto q=(IncBase*)p;if(mask>15||tile<1||tile>2048||!std::isfinite(threshold)||threshold<0||threshold>1.01||!q->valid(m))return 0;q->update(m,y,threshold,tile,mask,a,c);return 1;}
size_t inc_bytes(void*p){return ((IncBase*)p)->bytes();}
}
extern "C" void reorder_xyz(int d,size_t n,const uint32_t* index,const void* input,void* output){
 const auto* a=(const uint8_t*)input;auto* b=(uint8_t*)output;
 if(d==4){for(size_t i=0;i<n;++i)memcpy(b+12*i,a+12*size_t(index[i]),12);}
 else if(d==8){for(size_t i=0;i<n;++i)memcpy(b+24*i,a+24*size_t(index[i]),24);}
}
