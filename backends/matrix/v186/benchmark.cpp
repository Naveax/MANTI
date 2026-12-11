#include "matrix.hpp"
#include "../v174/market.hpp"
#include "../v161/matrix.hpp"
#include "../v162/matrix.hpp"
#include "../v165/matrix.hpp"
#include "../v167/matrix.hpp"
#include "../v168/matrix.hpp"
#include "../v169/matrix.hpp"
#include "../v170/matrix.hpp"
#include "../v171/matrix.hpp"
#include "../v173/matrix.hpp"
#include <chrono>
#include <random>
#include <numeric>
#include <iostream>
using namespace manti::matrix174;
Values run(unsigned r,Shape s,const Values& a,const Values& b,manti::matrix183::Stats& st){
    using namespace manti;unsigned isa=0;
    switch(r){
    case 0:return matrix161::full({s.m,s.k,s.n},a,b);
    case 1:return matrix161::transposed({s.m,s.k,s.n},a,b);
    case 2:return matrix162::blocked({s.m,s.k,s.n},a,b);
    case 3:case 4:return matrix165::packed({s.m,s.k,s.n},a,b,r==4,isa);
    case 5:case 6:return matrix167::narrow({s.m,s.k,s.n},a,b,r==6,isa);
    case 7:case 8:return matrix166::outer({s.m,s.k,s.n},a,b,r==8,isa);
    case 9:case 10:return matrix168::unified({s.m,s.k,s.n},a,b,r==10,isa);
    case 11:case 12:return matrix169::lane_dot({s.m,s.k,s.n},a,b,r==12,isa);
    case 13:return matrix170::lane_dot({s.m,s.k,s.n},a,b,true,isa);
    case 14:return matrix170::chunk({s.m,s.k,s.n},a,b,true,isa);
    case 15:return matrix171::chunk({s.m,s.k,s.n},a,b,true,isa);
    case 16:return matrix171::columns({s.m,s.k,s.n},a,b,true,isa);
    case 17:case 18:return matrix172::paired(s,a,b,true,r==18,isa);
    case 19:return matrix173::multiply<2>(s,a,b,true,isa);
    case 20:return matrix173::multiply<4>(s,a,b,true,isa);
    case 21:return eigen_full(s,a,b);
    case 22:return flint_full(s,a,b);
    case 23:return blas_full(s,a,b);
    case 24:{Stats q;auto c=multiply(s,a,b,q,true);st.rows=q.rows;st.cols=q.cols;st.products=q.products;st.isa=q.isa;return c;}
    case 25:return matrix176::multiply(s,a,b,st,true,false);
    case 26:return matrix176::multiply(s,a,b,st,true,true);
    case 27:return matrix177::multiply(s,a,b,st,true,false);
    case 28:return matrix177::multiply(s,a,b,st,true,true);
    case 29:return matrix178::multiply(s,a,b,st,true,true);
    case 30:return matrix179::multiply(s,a,b,st,true,false);
    case 31:return matrix179::multiply(s,a,b,st,true,true);
    case 32:return matrix180::multiply(s,a,b,st,true,false);
    case 33:return matrix180::multiply(s,a,b,st,true,true);
    case 34:return matrix181::multiply(s,a,b,st,true,false);
    case 35:return matrix181::multiply(s,a,b,st,true,true);
    case 36:return matrix182::multiply(s,a,b,st,true,false);
    case 37:return matrix182::multiply(s,a,b,st,true,true);
    case 38:return matrix183::multiply(s,a,b,st,true,false);
    case 39:return matrix183::multiply(s,a,b,st,true,true);
    case 40:return matrix185::multiply(s,a,b,st,true,false);
    case 41:return matrix185::multiply(s,a,b,st,true,true);
    case 42:case 43:{matrix184::Stats q;auto out=matrix184::multiply(s,a,b,q,true,r==43);st=q;return out;}
    case 44:case 45:{matrix186::Stats q;auto out=matrix186::multiply(s,a,b,q,true,r==45);st=q;return out;}
    default:throw std::logic_error("route");
    }
}
int main(){
    Eigen::setNbThreads(1);flint_set_num_threads(1);
    std::mt19937_64 rng(1740201),order(1740202),fresh(1760201),support_rng(1770201),collision_rng(1780201),group_rng(1790201),primitive_rng(1800201),rank_rng(1810201),compact_rng(1830201);
    std::cout<<"n,profile,route,rep,ns,rows,cols,products,isa,mode,checks,probes,exhausted,active,support_mode,support_reads,refinements,full_axes,hash_reads,group_mode,sample_duplicates,groups,active_groups,group_checks,group_probes,group_hash_reads,aggregate_max,proportional_mode,screen_duplicates,primitive_groups,primitive_active,normalized,wide,primitive_checks,primitive_probes,primitive_hash_reads,primitive_max,rank_mode,rank,verified,fractional_rows,basis_products,reconstruct_products,determinant,early_reject,minor_tests,fast_rows,wide_rows,integer_rows,normalized_basis,compact_mode,compact_rows,compact_cols,compact_products,compact_checks,compact_probes,compact_exhausted,compact_refinements,compact_full,compact_hash\n";
    for(std::size_t n:{16u,64u,128u,256u})for(unsigned p=0;p<68;++p){
        Shape s{n,n,n};Values a(n*n),b(n*n);const I mag=(p<12?p>=6:p<20?p>=16:p<28?p>=24:p<36?p>=32:p<44?p>=40:p<52?p>=48:p<60?p>=56:p>=64)?I(1)<<20:63;auto& gen=p<12?rng:p<20?fresh:p<28?support_rng:p<36?collision_rng:p<44?group_rng:p<52?primitive_rng:p<60?rank_rng:compact_rng;
        for(auto& x:a)x=I(gen()%(2*mag+1))-mag;for(auto& x:b)x=I(gen()%(2*mag+1))-mag;
        if(p<12){unsigned mode=p%6;std::size_t nr=mode==1?1:mode==3?4:mode==4?n/2:mode==5?4:n;
        std::size_t nc=mode==2?1:mode==3?4:mode==4?n/2:mode==5?n/2:n;
        for(std::size_t i=nr;i<n;++i)std::copy_n(a.data()+(i%nr)*n,n,a.data()+i*n);
        for(std::size_t j=nc;j<n;++j)for(std::size_t k=0;k<n;++k)b[k*n+j]=b[k*n+j%nc];
         }else if(p<20){
            auto mode=(p-12)%4;
            if(mode==0){
                for(std::size_t i=n/4;i<n;++i)std::copy_n(a.data()+(i%(n/4))*n,n,a.data()+i*n);
                for(std::size_t j=n/4;j<n;++j)for(std::size_t k=0;k<n;++k)b[k*n+j]=b[k*n+j%(n/4)];
                std::vector<std::size_t> perm(n);std::iota(perm.begin(),perm.end(),0);std::shuffle(perm.begin(),perm.end(),fresh);
                auto copy=a;for(std::size_t i=0;i<n;++i)std::copy_n(copy.data()+perm[i]*n,n,a.data()+i*n);
                std::shuffle(perm.begin(),perm.end(),fresh);copy=b;
                for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j)b[i*n+j]=copy[i*n+perm[j]];
            }else if(mode==1){
                std::fill(a.begin(),a.end(),0);std::fill(b.begin(),b.end(),0);
                for(std::size_t i=0;i<n;++i){a[i*n+n-2]=I(i);b[(n-2)*n+i]=I(i);}
            }else if(mode==2){
                for(std::size_t i=7;i<n;i+=8)std::copy_n(a.data()+(i-1)*n,n,a.data()+i*n);
            }else{std::fill(a.begin(),a.end(),0);std::fill(b.begin(),b.end(),0);}
        }else if(p<28){
            auto mode=(p-20)%4;auto chosen=std::size_t(support_rng()%n);
            for(std::size_t k=0;k<n;++k){
                bool l=mode==0?k%2==0:mode==1?(k==chosen||k%2==0):mode==2?k%4!=0:k!=chosen;
                bool r=mode==0?k%2!=0:mode==1?(k==chosen||k%2!=0):mode==2?k%3!=0:true;
                if(!l)for(std::size_t i=0;i<n;++i)a[i*n+k]=0;
                if(!r)for(std::size_t j=0;j<n;++j)b[k*n+j]=0;
            }
        }else if(p<36){
            auto mode=(p-28)%4;I base=mag==63?1:1000000;
            auto value=[&](std::size_t i,std::size_t j){
                if(mode==0)return base+I(j==n-2?i:0);
                if(mode==1)return base+I(j==n-2?i%4:0);
                if(mode==2)return base+I(j==n-2-i%8?1:0);
                return base+I(j==n-2?i/8:j==n-3?i%8:0);
            };
            for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j){a[i*n+j]=value(i,j);b[j*n+i]=value(i,j);}
        }else if(p<44){
            const auto mode=(p-36)%4;
            const std::size_t count=mode<=1?1:mode==2?n/4:n*3/4;
            for(std::size_t i=0;i<n;++i)for(std::size_t k=count;k<n;++k)a[i*n+k]=a[i*n+k%count];
            if(mode==0)std::fill(b.begin(),b.end(),mag);
            if(mode==1){std::fill(b.begin(),b.end(),0);for(std::size_t j=0;j<n;++j){b[j]=mag;b[n+j]=-mag;}}
            if(mode>=2){
                std::vector<std::size_t> perm(n);std::iota(perm.begin(),perm.end(),0);std::shuffle(perm.begin(),perm.end(),group_rng);
                auto copy=a;for(std::size_t i=0;i<n;++i)for(std::size_t k=0;k<n;++k)a[i*n+k]=copy[i*n+perm[k]];
            }
        }else if(p<52){
            const auto mode=(p-44)%4;const auto groups=mode<=1?std::size_t(1):n/4;
            for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j){
                I primitive=i==0?1:I((i+j%groups)%3)-1;
                I scale=mode==0?(j%2?-1:1):mode==1?mag:I(1+j%7);
                if(mode>=2&&j%2)scale=-scale;
                if(mode==3&&j%5==0)scale=0;
                a[i*n+j]=primitive*scale;
            }
            if(mode==1)std::fill(b.begin(),b.end(),mag);
            if(mode==2){std::fill(b.begin(),b.end(),0);for(std::size_t j=0;j<n;++j){b[j]=2;b[n+j]=1;}}
        }else if(p<60){
            const auto mode=(p-52)%4;Values u(n),v(n);
            for(auto& x:u)x=I(rank_rng()%(2*(mag/8)+1))-mag/8;
            for(auto& x:v)x=I(rank_rng()%(2*(mag/8)+1))-mag/8;
            u[0]=1;u[1]=0;v[0]=0;v[1]=1;
            for(std::size_t i=0;i<n;++i)for(std::size_t k=0;k<n;++k){
                if(mode==0)a[i*n+k]=(i==0?2:I(i%5)-2)*u[k];
                else if(mode==3)a[i*n+k]=0;
                else a[i*n+k]=i==0?2*u[k]:i==1?3*v[k]:(I(i%5)-2)*u[k]+(I(i%7)-3)*v[k];
            }
            if(mode==2)++a.back();
        }else{
            auto mode=(p-60)%4;auto active=n/2;
            for(std::size_t q=0;q<n;++q){
                if(q<active){
                    if(mode!=3)for(std::size_t i=0;i<n;++i)a[i*n+q]=I(1+i%(mode==0?1:4));
                    if(mode==1||mode==2)for(std::size_t j=0;j<n;++j)b[q*n+j]=I(1+j%(mode==1?1:4));
                    a[q]=1;b[q*n]=1;
                }else if(q%2){for(std::size_t i=0;i<n;++i)a[i*n+q]=0;}
                else{for(std::size_t j=0;j<n;++j)b[q*n+j]=0;}
            }
        }
        auto expected=manti::matrix172::full(s,a,b);
        for(unsigned rep=0;rep<10;++rep){
            std::array<unsigned,46> routes{};std::iota(routes.begin(),routes.end(),0);std::shuffle(routes.begin(),routes.end(),order);
            for(auto r:routes){manti::matrix183::Stats st;auto start=std::chrono::steady_clock::now();auto out=run(r,s,a,b,st);
                auto ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count();
                if(out!=expected)throw std::runtime_error("parity route "+std::to_string(r));
                if(rep)std::cout<<n<<','<<p<<','<<r<<','<<rep-1<<','<<ns<<','<<st.rows<<','<<st.cols<<','<<st.products<<','<<st.isa<<','<<st.mode<<','<<st.checks<<','<<st.probes<<','<<st.exhausted<<','<<st.active<<','<<st.support_mode<<','<<st.support_reads<<','<<st.refinements<<','<<st.full_axes<<','<<st.hash_reads<<','<<st.group_mode<<','<<st.sample_duplicates<<','<<st.groups<<','<<st.active_groups<<','<<st.group_checks<<','<<st.group_probes<<','<<st.group_hash_reads<<','<<st.aggregate_max<<','<<st.proportional_mode<<','<<st.screen_duplicates<<','<<st.primitive_groups<<','<<st.primitive_active<<','<<st.normalized<<','<<st.wide<<','<<st.primitive_checks<<','<<st.primitive_probes<<','<<st.primitive_hash_reads<<','<<st.primitive_max<<','<<st.rank_mode<<','<<st.rank<<','<<st.verified<<','<<st.fractional_rows<<','<<st.basis_products<<','<<st.reconstruct_products<<','<<st.determinant<<','<<st.early_reject<<','<<st.minor_tests<<','<<st.fast_rows<<','<<st.wide_rows<<','<<st.integer_rows<<','<<st.normalized_basis<<','<<st.compact_mode<<','<<st.compact_rows<<','<<st.compact_cols<<','<<st.compact_products<<','<<st.compact_checks<<','<<st.compact_probes<<','<<st.compact_exhausted<<','<<st.compact_refinements<<','<<st.compact_full<<','<<st.compact_hash<<'\n';
            }
        }
    }
    std::cout<<"ALL_PARITY_PASS\n";
}
