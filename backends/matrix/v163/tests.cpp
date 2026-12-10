#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
#include <string>
using namespace manti::matrix163;
void check(bool b,int line){if(!b)throw std::runtime_error("V163 parity line "+std::to_string(line));}
#define ck(expr) check((expr),__LINE__)
Values oracle(Shape s,const Values& a,const Values& b){
    Values c;
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class sum=0;
        for(std::size_t k=0;k<s.k;++k)sum+=mpz_class(std::to_string(a[i*s.k+k]))*mpz_class(std::to_string(b[k*s.n+j]));
        c.push_back(std::stoll(sum.get_str()));
    }
    return c;
}
int main(){
    std::mt19937_64 rng(1610101);std::uint64_t checks=0,rejects=0,delta_cases=0,zero_cases=0;
    for(auto s:{Shape{1,1,1},Shape{3,7,5},Shape{17,9,13},Shape{32,31,16},Shape{1,512,2},Shape{2,512,1}}){
        Values a(s.m*s.k),b(s.k*s.n);
        Session rebuild,affected,delta,adaptive,structured,hybrid;
        for(unsigned f=0;f<48;++f){
            if(!f||f%8==7){
                for(auto& x:a)x=(rng()&1)?limit:-limit;
                for(auto& x:b)x=(rng()&1)?limit:-limit;
            }else if(f%8==1)a[rng()%a.size()]=I(rng()%41)-20;
            else if(f%8==2)b[rng()%b.size()]=I(rng()%41)-20;
            else if(f%8==3){auto k=rng()%s.k;a[k]=-a[k];b[k*s.n]=-b[k*s.n];}
            else if(f%8==4){auto k=rng()%s.k;for(std::size_t i=0;i<s.m;++i)a[i*s.k+k]=0;}
            else if(f%8==5){auto j=rng()%s.n;for(std::size_t k=0;k<s.k;++k)b[k*s.n+j]=0;}
            const auto expected=oracle(s,a,b);
            ck(full(s,a,b)==expected&&transposed(s,a,b)==expected);
            ck(rebuild.update(s,a,b,Mode::rebuild).values==expected);
            auto af=affected.update(s,a,b,Mode::affected),de=delta.update(s,a,b,Mode::delta),ad=adaptive.update(s,a,b);
            ck(af.values==expected&&de.values==expected&&ad.values==expected);
            ck(structured.update(s,a,b,Mode::structured).values==expected&&blocked(s,a,b)==expected);
            ck(hybrid.update(s,a,b,Mode::hybrid).values==expected);
            if(f){ck(de.stats.products==de.stats.changes_a*s.n+de.stats.changes_b*s.m);++delta_cases;}
            if(f%8==6){ck(de.stats.products==0&&af.stats.products==0);++zero_cases;}
            checks+=9*expected.size();
            de.values[0]=123;
            ck(delta.update(s,a,b,Mode::delta).values==expected);
            if(f%8==3){
                auto bad=a;bad[0]=limit+1;
                try{delta.update(s,bad,b);throw std::logic_error("bad value");}catch(const std::range_error&){++rejects;}
                ck(delta.update(s,a,b,Mode::delta).values==expected);
                try{delta.update(s,{},b);throw std::logic_error("bad size");}catch(const std::invalid_argument&){++rejects;}
            }
        }
        auto other=Shape{2,3,4};Values x(6,limit),y(12,-limit);
        ck(delta.update(other,x,y).values==oracle(other,x,y));
    }
    // Exact rectangular shifts, simultaneous extreme changes, nonuniform
    // fallback and unchanged snapshots. Independent GMP reference each step.
    std::uint64_t structured_cases=0,fallback_cases=0;
    for(auto sh:{Shape{2,7,3},Shape{19,17,23},Shape{3,512,4},Shape{1,1,1}}){
        Session shift;Values a(sh.m*sh.k),b(sh.k*sh.n);
        for(std::size_t i=0;i<sh.m;++i)for(std::size_t k=0;k<sh.k;++k)a[i*sh.k+k]=i%2?limit:-limit;
        for(std::size_t k=0;k<sh.k;++k)for(std::size_t j=0;j<sh.n;++j)b[k*sh.n+j]=j%2?limit:-limit;
        ck(shift.update(sh,a,b,Mode::structured).values==oracle(sh,a,b));
        for(unsigned f=0;f<24;++f){
            if(f%4==0||f%4==2)for(auto& x:a)x=-x;
            if(f%4==1||f%4==2)for(auto& x:b)x=-x;
            if(f%4==3&&sh.k>1){a[0]=a[0]==0?1:0;}
            auto out=shift.update(sh,a,b,Mode::structured);
            ck(out.values==oracle(sh,a,b));checks+=out.values.size();
            if(f%4==3&&sh.k>1){ck(!out.stats.structured);++fallback_cases; a[0]=a[1];ck(shift.update(sh,a,b,Mode::structured).values==oracle(sh,a,b));}
            else{ck(out.stats.structured&&out.stats.products<=2*sh.m*sh.n);++structured_cases;}
            auto same=shift.update(sh,a,b,Mode::structured);ck(same.stats.structured&&same.stats.products==0&&same.stats.sum_terms==0&&same.values==oracle(sh,a,b));
            out.values[0]=99;ck(shift.update(sh,a,b,Mode::structured).values==same.values);
            auto bad=a;bad[0]=limit+1;
            try{shift.update(sh,bad,b,Mode::structured);throw std::logic_error("bad shift");}catch(const std::range_error&){++rejects;}
            ck(shift.update(sh,a,b,Mode::structured).values==same.values);
        }
    }
    ck(structured_cases>0&&fallback_cases>0);
    std::cout<<"structured_cases="<<structured_cases<<" fallback_cases="<<fallback_cases<<"\n";
    std::uint64_t hybrid_cases=0,hybrid_fallback=0;
    for(auto sh:{Shape{3,32,5},Shape{19,33,23},Shape{2,512,3}}){
        Values a(sh.m*sh.k),b(sh.k*sh.n);Session mix;
        for(std::size_t i=0;i<a.size();++i)a[i]=I(i%19)-9;
        for(std::size_t i=0;i<b.size();++i)b[i]=I(i%23)-11;
        ck(mix.update(sh,a,b,Mode::hybrid).values==oracle(sh,a,b));
        for(unsigned f=0;f<24;++f){
            for(std::size_t i=0;i<sh.m;++i)for(std::size_t k=0;k<sh.k;++k)a[i*sh.k+k]+=I(i%3)-1;
            for(std::size_t k=0;k<sh.k;++k)for(std::size_t j=0;j<sh.n;++j)b[k*sh.n+j]+=I(j%3)-1;
            // Hit each of the three candidate positions in turn; one
            // sample outlier cannot alter the correct majority baseline.
            std::size_t k=f%3==0?0:f%3==1?sh.k/2:sh.k-1;
            a[k]+=5;b[k*sh.n]+=7;
            auto q=mix.update(sh,a,b,Mode::hybrid);
            ck(q.values==oracle(sh,a,b)&&q.stats.hybrid&&q.stats.residual_a==1&&q.stats.residual_b==1);
            ck(q.stats.products<=2*sh.m*sh.n+sh.m+sh.n);
            ++hybrid_cases;checks+=q.values.size();
            q.values[0]=123;auto same=mix.update(sh,a,b,Mode::hybrid);
            ck(same.stats.hybrid&&same.stats.products==0&&same.values==oracle(sh,a,b));
            auto bad=b;bad[0]=limit+1;
            try{mix.update(sh,a,bad,Mode::hybrid);throw std::logic_error("bad hybrid");}catch(const std::range_error&){++rejects;}
            ck(mix.update(sh,a,b,Mode::hybrid).values==same.values);
        }
        // Arbitrary dense residuals force bounded fallback.
        for(std::size_t i=0;i<a.size();++i)a[i]=I(i%sh.k)*1000;
        for(std::size_t i=0;i<b.size();++i)b[i]=I(i/sh.n)*(-1000);
        auto dense=mix.update(sh,a,b,Mode::hybrid);
        ck(!dense.stats.hybrid&&dense.values==oracle(sh,a,b));++hybrid_fallback;
        // Extreme input magnitudes exercise the 4*limit residual bound.
        for(auto& x:a)x=-limit;for(auto& x:b)x=limit;
        ck(mix.update(sh,a,b,Mode::hybrid).values==oracle(sh,a,b));
        for(auto& x:a)x=limit;for(auto& x:b)x=-limit;
        a[0]=-limit;b[0]=limit;
        auto extreme=mix.update(sh,a,b,Mode::hybrid);
        ck(extreme.stats.hybrid&&extreme.stats.residual_a==1&&extreme.stats.residual_b==1&&extreme.values==oracle(sh,a,b));
        ck(mix.update(sh,a,b,Mode::structured).values==extreme.values);
    }
    std::cout<<"hybrid_cases="<<hybrid_cases<<" hybrid_fallback="<<hybrid_fallback<<"\n";
    Session s;
    try{s.update({0,1,1},{},{1});throw std::logic_error("zero dimension");}catch(const std::invalid_argument&){++rejects;}
    try{s.update({513,1,1},{},{1});throw std::logic_error("dimension");}catch(const std::invalid_argument&){++rejects;}
    try{s.update({1,1,1},{1},{1},static_cast<Mode>(99));throw std::logic_error("mode");}catch(const std::invalid_argument&){++rejects;}
    ck(s.update({1,1,1},{2},{3}).values==Values{6});
    std::cout<<"checks="<<checks<<" delta_cases="<<delta_cases<<" unchanged_cases="<<zero_cases<<" rejects="<<rejects<<"\n";
}
