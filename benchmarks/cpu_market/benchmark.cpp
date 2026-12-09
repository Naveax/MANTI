#include "../../backends/dag/v84/catalog.hpp"
#include "../../backends/geometry/v71/geometry.hpp"
#include "../../backends/geometry/v89/geometry.hpp"
#include "../../backends/cuda/v60/spatial_grid.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <chrono>
#include <iostream>
#include <random>
#include <functional>
#include <iomanip>
using namespace manti;
using Q=dag66::Q;using Rows=dag69::Rows;using Clock=std::chrono::steady_clock;
template<class Out> using Route=std::pair<std::string,std::function<Out()>>;
std::mt19937 rng(870090);
template<class Out> void measure(const std::string& profile,std::size_t n,const Out& expected,std::vector<Route<Out>> routes){
    std::vector<std::size_t> order(routes.size());std::iota(order.begin(),order.end(),0);
    for(unsigned rep=0;rep<10;++rep){
        std::shuffle(order.begin(),order.end(),rng);
        for(auto i:order){auto start=Clock::now();auto v=routes[i].second();auto elapsed=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
            if(v!=expected)throw std::runtime_error("mismatch "+profile+" "+routes[i].first);
            if(rep)std::cout<<"RAW,"<<profile<<','<<n<<','<<routes[i].first<<','<<rep<<','<<elapsed<<'\n';
        }
    }
}
Q canon(const Q& x){Q q=x;if(mpz_sgn(mpq_denref(q.get_mpq_t()))==0)throw std::domain_error("denominator");q.canonicalize();return q;}
Rows classical(const Rows& rows,unsigned kind){
    using boost::multiprecision::cpp_rational;Rows out;out.reserve(rows.size());
    for(auto& row:rows){
        auto x=canon(row.at(0));Q y;
        if(kind==0){y=x;for(unsigned k=0;k<16;++k){y+=3;y*=2;y-=3;}}
        else if(kind==1){y=x*65536+196605;}
        else if(kind==2){
            long a=0,z=0;
            if(mpz_cmp_ui(mpq_denref(x.get_mpq_t()),1)==0&&mpz_fits_slong_p(mpq_numref(x.get_mpq_t()))&&
               !__builtin_mul_overflow((a=mpz_get_si(mpq_numref(x.get_mpq_t()))),65536L,&z)&&!__builtin_add_overflow(z,196605L,&z))y=Q(z);
            else y=x*65536+196605;
        }else{
            cpp_rational b(boost::multiprecision::cpp_int(x.get_num().get_str()));
            b/=boost::multiprecision::cpp_int(x.get_den().get_str());b=b*65536+196605;
            y=Q(mpz_class(numerator(b).str()),mpz_class(denominator(b).str()));
        }out.push_back({std::move(y)});
    }return out;
}
void maths(){
    auto f=dag82::fixture(1);dag70::Batch oracle(f.graph,f.outputs);
    auto catalog=dag84::catalog(f.graph,f.outputs,{false,64u<<20,4096});
    std::vector<std::pair<std::string, std::function<Rows(const Rows&)>>> engines;
    for(auto& c:catalog.routes)engines.push_back({c.id,c.factory()});
    std::cout<<"CATALOG,"<<engines.size()<<'\n';
    for(unsigned n:{128u,4096u})for(unsigned mix:{0u,1u,2u}){
        Rows rows;mpz_class huge=1;huge<<=160;
        for(unsigned i=0;i<n;++i){Q v(static_cast<long>(rng()%4096)-2048);if(mix==1&&i%8==0)v/=7;if(mix==2&&i%8==0)v+=Q(huge);rows.push_back({v});}
        auto expected=oracle.evaluate(rows).outputs;std::vector<Route<Rows>> routes;
        for(unsigned k=0;k<4;++k)routes.push_back({std::vector<std::string>{"classic_gmp_loop","classic_gmp_formula","classic_checked_cpp","classic_boost_rational"}[k],[&,k]{return classical(rows,k);}});
        for(auto& e:engines)routes.push_back({e.first,[&,call=e.second]{return call(rows);}});
        measure("dag_"+std::to_string(mix),n,expected,std::move(routes));
    }
}
using P=geometry71::P3<std::int64_t>;using Geo=std::array<P,4>;
template<class T> int det(const Geo& a){
    T x=T(a[1][0])-a[0][0],y=T(a[1][1])-a[0][1],z=T(a[1][2])-a[0][2];
    T u=T(a[2][0])-a[0][0],v=T(a[2][1])-a[0][1],w=T(a[2][2])-a[0][2];
    T p=T(a[3][0])-a[0][0],q=T(a[3][1])-a[0][1],r=T(a[3][2])-a[0][2];
    T d=x*(v*r-w*q)-y*(u*r-w*p)+z*(u*q-v*p);return (d>0)-(d<0);
}
void geometry(){
    for(bool mixed:{false,true}){
        std::vector<Geo> rows(16384);
        for(std::size_t i=0;i<rows.size();++i)for(auto& p:rows[i])for(auto& v:p)v=mixed&&i%8==0?static_cast<std::int64_t>((std::uint64_t(rng())<<32)|rng()):static_cast<long>(rng()%2001)-1000;
        auto run=[&](unsigned kind){std::vector<int> out;out.reserve(rows.size());for(auto& a:rows){
            if(kind==0)out.push_back(det<boost::multiprecision::int256_t>(a));
            else if(kind==1)out.push_back(det<std::int64_t>(a));
            else out.push_back(geometry71::orientation3(a[0],a[1],a[2],a[3],kind==2?geometry71::Mode::gmp:geometry71::Mode::adaptive));
        }return out;};
        auto expected=run(2);
        std::vector<Route<std::vector<int>>> routes{{"classic_boost_int256",[&]{return run(0);}},{"manti_gmp",[&]{return run(2);}},{"manti_adaptive",[&]{return run(3);}}};
        if(!mixed)routes.push_back({"classic_cpp_int64_bounded",[&]{return run(1);}});
        routes.push_back({"manti_v89_per_case",[&]{return geometry89::batch3(rows,geometry89::Mode::per_case);}});
        routes.push_back({"manti_v89_batch_probe",[&]{return geometry89::batch3(rows,geometry89::Mode::batch_probe);}});
        measure(mixed?"geometry_full":"geometry_small",rows.size(),expected,routes);
    }
}
using Point=cuda58::Point;using Points=std::vector<Point>;
Points sweep(const Points& p,std::int64_t r){
    cuda58::validate(p,r);std::vector<std::size_t> ids(p.size());std::iota(ids.begin(),ids.end(),0);
    std::sort(ids.begin(),ids.end(),[&](auto a,auto b){return p[a].x<p[b].x;});
    Points result(p.size());
    for(std::size_t a=0;a<ids.size();++a)for(std::size_t b=a+1;b<ids.size();++b){
        auto i=ids[a],j=ids[b];auto dx=p[i].x-p[j].x;if(dx<=-r)break;
        auto dy=p[i].y-p[j].y,dz=p[i].z-p[j].z;if(dy<=-r||dy>=r||dz<=-r||dz>=r)continue;
        auto d=dx*dx+dy*dy+dz*dz;if(d>=r*r)continue;auto m=r*r-d;
        result[i].x+=m*dx;result[i].y+=m*dy;result[i].z+=m*dz;
        result[j].x-=m*dx;result[j].y-=m*dy;result[j].z-=m*dz;
    }return result;
}
void physics(){
    for(unsigned spacing:{4u,32u,128u}){
        Points p;for(unsigned i=0;i<4096;++i)p.push_back({static_cast<long>((i%16)*spacing)+long(rng()%3),static_cast<long>(((i/16)%16)*spacing)+long(rng()%3),static_cast<long>((i/256)*spacing)+long(rng()%3)});
        auto expected=cuda58::cpu_reference(p,64);
        measure("physics_"+std::to_string(spacing),p.size(),expected,std::vector<Route<Points>>{
            {"classic_all_pairs",[&]{return cuda58::cpu_reference(p,64);}},
            {"classic_sweep",[&]{return sweep(p,64);}},
            {"manti_grid",[&]{return cuda60::host_grid_force(p,64).force;}}});
    }
}
int main(){std::cout<<std::setprecision(12);maths();geometry();physics();std::cout<<"ALL_PARITY_PASS\n";}
