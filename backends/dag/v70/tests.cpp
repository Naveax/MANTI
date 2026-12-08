#include "batch.hpp"
#include <iostream>
#include <array>
#include <random>
using namespace manti::dag70;
void ck(bool x){if(!x)throw std::runtime_error("V70 parity");}
int main(int argc,char**){
    bool physical=argc>1;if(physical&&!gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    auto mode=physical?Mode::cuda:Mode::host_model;
    std::mt19937_64 rng(700070);std::size_t checked_ops=0,rows_count=0,checks=0,native_count=0,fallback_count=0;
    const std::array<I,10> edge{INT64_MIN,INT64_MIN+1,INT32_MIN,-1,0,1,2,INT32_MAX,INT64_MAX-1,INT64_MAX};
    auto q=[](I x){mpz_class z;auto mag=x<0?std::uint64_t(0)-static_cast<std::uint64_t>(x):static_cast<std::uint64_t>(x);mpz_import(z.get_mpz_t(),1,-1,sizeof(mag),0,0,&mag);if(x<0)z=-z;return Q(z);};
    for(unsigned i=0;i<20000;++i){auto a=edge[rng()%edge.size()],b=edge[rng()%edge.size()];
        for(auto op:{Code::add,Code::sub,Code::mul,Code::div}){I out=0;bool ok=checked(op,a,b,out);
            if(op==Code::div&&!b){ck(!ok);++checked_ops;continue;}
            auto ref=manti::dag66::apply(static_cast<Op>(op),q(a),q(b));
            bool fit=ref.get_den()==1&&ref>=q(INT64_MIN)&&ref<=q(INT64_MAX);ck(ok==fit);if(ok)ck(q(out)==ref);++checked_ops;}
    }
    Builder b;auto x=b.input(),y=b.input(),z=b.input();auto a=b.binary(Op::add,x,y),m=b.binary(Op::mul,a,y),d=b.binary(Op::div,m,z);
    b.binary(Op::div,x,b.constant(0));Batch batch(b,{a,m,d});ck(batch.program().code.size()==6);
    for(unsigned n:{0u,1u,7u,127u,128u,129u,257u,1024u}){
        Rows rows;for(unsigned i=0;i<n;++i){
            if(i%11==0)rows.push_back({q(INT64_MAX),2,3});
            else if(i%7==0)rows.push_back({Q(1,3),2,3});
            else if(i%5==0)rows.push_back({1,1,3});
            else rows.push_back({Q(static_cast<long>(i)),2,1});
        }
        auto ref=batch.evaluate(rows);
        for(std::size_t chunk:{1u,17u,128u,65536u}){
            Options o{mode,65536,chunk};auto out=batch.evaluate(rows,o);ck(out.outputs==ref.outputs);ck(out.stats.native_rows+out.stats.gmp_rows==n);ck(out.stats.peak_payload_bytes<=o.buffer_budget);
            rows_count+=n;checks+=n*3;native_count+=out.stats.native_rows;fallback_count+=out.stats.gmp_rows;
        }
    }
    Builder c;auto u=c.constant(Q(1,3));Batch constant(c,{u});ck(constant.evaluate({{},{}},{mode,1024,1}).stats.gmp_rows==2);
    Builder c2;auto v=c2.constant(5);Batch constant2(c2,{v});ck(constant2.evaluate({{},{}},{mode,1024,2}).outputs==Rows{{5},{5}});
    try{batch.evaluate({{1,2,0}},{mode,65536,2});throw std::logic_error("zero accepted");}catch(const std::domain_error&){}
    try{batch.evaluate({{1,2,1}},{mode,1,2});throw std::logic_error("budget accepted");}catch(const std::range_error&){}
    try{batch.evaluate({{1,2}},{mode,65536,2});throw std::logic_error("shape accepted");}catch(const std::invalid_argument&){}
    std::cout<<"checked_ops="<<checked_ops<<" rows="<<rows_count<<" output_checks="<<checks<<" native_rows="<<native_count<<" fallback_rows="<<fallback_count<<" physical="<<physical<<'\n';
}
