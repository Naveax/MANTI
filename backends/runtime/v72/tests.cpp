#include "runtime.hpp"
#include <iostream>
using namespace manti::runtime72;
void ck(bool b){if(!b)throw std::runtime_error("runtime parity");}
int main(int argc,char**){
    bool physical=argc>1;auto caps=capabilities(physical);
    if(physical&&!caps.cuda_device){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    Builder b;auto x=b.input(),y=b.input(),zero=b.constant(0),a=b.binary(Op::add,x,zero),p=b.binary(Op::mul,a,a),d=b.binary(Op::div,p,y);
    std::size_t dag_checks=0,batch_checks=0,contact_checks=0;
    for(auto route:{DagRoute::gmp,DagRoute::algebra,DagRoute::adaptive}){
        auto e=make_dag(route,b,{p,d});ck(e->inputs()==std::vector<Id>{x,y});e->reset({2,3});ck(e->outputs()==std::vector<Q>{4,Q(4,3)});
        for(long i=-32;i<=32;++i){e->update({{x,Q(i)},{y,Q(3)}});Q q(i*i,3);q.canonicalize();ck(e->outputs()==std::vector<Q>{Q(i*i),q});dag_checks+=2;}
        auto old=e->outputs();try{e->update({{y,0}});throw std::logic_error("zero accepted");}catch(const std::domain_error&){}ck(e->outputs()==old);
    }
    BatchSession batch(b,{p,d});Rows rows;
    for(long i=-64;i<65;++i)rows.push_back({i%7==0?Q(1,3):Q(i),Q(3)});
    auto ref=batch.evaluate(rows);
    std::vector<BatchRoute> routes{BatchRoute::gmp,BatchRoute::native4,BatchRoute::native8,BatchRoute::host_model};
    if(caps.avx2)routes.push_back(BatchRoute::avx2);if(caps.avx512)routes.push_back(BatchRoute::avx512);if(physical)routes.push_back(BatchRoute::cuda);
    for(auto r:routes){BatchOptions o;o.route=r;o.allow_gpu=physical;o.max_rows=17;
        auto out=batch.evaluate(rows,o);ck(out.outputs==ref.outputs&&out.stats.actual==r&&out.stats.native_rows+out.stats.gmp_rows==rows.size());batch_checks+=2*rows.size();}
    BatchOptions denied;denied.route=BatchRoute::cuda;
    try{batch.evaluate(rows,denied);throw std::logic_error("GPU allowed");}catch(const std::invalid_argument&){}
    if(!caps.avx512){BatchOptions o;o.route=BatchRoute::avx512;
        try{batch.evaluate(rows,o);throw std::logic_error("ISA allowed");}catch(const std::runtime_error&){}
        o.allow_isa_fallback=true;auto out=batch.evaluate(rows,o);ck(out.stats.actual==BatchRoute::native8&&out.outputs==ref.outputs);}
    ContactOptions co;co.baseline={2,1,101,2};co.alternate=co.baseline;co.alternate.use_sparse_force=true;
    ck(contact_routes(co).size()==2);co.enable_gpu=physical;
    auto cr=contact_routes(co);ck(cr.size()==(physical?8:2));
    std::vector<ContactPoint> points{{0,0,0},{1,0,0},{8,0,0},{9,0,0},{-1,-1,0}};
    for(auto r:cr){auto e=make_contact(r,co);auto p=points;ck(e->reset(p,4)==manti::cuda58::cpu_reference(p,4));
        for(long k=-16;k<=16;++k){p[0]={k,0,0};ck(e->update({{0,p[0]}})==manti::cuda58::cpu_reference(p,4));contact_checks+=3*p.size();}
    }
    co.enable_gpu=false;try{make_contact(ContactRoute::gpu_device_grid,co);throw std::logic_error("GPU allowed");}catch(const std::invalid_argument&){}
    auto c=concurrent_contact(points,4,0,2);ck(c.forces==manti::cuda58::cpu_reference(points,4));
    if(physical){auto c=concurrent_contact(points,4,500,2,true,true);ck(c.forces==manti::cuda58::cpu_reference(points,4));}
    ck(geometry::orientation2({0,0},{1,0},{0,1})==1);
    ck(geometry::orientation3({0,0,0},{1,0,0},{0,1,0},{0,0,1})==1);
    std::cout<<"dag_outputs="<<dag_checks<<" batch_outputs="<<batch_checks<<" contact_components="<<contact_checks<<" batch_routes="<<routes.size()<<" contact_routes="<<cr.size()<<" physical="<<physical<<'\n';
}
