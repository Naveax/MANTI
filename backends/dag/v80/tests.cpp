#include "candidate.hpp"
#include "../v73/persistent.hpp"
#include <iostream>
#include <random>
using namespace manti::dag80;
void ck(bool b){if(!b)throw std::runtime_error("V80 parity");}
int main(int argc,char**){
    bool gpu=argc>1;if(gpu&&!gpu_available()){std::cout<<"SKIP: CUDA device unavailable\n";return 77;}
    auto mode=gpu?Mode::cuda:Mode::host_model;
    Builder b;auto x=b.input(),one=b.constant(1),v=x;for(unsigned i=0;i<1024;++i)v=b.binary(manti::dag66::Op::add,v,one);
    PersistentBatch compact(b,{v},{mode,1u<<20,4096});
    manti::dag73::PersistentBatch full(b,{v},{gpu?manti::dag73::Mode::cuda:manti::dag73::Mode::host_model,1u<<20,4096});
    ck(compact.scratch_slots()==2&&compact.instruction_count()==1026&&compact.capacity_rows()>full.capacity_rows());
    Rows chain;for(long i=0;i<129;++i)chain.push_back({Q(i)});auto cr=compact.evaluate(chain);ck(cr.outputs==full.evaluate(chain).outputs);
    std::cout<<"chain_nodes="<<compact.instruction_count()<<" slots="<<compact.scratch_slots()<<" compact_capacity="<<compact.capacity_rows()<<" full_capacity="<<full.capacity_rows()<<" compact_payload="<<compact.planned_payload_bytes()<<'\n';
    std::mt19937 rng(800080);std::size_t checks=0,frames=0,rejects=0,creations=0;
    for(unsigned k=0;k<16;++k){
        Builder g;auto a=g.input(),b=g.input(),c=g.input();std::vector<Id> ids{a,b,c};
        for(unsigned j=0;j<24;++j){auto i=ids[rng()%ids.size()],h=ids[rng()%ids.size()];ids.push_back(g.binary(static_cast<manti::dag66::Op>(2+rng()%3),i,h));}
        std::vector<Id> out{a,b,c,ids.back(),ids.back(),ids[ids.size()-2]};
        manti::dag70::Batch ref(g,out);
        PersistentBatch e(g,out,{mode,65536,17});ck(e.scratch_slots()<=e.instruction_count());
        for(unsigned f=0;f<12;++f){Rows rows;for(unsigned i=0;i<(f*13)%57;++i)rows.push_back({i%7==0?Q(1,3):Q(i),Q(static_cast<long>(rng()%11)-5),Q(2)});
            auto r=e.evaluate(rows);ck(r.outputs==ref.evaluate(rows).outputs&&r.stats.native_rows+r.stats.gmp_rows==rows.size());
            ck(r.stats.payload_bytes<=65536);creations+=r.stats.workspace_creations;checks+=rows.size()*out.size();++frames;}
    }
    Builder q;auto a=q.input(),d=q.input(),m=q.binary(manti::dag66::Op::mul,a,a),o=q.binary(manti::dag66::Op::div,m,d);
    PersistentBatch e(q,{o,m,o},{mode,4096,8});
    try{e.evaluate({{1,0}});throw std::logic_error("zero accepted");}catch(const std::domain_error&){++rejects;}
    ck(e.evaluate({{3,2}}).outputs==Rows{{Q(9,2),9,Q(9,2)}});
    try{PersistentBatch bad(q,{o},{mode,1,1});throw std::logic_error("budget accepted");}catch(const std::range_error&){++rejects;}
    auto r=e.evaluate({{Q(1,3),2}});ck(r.stats.gmp_rows==1&&r.outputs==Rows{{Q(1,18),Q(1,9),Q(1,18)}});
    std::vector<Candidate> routes{{"gmp",[q,o](){auto ref=std::make_shared<manti::dag70::Batch>(q,std::vector<Id>{o});return [ref](const Rows& rows){return ref->evaluate(rows).outputs;};}},candidate(q,{o},{mode,65536,32})};
    std::vector<Rows> train{{{1,2},{3,1}},{{4,2},{5,3}}},holdout{{{6,1},{7,2}},{{8,3},{9,1}}};
    auto dec=manti::runtime75::calibrate(routes,routes[0].factory,train,holdout,{100000,3,.05,.1});ck(dec.training.size()==2);
    std::cout<<"frames="<<frames<<" output_checks="<<checks<<" workspace_creations="<<creations<<" rejects="<<rejects<<" selected="<<dec.selected<<" physical="<<gpu<<'\n';
}
