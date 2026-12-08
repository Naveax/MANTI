#include "candidate.hpp"
#include <iostream>
#include <random>
using namespace manti::dag81;
void ck(bool b){if(!b)throw std::runtime_error("V81 parity");}
Q power(unsigned k){mpz_class z=1;z<<=k;return Q(z);}
int main(){
    Builder b;auto x=b.input(),y=b.input(),three=b.constant(3),one=b.constant(1);
    auto a=b.binary(Op::add,x,one),fraction=b.binary(Op::div,a,three),back=b.binary(Op::mul,fraction,three),big=b.binary(Op::mul,y,y),huge=b.binary(Op::mul,big,big),small=b.binary(Op::div,huge,big),final=b.binary(Op::sub,back,a);
    std::vector<Id> outputs{fraction,back,big,huge,small,final,back};
    Batch e(b,outputs);manti::dag69::Batch ref(b,outputs);
    Rows rows{{1,power(40)},{2,power(70)},{3,2},{4,-2},{5,3},{6,4},{7,5},{8,6},{9,7}};
    std::size_t checks=0,frames=0,extended=0,renarrowed=0,wide=0,gmp=0,vector_blocks=0;
    std::vector<Mode> modes{Mode::native4,Mode::native8,Mode::avx2,Mode::avx512};
    for(auto mode:modes){
        auto r=e.evaluate(rows,mode,true);ck(r.outputs==ref.evaluate(rows).outputs);
        ck(r.stats.native_ops+r.stats.extended_ops==rows.size()*e.plan_stats().arithmetic_ops);
        ck(r.stats.renarrowed>0&&r.stats.wide_results>0&&r.stats.gmp_results>0);
        checks+=rows.size()*outputs.size();extended+=r.stats.extended_ops;renarrowed+=r.stats.renarrowed;wide+=r.stats.wide_results;gmp+=r.stats.gmp_results;vector_blocks+=r.stats.vector_blocks;
    }
    std::mt19937_64 rng(810081);
    for(unsigned k=0;k<40;++k){
        Builder g;std::vector<Id> ids;for(unsigned i=0;i<4;++i)ids.push_back(g.input());
        for(unsigned i=0;i<40;++i){auto a=ids[rng()%ids.size()],b=ids[rng()%ids.size()];ids.push_back(g.binary(static_cast<Op>(2+rng()%3),a,b));}
        std::vector<Id> out{ids[0],ids[1],ids[2],ids[3],ids.back(),ids.back(),ids[ids.size()-2]};
        Batch batch(g,out);manti::dag69::Batch oracle(g,out);
        for(unsigned f=0;f<16;++f){Rows rows;
            for(unsigned r=0;r<(f*7)%23;++r){std::vector<Q> row;for(unsigned j=0;j<4;++j){
                auto k=rng()%5;Q q=k==0?power(64+rng()%130):k==1?Q(static_cast<long>(rng()%21)-10,3):Q(static_cast<long>(rng()%101)-50);
                if(rng()%2)q=-q;row.push_back(q);}rows.push_back(std::move(row));}
            auto expected=oracle.evaluate(rows).outputs;
            for(auto m:modes){auto res=batch.evaluate(rows,m,true);ck(res.outputs==expected);
                ck(res.stats.native_ops+res.stats.extended_ops==rows.size()*batch.plan_stats().arithmetic_ops);
                ck(res.stats.extended_ops==res.stats.wide_results+res.stats.gmp_results+res.stats.renarrowed);
                checks+=rows.size()*out.size();++frames;}
        }
    }
    Builder q;auto u=q.input(),v=q.input(),div=q.binary(Op::div,u,v);Batch invalid(q,{div,div});
    unsigned rejects=0;
    try{invalid.evaluate({{1,0}});throw std::logic_error("zero accepted");}catch(const std::domain_error&){++rejects;}
    ck(invalid.evaluate({{3,2}}).outputs==Rows{{Q(3,2),Q(3,2)}});
    try{invalid.evaluate({{1}});throw std::logic_error("shape accepted");}catch(const std::invalid_argument&){++rejects;}
    Q malformed(1);mpz_set_ui(mpq_denref(malformed.get_mpq_t()),0);
    try{invalid.evaluate({{malformed,1}});throw std::logic_error("malformed accepted");}catch(const std::domain_error&){++rejects;}
    ck(invalid.evaluate({{4,2}}).outputs==Rows{{2,2}});
    Builder constant;auto c=constant.constant(Q(1,3));Batch ce(constant,{c,c});ck(ce.evaluate({{}, {}}).outputs==Rows{{Q(1,3),Q(1,3)},{Q(1,3),Q(1,3)}});
    std::vector<Candidate> routes{{"gmp",[q,div](){auto ref=std::make_shared<manti::dag69::Batch>(q,std::vector<Id>{div});return [ref](const Rows& r){return ref->evaluate(r).outputs;};}},candidate(q,{div},Mode::native4)};
    auto d=manti::runtime75::calibrate(routes,routes.front().factory,std::vector<Rows>{{{1,2}},{{4,2}}},std::vector<Rows>{{{5,3}},{{6,3}}},{10000,3,.05,.1});ck(d.training.size()==2);
    std::cout<<"frames="<<frames<<" output_checks="<<checks<<" extended_ops="<<extended<<" renarrowed="<<renarrowed<<" wide_results="<<wide<<" gmp_results="<<gmp<<" vector_blocks="<<vector_blocks<<" rejects="<<rejects<<" avx2="<<manti::dag69::avx2_available()<<" avx512="<<manti::dag69::avx512_available()<<'\n';
}
