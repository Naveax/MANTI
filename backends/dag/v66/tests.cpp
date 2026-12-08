#include "exact_dag.hpp"
#include <iostream>
#include <random>
using namespace manti::dag66;
void ck(bool b){if(!b)throw std::runtime_error("DAG parity");}
int main(){
    Builder b;auto x=b.input(),y=b.input(),z=b.input(),two=b.constant(Q(2)),again=b.constant(Q(4,2));
    ck(two==again);auto a=b.binary(Op::add,x,y);ck(a==b.binary(Op::add,y,x));
    auto sq=b.binary(Op::mul,a,a),den=b.binary(Op::sub,z,two),out=b.binary(Op::div,sq,den);
    auto unused=b.binary(Op::div,x,b.constant(0));(void)unused;
    Engine e(b,{out,sq});ck(e.inputs()==std::vector<Id>{x,y,z});
    ck(e.reset({1,2,5}).evaluated==4);ck(e.outputs()==std::vector<Q>{3,9});
    auto s=e.update({{x,2},{y,1}});ck(s.input_changes==2&&s.evaluated==1&&s.value_changes==0);ck(e.outputs()==std::vector<Q>{3,9});
    auto saved=e.outputs();unsigned rejected=0;
    try{e.update({{z,2},{x,999}});throw std::logic_error("division accepted");}catch(const std::domain_error&){++rejected;}
    ck(e.outputs()==saved);try{e.update({{x,1},{x,2}});throw std::logic_error("duplicate accepted");}catch(const std::invalid_argument&){++rejected;}
    try{e.update({{a,1}});throw std::logic_error("noninput accepted");}catch(const std::invalid_argument&){++rejected;}
    try{e.reset({1,2,2});throw std::logic_error("bad reset accepted");}catch(const std::domain_error&){++rejected;}
    ck(e.outputs()==saved);ck(e.update({{z,5}}).evaluated==0);
    mpz_class big=1;big<<=256;Q q(big);
    e.update({{x,q},{y,Q(1,3)},{z,Q(7,2)}});Q sum=q+Q(1,3);Q square=sum*sum;ck(e.outputs()==std::vector<Q>{Q(square/Q(3,2)),square});
    std::mt19937 g(660066);std::size_t checks=0,frames=0;
    for(unsigned scene=0;scene<32;++scene){
        Builder d;std::vector<Id> in;for(unsigned i=0;i<8;++i)in.push_back(d.input());
        auto one=d.constant(1);std::vector<Id> pool=in;pool.push_back(one);
        for(unsigned k=0;k<120;++k){auto a=pool[g()%pool.size()],b=pool[g()%pool.size()];auto op=k%3==0?Op::add:k%3==1?Op::sub:Op::mul;pool.push_back(d.binary(op,a,b));}
        std::vector<Id> outputs=pool;Engine inc(d,outputs),full(d,outputs);std::vector<Q> values(8,1);inc.reset(values);
        for(unsigned f=0;f<64;++f){std::vector<Edit> edits;for(unsigned j=0;j<8;++j)if(g()%4==0){values[j]=Q(static_cast<int>(g()%9)-4,1+g()%5);values[j].canonicalize();edits.push_back({in[j],values[j]});}
            inc.update(edits);full.reset(values);ck(inc.outputs()==full.outputs());checks+=outputs.size();++frames;
        }
    }
    std::cout<<"frames="<<frames<<" rational_outputs="<<checks<<" rejects="<<rejected<<'\n';
}
