#pragma once
#include "../v69/batch.hpp"
#include <memory>
namespace manti::dag88 {
using dag66::Q;using dag66::Id;using dag66::Op;using dag66::Builder;using dag69::Rows;using dag69::I;
struct Limits {std::size_t max_nodes=4096,max_terms=64,max_bits=4096;};
struct Stats {std::size_t before=0,after=0,native=0,direct_gmp=0,general_gmp=0;};
struct Form {
    Q bias=0;std::map<std::size_t,Q> terms;
};
inline bool bounded(const Q& q,std::size_t bits){
    return mpz_sizeinbase(mpq_numref(q.get_mpq_t()),2)<=bits&&mpz_sizeinbase(mpq_denref(q.get_mpq_t()),2)<=bits;
}
inline bool bounded(const Form& f,Limits l){
    if(f.terms.size()>l.max_terms||!bounded(f.bias,l.max_bits))return false;
    for(auto& p:f.terms)if(!bounded(p.second,l.max_bits))return false;return true;
}
inline void prune(Form& f){for(auto i=f.terms.begin();i!=f.terms.end();)if(i->second==0)i=f.terms.erase(i);else ++i;}
class Plan {
    struct Formula {
        Form f;bool single=false,small=false;
        std::size_t input=0;I a64=0,b64=0;
        mpz_class a,b,d;
    };
    std::vector<Id> inputs_;
    std::vector<Formula> outputs_;
    Stats stats_;
    Plan()=default;
public:
    static std::unique_ptr<Plan> compile(const Builder& b,const std::vector<Id>& outputs,Limits l={}){
        if(!l.max_nodes||!l.max_terms||!l.max_bits||l.max_nodes>65536||l.max_terms>1024||l.max_bits>65536)throw std::invalid_argument("affine limits");
        const auto& nodes=b.nodes();
        if(outputs.empty())throw std::invalid_argument("outputs");
        for(auto id:outputs)if(id>=nodes.size())throw std::invalid_argument("output");
        if(nodes.size()>l.max_nodes||outputs.size()>l.max_nodes)return {};
        std::vector<unsigned char> active(nodes.size());
        for(auto i:outputs)active[i]=1;
        for(Id i=nodes.size();i-->0;)if(active[i]&&nodes[i].op!=Op::input&&nodes[i].op!=Op::constant)active[nodes[i].a]=active[nodes[i].b]=1;
        std::unique_ptr<Plan> p(new Plan);
        std::vector<Form> forms(nodes.size());
        for(Id i=0;i<nodes.size();++i)if(active[i]){
            auto& n=nodes[i];Form f;
            if(n.op==Op::input){f.terms.emplace(p->inputs_.size(),Q(1));p->inputs_.push_back(i);}
            else if(n.op==Op::constant){if(!bounded(n.value,l.max_bits))return {};f.bias=n.value;}
            else{
                ++p->stats_.before;const auto& a=forms[n.a];const auto& c=forms[n.b];
                if(n.op==Op::add||n.op==Op::sub){
                    f=a;if(n.op==Op::add)f.bias+=c.bias;else f.bias-=c.bias;
                    for(auto& q:c.terms){if(n.op==Op::add)f.terms[q.first]+=q.second;else f.terms[q.first]-=q.second;}
                }else if(n.op==Op::mul){
                    if(!a.terms.empty()&&!c.terms.empty())return {};
                    const auto& x=a.terms.empty()?c:a;const auto& scalar=a.terms.empty()?a.bias:c.bias;
                    f=x;f.bias*=scalar;for(auto& q:f.terms)q.second*=scalar;
                }else if(n.op==Op::div){
                    // Only proven constant nonzero divisors. Never erase a possibly failing subtree.
                    if(!c.terms.empty()||c.bias==0)return {};
                    f=a;f.bias/=c.bias;for(auto& q:f.terms)q.second/=c.bias;
                }else return {};
            }
            prune(f);if(!bounded(f,l))return {};forms[i]=std::move(f);
        }
        std::set<Id> counted;
        for(auto id:outputs){
            Formula z;z.f=forms[id];
            if(counted.insert(id).second){
                auto n=z.f.terms.size();std::size_t ops=n?n-1:0;
                if(n&&z.f.bias!=0)++ops;
                for(auto& q:z.f.terms)if(q.second!=1)++ops;
                p->stats_.after+=ops;
            }
            if(z.f.terms.size()==1){
                z.single=true;z.input=z.f.terms.begin()->first;const auto& a=z.f.terms.begin()->second;
                auto ad=a.get_den(),bd=z.f.bias.get_den();mpz_lcm(z.d.get_mpz_t(),ad.get_mpz_t(),bd.get_mpz_t());
                if(mpz_sizeinbase(z.d.get_mpz_t(),2)>l.max_bits)return {};
                z.a=a.get_num()*(z.d/ad);z.b=z.f.bias.get_num()*(z.d/bd);
                if(mpz_sizeinbase(z.a.get_mpz_t(),2)>l.max_bits||mpz_sizeinbase(z.b.get_mpz_t(),2)>l.max_bits)return {};
                z.small=z.d==1&&dag69::native(a,z.a64)&&dag69::native(z.f.bias,z.b64);
            }p->outputs_.push_back(std::move(z));
        }
        // Estimate is per distinct original output; no universal cost guarantee.
        if(p->stats_.after>=p->stats_.before)return {};
        return p;
    }
    const std::vector<Id>& inputs()const noexcept{return inputs_;}
    Stats stats()const noexcept{return stats_;}
    const Form& form(std::size_t i)const{return outputs_.at(i).f;}
    Rows evaluate(const Rows& rows,Stats* evidence=nullptr)const{
        Rows result;result.reserve(rows.size());Stats s=stats_;
        for(const auto& row:rows){
            if(row.size()!=inputs_.size())throw std::invalid_argument("input count");
            // Even cancelled/unused inputs must be valid rationals.
            for(auto& q:row)if(mpz_sgn(mpq_denref(q.get_mpq_t()))==0)throw std::domain_error("zero denominator");
            std::vector<Q> out;out.reserve(outputs_.size());
            for(const auto& z:outputs_){
                if(z.f.terms.empty()){out.push_back(z.f.bias);continue;}
                if(z.single){
                    const auto& x=row[z.input];I v=0,t=0,y=0;
                    if(z.small&&dag69::native(x,v)&&dag69::scalar(Op::mul,v,z.a64,t)&&dag69::scalar(Op::add,t,z.b64,y)){
                        out.push_back(dag69::rational(y));++s.native;continue;
                    }
                    // (A*n+B*d)/(D*d); one final canonicalization, no whole-row replay.
                    // This also handles noncanonical and negative-denominator inputs exactly.
                    Q q;auto num=mpq_numref(q.get_mpq_t()),den=mpq_denref(q.get_mpq_t());
                    auto xn=mpq_numref(x.get_mpq_t()),xd=mpq_denref(x.get_mpq_t());
                    mpz_mul(num,z.a.get_mpz_t(),xn);mpz_addmul(num,z.b.get_mpz_t(),xd);
                    mpz_mul(den,z.d.get_mpz_t(),xd);q.canonicalize();
                    out.push_back(std::move(q));++s.direct_gmp;continue;
                }
                Q v=z.f.bias;
                for(auto& term:z.f.terms)v+=term.second*dag66::canonical(row[term.first]);
                out.push_back(std::move(v));++s.general_gmp;
            }
            result.push_back(std::move(out));
        }
        if(evidence)*evidence=s;return result;
    }
};
}
