#pragma once
#include "../v88/affine.hpp"
namespace manti::dag96 {
using dag66::Q;using dag66::Id;using dag66::Builder;using dag66::Op;using dag69::Rows;using dag69::I;
using Z=mpz_class;
using Monomial=std::vector<std::size_t>; // sorted input positions, repeats denote powers
using Polynomial=std::map<Monomial,Q>;
struct Limits {std::size_t max_nodes=4096,max_terms=64,max_bits=4096,max_degree=4,max_inputs=32,max_products=1000000;};
struct Stats {std::size_t before=0,after=0,native=0,gmp=0;};
struct Factor {std::size_t input;bool denominator;};
struct Term {Z coefficient;I small=0;std::vector<Factor> factors;};
struct Formula {Z denominator=1;I small=1;bool native_coefficients=true;std::vector<Factor> denominator_factors;std::vector<Term> terms;};
inline bool valid(Limits l){
    return l.max_nodes&&l.max_nodes<=8192&&l.max_terms&&l.max_terms<=256&&l.max_bits&&l.max_bits<=8192&&l.max_degree&&l.max_degree<=8&&l.max_inputs&&l.max_inputs<=64&&l.max_products&&l.max_products<=4000000;
}
inline void prune(Polynomial& p){for(auto i=p.begin();i!=p.end();)if(i->second==0)i=p.erase(i);else ++i;}
inline bool bounded(const Polynomial& p,Limits l){
    if(p.size()>l.max_terms)return false;
    for(auto& t:p)if(t.first.size()>l.max_degree||!dag88::bounded(t.second,l.max_bits))return false;
    return true;
}
inline bool read64(mpz_srcptr p,I& out){
    if constexpr(sizeof(long)>=sizeof(I)){if(!mpz_fits_slong_p(p))return false;out=static_cast<I>(mpz_get_si(p));return true;}
    else{if(mpz_sizeinbase(p,2)>64)return false;std::uint64_t v=0;std::size_t count=0;mpz_export(&v,&count,-1,sizeof(v),0,0,p);
        auto sign=std::uint64_t(1)<<63;bool neg=mpz_sgn(p)<0;if(v>sign||(!neg&&v==sign))return false;
        out=neg?(v==sign?INT64_MIN:-static_cast<I>(v)):static_cast<I>(v);return true;}
}
class Plan {
    std::vector<Id> inputs_;
    std::vector<Formula> formulas_;
    std::vector<std::size_t> output_map_;
    Stats stats_;
    Plan()=default;
public:
    static std::unique_ptr<Plan> compile(const Builder& b,const std::vector<Id>& out,Limits l={}){
        if(!valid(l)||out.empty())throw std::invalid_argument("polynomial limits or outputs");
        auto& nodes=b.nodes();for(auto i:out)if(i>=nodes.size())throw std::invalid_argument("output");
        if(nodes.size()>l.max_nodes||out.size()>l.max_nodes)return {};
        std::vector<unsigned char> active(nodes.size());for(auto i:out)active[i]=1;
        for(Id i=nodes.size();i-->0;)if(active[i]&&nodes[i].op!=Op::input&&nodes[i].op!=Op::constant)active[nodes[i].a]=active[nodes[i].b]=1;
        std::unique_ptr<Plan> plan(new Plan);
        std::vector<Polynomial> polys(nodes.size());std::size_t products=0;
        for(Id i=0;i<nodes.size();++i)if(active[i]){
            auto& n=nodes[i];Polynomial p;
            if(n.op==Op::input){
                if(plan->inputs_.size()>=l.max_inputs)return {};
                p[{plan->inputs_.size()}]=1;plan->inputs_.push_back(i);
            }else if(n.op==Op::constant){if(!dag88::bounded(n.value,l.max_bits))return {};if(n.value!=0)p[{}]=n.value;}
            else{
                ++plan->stats_.before;const auto& a=polys[n.a];const auto& c=polys[n.b];
                if(n.op==Op::add||n.op==Op::sub){
                    p=a;for(auto& t:c)if(n.op==Op::add)p[t.first]+=t.second;else p[t.first]-=t.second;
                }else if(n.op==Op::mul){
                    for(auto& x:a)for(auto& y:c){
                        if(++products>l.max_products||x.first.size()+y.first.size()>l.max_degree)return {};
                        Monomial key;key.reserve(x.first.size()+y.first.size());
                        std::merge(x.first.begin(),x.first.end(),y.first.begin(),y.first.end(),std::back_inserter(key));
                        p[key]+=x.second*y.second;
                        if(p.size()>l.max_terms||!dag88::bounded(p.at(key),l.max_bits))return {};
                    }
                }else if(n.op==Op::div){
                    // Any partial subtree rejects the entire plan, even if later cancelled.
                    if(c.size()!=1||!c.begin()->first.empty()||c.begin()->second==0)return {};
                    p=a;for(auto& t:p)t.second/=c.begin()->second;
                }else return {};
            }
            prune(p);if(!bounded(p,l))return {};polys[i]=std::move(p);
        }
        std::map<Id,std::size_t> seen;
        for(auto id:out){
            auto entry=seen.emplace(id,plan->formulas_.size());plan->output_map_.push_back(entry.first->second);
            if(!entry.second)continue;
            auto& p=polys[id];Formula f;
            std::vector<unsigned> degree(plan->inputs_.size());
            for(auto& t:p){
                Z den=t.second.get_den();mpz_lcm(f.denominator.get_mpz_t(),f.denominator.get_mpz_t(),den.get_mpz_t());
                if(mpz_sizeinbase(f.denominator.get_mpz_t(),2)>l.max_bits)return {};
                for(std::size_t k=0;k<t.first.size();){auto j=k+1;while(j<t.first.size()&&t.first[j]==t.first[k])++j;
                    degree[t.first[k]]=std::max(degree[t.first[k]],static_cast<unsigned>(j-k));k=j;}
            }
            f.native_coefficients=read64(f.denominator.get_mpz_t(),f.small);
            for(std::size_t k=0;k<degree.size();++k)for(unsigned e=0;e<degree[k];++e)f.denominator_factors.push_back({k,true});
            std::size_t estimate=p.empty()?0:p.size()-1;
            for(auto& t:p){
                Term z;z.coefficient=t.second.get_num()*(f.denominator/t.second.get_den());
                if(mpz_sizeinbase(z.coefficient.get_mpz_t(),2)>l.max_bits)return {};
                f.native_coefficients=read64(z.coefficient.get_mpz_t(),z.small)&&f.native_coefficients;
                for(std::size_t k=0;k<degree.size();++k){
                    auto e=static_cast<unsigned>(std::count(t.first.begin(),t.first.end(),k));
                    for(unsigned j=0;j<e;++j)z.factors.push_back({k,false});
                    for(unsigned j=e;j<degree[k];++j)z.factors.push_back({k,true});
                }
                // Estimate reduced arithmetic on integer inputs, not a measured runtime guarantee.
                if(!t.first.empty())estimate+=t.first.size()-1+(t.second!=1);
                f.terms.push_back(std::move(z));
            }
            plan->stats_.after+=estimate;plan->formulas_.push_back(std::move(f));
        }
        if(plan->stats_.after>=plan->stats_.before)return {};
        return plan;
    }
    const auto& inputs()const noexcept{return inputs_;}
    Stats stats()const noexcept{return stats_;}
    const std::vector<Formula>& formulas()const noexcept{return formulas_;}
    const std::vector<std::size_t>& output_map()const noexcept{return output_map_;}
    Rows evaluate(const Rows& rows,Stats* evidence=nullptr)const{
        Stats s=stats_;Rows result;result.reserve(rows.size());
        std::vector<std::array<I,2>> small(inputs_.size());
        std::vector<Q> values;values.reserve(formulas_.size());
        Z temp;
        for(auto& row:rows){
            if(row.size()!=inputs_.size())throw std::invalid_argument("input count");
            bool native=true,integral=true;
            for(std::size_t k=0;k<row.size();++k){
                auto n=mpq_numref(row[k].get_mpq_t()),d=mpq_denref(row[k].get_mpq_t());
                if(mpz_sgn(d)==0)throw std::domain_error("zero denominator");
                integral=integral&&mpz_cmp_ui(d,1)==0;
                bool ok=read64(n,small[k][0])&&read64(d,small[k][1]);native=native&&ok;
            }
            values.clear();
            for(auto& f:formulas_){
                Q q;bool ok=native&&f.native_coefficients;I num=0,den=f.small;
                if(ok){
                    for(auto& z:f.terms){
                        I v=z.small;
                        for(auto& factor:z.factors){
                            auto x=small[factor.input][factor.denominator?1:0];
                            if(x!=1&&!dag69::scalar(Op::mul,v,x,v)){ok=false;break;}
                        }
                        if(!ok||!dag69::scalar(Op::add,num,v,num)){ok=false;break;}
                    }
                    if(ok&&!integral)for(auto& factor:f.denominator_factors){
                        if(!dag69::scalar(Op::mul,den,small[factor.input][1],den)){ok=false;break;}
                    }
                }
                if(ok){
                    // No signed negation of INT64_MIN. Import through portable signed conversion.
                    q=dag69::rational(num);
                    if(den!=1){auto d=dag69::rational(den);mpz_set(mpq_denref(q.get_mpq_t()),mpq_numref(d.get_mpq_t()));q.canonicalize();}
                    ++s.native;
                }else{
                    auto n=mpq_numref(q.get_mpq_t()),d=mpq_denref(q.get_mpq_t());
                    mpz_set_ui(n,0);mpz_set(d,f.denominator.get_mpz_t());
                    for(auto& z:f.terms){
                        mpz_set(temp.get_mpz_t(),z.coefficient.get_mpz_t());
                        for(auto& factor:z.factors){
                            if(integral&&factor.denominator)continue;
                            auto x=factor.denominator?mpq_denref(row[factor.input].get_mpq_t()):mpq_numref(row[factor.input].get_mpq_t());
                            mpz_mul(temp.get_mpz_t(),temp.get_mpz_t(),x);
                        }
                        mpz_add(n,n,temp.get_mpz_t());
                    }
                    if(!integral)for(auto& factor:f.denominator_factors)mpz_mul(d,d,mpq_denref(row[factor.input].get_mpq_t()));
                    if(mpz_cmp_ui(d,1)!=0)q.canonicalize();
                    ++s.gmp;
                }
                values.push_back(std::move(q));
            }
            std::vector<Q> output;output.reserve(output_map_.size());
            for(auto i:output_map_)output.push_back(values[i]);result.push_back(std::move(output));
        }
        if(evidence)*evidence=s;return result;
    }
};
}
