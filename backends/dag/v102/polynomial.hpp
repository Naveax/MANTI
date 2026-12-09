#pragma once
#include "../v96/polynomial.hpp"
#include <tuple>
#include <numeric>
namespace manti::dag102 {
using dag96::Q;using dag96::Z;using dag96::I;using dag96::Id;using dag96::Rows;using dag96::Builder;
enum class Code{input,constant,add,mul};
struct Node{
    Code code;std::size_t a=0,b=0;Z value=0;I small=0;bool fits=true;
};
struct Product{Z coefficient;std::vector<std::size_t> factors;};
struct Program{
    std::vector<Node> nodes;
    std::vector<std::pair<std::size_t,std::size_t>> outputs;
    std::size_t arithmetic=0;
    std::map<Z,std::size_t> constants;
    std::map<std::size_t,std::size_t> inputs;
    std::map<std::tuple<Code,std::size_t,std::size_t>,std::size_t> expressions;
    static constexpr std::size_t max_nodes=65536;
    std::size_t push(Node n){
        if(nodes.size()>=max_nodes)throw std::length_error("polynomial program budget");
        nodes.push_back(std::move(n));return nodes.size()-1;
    }
    std::size_t constant(const Z& z){
        auto i=constants.find(z);if(i!=constants.end())return i->second;
        Node n{Code::constant};n.value=z;n.fits=dag96::read64(z.get_mpz_t(),n.small);
        auto id=push(std::move(n));constants.emplace(z,id);return id;
    }
    std::size_t input(std::size_t symbol){
        auto i=inputs.find(symbol);if(i!=inputs.end())return i->second;
        auto id=push({Code::input,symbol});inputs.emplace(symbol,id);return id;
    }
    std::size_t binary(Code code,std::size_t a,std::size_t b){
        if(a>b)std::swap(a,b);
        const auto& x=nodes[a];const auto& y=nodes[b];
        if(x.code==Code::constant){
            if(code==Code::add&&x.value==0)return b;
            if(code==Code::mul&&x.value==0)return a;
            if(code==Code::mul&&x.value==1)return b;
        }
        if(y.code==Code::constant){
            if(code==Code::add&&y.value==0)return a;
            if(code==Code::mul&&y.value==0)return b;
            if(code==Code::mul&&y.value==1)return a;
        }
        auto key=std::make_tuple(code,a,b);auto i=expressions.find(key);if(i!=expressions.end())return i->second;
        auto id=push({code,a,b});expressions.emplace(key,id);++arithmetic;return id;
    }
    std::size_t single(const Product& p){
        auto v=constant(p.coefficient);
        for(auto x:p.factors)v=binary(Code::mul,v,input(x));
        return v;
    }
    // Greedy common-factor extraction on homogeneous numerator monomials.
    // Each recursive branch removes at least one factor or one term.
    std::size_t polynomial(const std::vector<Product>& terms,unsigned depth=0){
        if(depth>512)throw std::length_error("factor depth");
        if(terms.empty())return constant(Z(0));
        if(terms.size()==1)return single(terms.front());
        std::map<std::size_t,std::size_t> counts;
        for(auto& t:terms){std::size_t last=std::numeric_limits<std::size_t>::max();
            for(auto v:t.factors)if(v!=last){++counts[v];last=v;}}
        std::size_t best=0,count=1;
        for(auto& p:counts)if(p.second>count){best=p.first;count=p.second;}
        if(count==1){auto v=single(terms.front());for(std::size_t i=1;i<terms.size();++i)v=binary(Code::add,v,single(terms[i]));return v;}
        std::vector<Product> with,without;
        for(auto t:terms){auto i=std::lower_bound(t.factors.begin(),t.factors.end(),best);
            if(i!=t.factors.end()&&*i==best){t.factors.erase(i);with.push_back(std::move(t));}
            else without.push_back(std::move(t));}
        auto a=polynomial(with,depth+1);auto b=input(best);auto v=binary(Code::mul,a,b);
        if(without.empty())return v;
        return binary(Code::add,v,polynomial(without,depth+1));
    }
    static Program compile(const std::vector<dag96::Formula>& fs,bool integral){
        Program p;
        for(auto& f:fs){
            std::vector<Product> terms;
            for(auto& t:f.terms){
                Product z{t.coefficient,{}};
                for(auto x:t.factors)if(!(integral&&x.denominator))z.factors.push_back(2*x.input+unsigned(x.denominator));
                std::sort(z.factors.begin(),z.factors.end());terms.push_back(std::move(z));
            }
            auto n=p.polynomial(terms),d=p.constant(f.denominator);
            if(!integral)for(auto x:f.denominator_factors)d=p.binary(Code::mul,d,p.input(2*x.input+1));
            p.outputs.emplace_back(n,d);
        }
        // Construction tables not needed during execution.
        p.constants.clear();p.inputs.clear();p.expressions.clear();return p;
    }
};
struct Stats{std::size_t integer_ops=0,fraction_ops=0,native_rows=0,gmp_rows=0,integral_rows=0;};
#if defined(__SIZEOF_INT128__)
using W=__int128;using U=unsigned __int128;
inline void set_w(mpz_ptr out,W v){
    if(v>=std::numeric_limits<long>::min()&&v<=std::numeric_limits<long>::max()){mpz_set_si(out,static_cast<long>(v));return;}
    U a=v<0?U(0)-static_cast<U>(v):static_cast<U>(v);
    std::uint64_t words[2]={static_cast<std::uint64_t>(a),static_cast<std::uint64_t>(a>>64)};
    mpz_import(out,words[1]?2:1,-1,sizeof(words[0]),0,0,words);if(v<0)mpz_neg(out,out);
}
#endif
class Workspace{
    const Program& p_;
    std::vector<Z> integers_;
    std::vector<mpz_srcptr> refs_;
#if defined(__SIZEOF_INT128__)
    std::vector<W> native_;
#endif
public:
    explicit Workspace(const Program& p):p_(p),integers_(p.nodes.size()),refs_(p.nodes.size())
#if defined(__SIZEOF_INT128__)
    ,native_(p.nodes.size())
#endif
    {
        for(std::size_t i=0;i<p.nodes.size();++i){
            auto& n=p.nodes[i];if(n.code==Code::constant)refs_[i]=n.value.get_mpz_t();
            else if(n.code!=Code::input)refs_[i]=integers_[i].get_mpz_t();
        }
    }
    static mpz_srcptr symbol(const std::vector<Q>& row,std::size_t i){
        auto q=row[i/2].get_mpq_t();return i%2?mpq_denref(q):mpq_numref(q);
    }
    bool native(const std::vector<Q>& row){
#if defined(__SIZEOF_INT128__)
        for(std::size_t i=0;i<p_.nodes.size();++i){auto& n=p_.nodes[i];
            if(n.code==Code::input){I v;if(!dag96::read64(symbol(row,n.a),v))return false;native_[i]=v;}
            else if(n.code==Code::constant){if(!n.fits)return false;native_[i]=n.small;}
            else if(n.code==Code::add){if(__builtin_add_overflow(native_[n.a],native_[n.b],&native_[i]))return false;}
            else if(__builtin_mul_overflow(native_[n.a],native_[n.b],&native_[i]))return false;
        }return true;
#else
        (void)row;return false;
#endif
    }
    void gmp(const std::vector<Q>& row){
        for(std::size_t i=0;i<p_.nodes.size();++i){auto& n=p_.nodes[i];
            if(n.code==Code::input)refs_[i]=symbol(row,n.a);
            else if(n.code==Code::add)mpz_add(integers_[i].get_mpz_t(),refs_[n.a],refs_[n.b]);
            else if(n.code==Code::mul){
                auto& a=p_.nodes[n.a];auto& b=p_.nodes[n.b];
                if(a.code==Code::constant&&a.fits&&a.small>=std::numeric_limits<long>::min()&&a.small<=std::numeric_limits<long>::max())
                    mpz_mul_si(integers_[i].get_mpz_t(),refs_[n.b],static_cast<long>(a.small));
                else if(b.code==Code::constant&&b.fits&&b.small>=std::numeric_limits<long>::min()&&b.small<=std::numeric_limits<long>::max())
                    mpz_mul_si(integers_[i].get_mpz_t(),refs_[n.a],static_cast<long>(b.small));
                else mpz_mul(integers_[i].get_mpz_t(),refs_[n.a],refs_[n.b]);
            }
        }
    }
    Q output(std::size_t index,bool used_native)const{
        auto [n,d]=p_.outputs[index];Q q;
#if defined(__SIZEOF_INT128__)
        if(used_native){set_w(mpq_numref(q.get_mpq_t()),native_[n]);set_w(mpq_denref(q.get_mpq_t()),native_[d]);}
        else
#endif
        {mpz_set(mpq_numref(q.get_mpq_t()),refs_[n]);mpz_set(mpq_denref(q.get_mpq_t()),refs_[d]);}
        if(mpz_cmp_ui(mpq_denref(q.get_mpq_t()),1)!=0)q.canonicalize();return q;
    }
};
class Plan{
    Program integral_,fraction_;
    std::vector<Id> inputs_;
    std::vector<std::size_t> map_,last_;
    Plan()=default;
public:
    static std::unique_ptr<Plan> compile(const Builder& b,const std::vector<Id>& out,dag96::Limits limits={}){
        auto base=dag96::Plan::compile(b,out,limits);if(!base)return {};
        std::unique_ptr<Plan> p(new Plan);
        try{p->integral_=Program::compile(base->formulas(),true);p->fraction_=Program::compile(base->formulas(),false);}
        catch(const std::length_error&){return {};}
        p->inputs_=base->inputs();p->map_=base->output_map();
        p->last_.resize(base->formulas().size());for(std::size_t i=0;i<p->map_.size();++i)p->last_[p->map_[i]]=i;
        return p;
    }
    const auto& inputs()const noexcept{return inputs_;}
    Stats stats()const noexcept{return {integral_.arithmetic,fraction_.arithmetic,0,0,0};}
    Rows evaluate(const Rows& rows,Stats* evidence=nullptr)const{
        Workspace integer(integral_),fraction(fraction_);Stats s=stats();
        Rows result;result.reserve(rows.size());std::vector<Q> unique(last_.size());
        for(auto& row:rows){
            if(row.size()!=inputs_.size())throw std::invalid_argument("input count");
            bool all_integer=true;
            for(auto& q:row){auto d=mpq_denref(q.get_mpq_t());if(mpz_sgn(d)==0)throw std::domain_error("zero denominator");all_integer=all_integer&&mpz_cmp_ui(d,1)==0;}
            auto& w=all_integer?integer:fraction;if(all_integer)++s.integral_rows;
            bool native=w.native(row);if(native)++s.native_rows;else{w.gmp(row);++s.gmp_rows;}
            std::vector<Q> out;out.reserve(map_.size());
            if(map_.size()==1)out.push_back(w.output(map_[0],native));
            else{
                for(std::size_t i=0;i<last_.size();++i)unique[i]=w.output(i,native);
                for(std::size_t i=0;i<map_.size();++i){auto k=map_[i];if(last_[k]==i)out.push_back(std::move(unique[k]));else out.push_back(unique[k]);}
            }
            result.push_back(std::move(out));
        }
        if(evidence)*evidence=s;return result;
    }
};
}
