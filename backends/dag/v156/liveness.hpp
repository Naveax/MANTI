#pragma once
#include "../v102/candidate.hpp"
#include <queue>
namespace manti::dag156 {
using dag102::Q;using dag102::Z;using dag102::I;using dag102::Id;using dag102::Rows;using dag102::Builder;
using dag102::Program;using dag102::Code;
struct Layout{
    Program program;
    std::vector<std::size_t> slot;
    std::size_t slots=0,aliases=0;
    Layout()=default;
    explicit Layout(Program p,bool reuse=true):program(std::move(p)),slot(program.nodes.size(),SIZE_MAX){
        const auto n=program.nodes.size();
        std::vector<std::size_t> last(n);
        std::iota(last.begin(),last.end(),0);
        for(std::size_t i=0;i<n;++i){
            const auto& node=program.nodes[i];
            if(node.code==Code::add||node.code==Code::mul){
                if(node.a>=i||node.b>=i)throw std::logic_error("non-topological program");
                last[node.a]=i;last[node.b]=i;
            }
        }
        for(auto [num,den]:program.outputs){
            if(num>=n||den>=n)throw std::logic_error("output index");
            last[num]=last[den]=n;
        }
        // Only computed nodes own GMP slots. Constants and inputs borrow.
        // Last-use ownership transfer is allowed only for alias-safe GMP
        // arithmetic; outputs remain pinned through materialization.
        using Live=std::pair<std::size_t,std::size_t>;
        std::priority_queue<Live,std::vector<Live>,std::greater<Live>> live;
        std::vector<std::size_t> free,owner;
        for(std::size_t i=0;i<n;++i){
            while(!live.empty()&&live.top().first<i){
                const auto previous=live.top().second;live.pop();
                const auto s=slot[previous];
                // A transferred slot can have stale queue records.
                if(owner[s]==previous){free.push_back(s);owner[s]=SIZE_MAX;}
            }
            const auto& node=program.nodes[i];
            if(node.code!=Code::add&&node.code!=Code::mul)continue;
            // GMP add/mul/mul_si allow destination to alias an operand.
            // Transfer only owned slots at exact final use, never inputs,
            // constants, or output-pinned nodes. a==b is also legal.
            if(reuse){
                for(auto operand:{node.a,node.b}){
                    if(slot[operand]!=SIZE_MAX&&last[operand]==i){
                        const auto s=slot[operand];
                        if(owner[s]!=operand)throw std::logic_error("live slot ownership");
                        slot[i]=s;++aliases;break;
                    }
                }
            }
            if(slot[i]==SIZE_MAX){
                if(free.empty()){slot[i]=slots++;owner.push_back(SIZE_MAX);}
                else{slot[i]=free.back();free.pop_back();}
            }
            owner[slot[i]]=i;
            live.emplace(last[i],i);
        }
    }
};
struct Stats{
    std::size_t integer_ops=0,fraction_ops=0,integer_slots=0,fraction_slots=0;
    std::size_t native_rows=0,gmp_rows=0,integral_rows=0;
    std::size_t integer_aliases=0,fraction_aliases=0;
};
class Workspace {
    const Layout& layout_;
    std::vector<Z> storage_;
    std::vector<mpz_srcptr> refs_;
#if defined(__SIZEOF_INT128__)
    std::vector<dag102::W> native_;
#endif
public:
    explicit Workspace(const Layout& l):layout_(l),storage_(l.slots),refs_(l.program.nodes.size())
#if defined(__SIZEOF_INT128__)
    ,native_(l.program.nodes.size())
#endif
    {
        for(std::size_t i=0;i<refs_.size();++i){
            const auto& n=l.program.nodes[i];
            if(n.code==Code::constant)refs_[i]=n.value.get_mpz_t();
            else if(n.code!=Code::input)refs_[i]=storage_[l.slot[i]].get_mpz_t();
        }
    }
    bool native(const std::vector<Q>& row){
#if defined(__SIZEOF_INT128__)
        const auto& p=layout_.program;
        for(std::size_t i=0;i<p.nodes.size();++i){
            const auto& n=p.nodes[i];
            if(n.code==Code::input){I v;if(!dag96::read64(dag102::Workspace::symbol(row,n.a),v))return false;native_[i]=v;}
            else if(n.code==Code::constant){if(!n.fits)return false;native_[i]=n.small;}
            else if(n.code==Code::add){if(__builtin_add_overflow(native_[n.a],native_[n.b],&native_[i]))return false;}
            else if(__builtin_mul_overflow(native_[n.a],native_[n.b],&native_[i]))return false;
        }
        return true;
#else
        (void)row;return false;
#endif
    }
    void gmp(const std::vector<Q>& row){
        const auto& p=layout_.program;
        for(std::size_t i=0;i<p.nodes.size();++i){
            const auto& n=p.nodes[i];
            if(n.code==Code::input)refs_[i]=dag102::Workspace::symbol(row,n.a);
            else if(n.code==Code::constant)continue;
            else{
                auto dst=storage_[layout_.slot[i]].get_mpz_t();
                if(n.code==Code::add)mpz_add(dst,refs_[n.a],refs_[n.b]);
                else{
                    const auto& a=p.nodes[n.a];const auto& b=p.nodes[n.b];
                    if(a.code==Code::constant&&a.fits&&a.small>=std::numeric_limits<long>::min()&&a.small<=std::numeric_limits<long>::max())
                        mpz_mul_si(dst,refs_[n.b],static_cast<long>(a.small));
                    else if(b.code==Code::constant&&b.fits&&b.small>=std::numeric_limits<long>::min()&&b.small<=std::numeric_limits<long>::max())
                        mpz_mul_si(dst,refs_[n.a],static_cast<long>(b.small));
                    else mpz_mul(dst,refs_[n.a],refs_[n.b]);
                }
            }
        }
    }
    Q output(std::size_t index,bool used_native)const{
        auto [n,d]=layout_.program.outputs[index];Q q;
#if defined(__SIZEOF_INT128__)
        if(used_native){dag102::set_w(mpq_numref(q.get_mpq_t()),native_[n]);dag102::set_w(mpq_denref(q.get_mpq_t()),native_[d]);}
        else
#endif
        {mpz_set(mpq_numref(q.get_mpq_t()),refs_[n]);mpz_set(mpq_denref(q.get_mpq_t()),refs_[d]);}
        if(mpz_cmp_ui(mpq_denref(q.get_mpq_t()),1)!=0)q.canonicalize();
        return q;
    }
    // Clear borrowed input pointers at the end of every GMP row, including
    // exceptional exits. No row storage is retained by the session.
    void clear_inputs()noexcept{
        for(auto i:inputs_)refs_[i]=nullptr;
    }
private:
    std::vector<std::size_t> inputs_;
public:
    void prepare_inputs(){
        for(std::size_t i=0;i<layout_.program.nodes.size();++i)
            if(layout_.program.nodes[i].code==Code::input)inputs_.push_back(i);
    }
};
class Session;
class Plan {
    friend class Session;
    Layout integral_,fraction_;
    std::vector<Id> inputs_;
    std::vector<std::size_t> map_,last_;
    Plan()=default;
public:
    static std::shared_ptr<const Plan> compile(const Builder& b,const std::vector<Id>& out,dag96::Limits limits={},bool reuse=true){
        auto base=dag96::Plan::compile(b,out,limits);if(!base)return {};
        std::shared_ptr<Plan> p(new Plan);
        try{
            p->integral_=Layout(Program::compile(base->formulas(),true),reuse);
            p->fraction_=Layout(Program::compile(base->formulas(),false),reuse);
        }catch(const std::length_error&){return {};}
        p->inputs_=base->inputs();p->map_=base->output_map();
        p->last_.resize(base->formulas().size());
        for(std::size_t i=0;i<p->map_.size();++i)p->last_[p->map_[i]]=i;
        return p;
    }
    const auto& inputs()const noexcept{return inputs_;}
    Stats stats()const noexcept{return {integral_.program.arithmetic,fraction_.program.arithmetic,integral_.slots,fraction_.slots,0,0,0,integral_.aliases,fraction_.aliases};}
};
class Session{
    std::shared_ptr<const Plan> plan_;
    Workspace integer_,fraction_;
    static std::shared_ptr<const Plan> checked(std::shared_ptr<const Plan> p){
        if(!p)throw std::invalid_argument("missing plan");return p;
    }
public:
    explicit Session(std::shared_ptr<const Plan> p):plan_(checked(std::move(p))),
        integer_(plan_->integral_),fraction_(plan_->fraction_){
        integer_.prepare_inputs();fraction_.prepare_inputs();
    }
    Session(const Session&)=delete;Session& operator=(const Session&)=delete;
    // Single caller. The immutable plan can be shared by independent sessions.
    Rows evaluate(const Rows& rows,Stats* evidence=nullptr){
        Stats s=plan_->stats();Rows result;result.reserve(rows.size());
        std::vector<Q> unique(plan_->last_.size());
        for(const auto& row:rows){
            if(row.size()!=plan_->inputs_.size())throw std::invalid_argument("input count");
            bool all_integer=true;
            for(const auto& q:row){
                auto d=mpq_denref(q.get_mpq_t());
                if(mpz_sgn(d)==0)throw std::domain_error("zero denominator");
                all_integer=all_integer&&mpz_cmp_ui(d,1)==0;
            }
            if(all_integer)++s.integral_rows;
            auto& w=all_integer?integer_:fraction_;
            bool native=w.native(row);
            struct Clear{Workspace& w;bool active;~Clear(){if(active)w.clear_inputs();}} guard{w,!native};
            if(native)++s.native_rows;else{w.gmp(row);++s.gmp_rows;}
            std::vector<Q> out;out.reserve(plan_->map_.size());
            if(plan_->map_.size()==1)out.push_back(w.output(plan_->map_[0],native));
            else{
                for(std::size_t i=0;i<plan_->last_.size();++i)unique[i]=w.output(i,native);
                for(std::size_t i=0;i<plan_->map_.size();++i){
                    auto k=plan_->map_[i];if(plan_->last_[k]==i)out.push_back(std::move(unique[k]));else out.push_back(unique[k]);
                }
            }
            result.push_back(std::move(out));
        }
        if(evidence)*evidence=s;return result;
    }
};
using Candidate=runtime75::Candidate<Rows,Rows>;
inline void append(std::vector<Candidate>& r,const Builder& b,const std::vector<Id>& out){
    auto p=Plan::compile(b,out);if(!p)return;
    r.push_back({"v156/last_use_alias",[p](){auto s=std::make_shared<Session>(p);return [s](const Rows& rows){return s->evaluate(rows);};}});
}
}
