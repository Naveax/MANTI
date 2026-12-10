#pragma once
#include "../v102/candidate.hpp"
#include <queue>
namespace manti::dag160 {
using dag102::Q;using dag102::Z;using dag102::I;using dag102::Id;using dag102::Rows;using dag102::Builder;
using dag102::Program;using dag102::Code;
struct Layout{
    Program program;
    std::vector<std::size_t> slot;
    std::size_t slots=0,aliases=0;
    std::vector<std::size_t> native_slot;
    std::size_t native_slots=0;
    bool decode_gmp=true,reduce_native=true;
    struct Instruction{Code code;std::size_t dst,a,b;I small;bool fits;};
    std::vector<Instruction> tape;
    std::vector<std::pair<std::size_t,std::size_t>> native_outputs;
    Layout()=default;
    explicit Layout(Program p,bool reuse=true,bool compact=true,bool decode=true,bool reduce=true):program(std::move(p)),slot(program.nodes.size(),SIZE_MAX),decode_gmp(decode),reduce_native(reduce){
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
        // Native inputs and constants are values, not borrowed references.
        // Their storage may also be recycled after final use. The tape
        // encodes physical indices once, outside repeated row execution.
        native_slot.assign(n,SIZE_MAX);
        while(!live.empty())live.pop();
        free.clear();owner.clear();
        for(std::size_t i=0;i<n;++i){
            const auto& node=program.nodes[i];
            if(compact){
                while(!live.empty()&&live.top().first<i){
                    auto previous=live.top().second;live.pop();
                    auto s=native_slot[previous];
                    if(owner[s]==previous){free.push_back(s);owner[s]=SIZE_MAX;}
                }
                if(node.code==Code::add||node.code==Code::mul){
                    for(auto operand:{node.a,node.b})if(last[operand]==i){
                        auto s=native_slot[operand];
                        if(owner[s]!=operand)throw std::logic_error("native slot ownership");
                        native_slot[i]=s;break;
                    }
                }
                if(native_slot[i]==SIZE_MAX){
                    if(free.empty()){native_slot[i]=native_slots++;owner.push_back(SIZE_MAX);}
                    else{native_slot[i]=free.back();free.pop_back();}
                }
                owner[native_slot[i]]=i;live.emplace(last[i],i);
            }else native_slot[i]=native_slots++;
            const bool arithmetic=node.code==Code::add||node.code==Code::mul;
            tape.push_back({node.code,native_slot[i],arithmetic?native_slot[node.a]:node.a,arithmetic?native_slot[node.b]:node.b,node.small,node.fits});
        }
        for(auto [num,den]:program.outputs)native_outputs.emplace_back(native_slot[num],native_slot[den]);
    }
};
struct Stats{
    std::size_t integer_ops=0,fraction_ops=0,integer_slots=0,fraction_slots=0;
    std::size_t native_rows=0,gmp_rows=0,integral_rows=0;
    std::size_t integer_aliases=0,fraction_aliases=0;
    std::size_t integer_native_slots=0,fraction_native_slots=0;
    std::size_t native_reduced=0;
};
#if defined(__SIZEOF_INT128__)
// Exact machine-word fraction normalization. Unsigned magnitude handles
// INT128_MIN without signed negation. If either magnitude cannot fit
// unsigned long, preserve the established arbitrary-precision path.
// A successful result has positive denominator and coprime numerator.
inline bool reduce_word_fraction(mpq_ptr out,dag102::W n,dag102::W d){
    using U=dag102::U;
    if(d==0)return false;
    const U an=n<0?U(0)-static_cast<U>(n):static_cast<U>(n);
    const U ad=d<0?U(0)-static_cast<U>(d):static_cast<U>(d);
    constexpr auto max=std::numeric_limits<unsigned long>::max();
    if(an>max||ad>max)return false;
    auto a=static_cast<unsigned long>(an),b=static_cast<unsigned long>(ad);
    if(b!=1){const auto g=std::gcd(a,b);a/=g;b/=g;}
    mpz_set_ui(mpq_numref(out),a);mpz_set_ui(mpq_denref(out),b);
    if((n<0)!=(d<0))mpz_neg(mpq_numref(out),mpq_numref(out));
    return true;
}
#endif
class Workspace {
    const Layout& layout_;
    std::vector<Z> storage_;
    std::vector<mpz_srcptr> refs_;
    enum class GmpCode{add,mul,mul_small};
    // Pointers to ref entries are stable for the workspace lifetime.
    // Input entries are refreshed per row, never baked into instructions.
    struct GmpStep{GmpCode code;mpz_ptr dst;const mpz_srcptr* a;const mpz_srcptr* b;long small;};
    struct Binding{std::size_t node,symbol;};
    std::vector<GmpStep> gmp_tape_;
    std::vector<Binding> bindings_;
#if defined(__SIZEOF_INT128__)
    std::vector<dag102::W> native_;
#endif
public:
    explicit Workspace(const Layout& l):layout_(l),storage_(l.slots),refs_(l.program.nodes.size())
#if defined(__SIZEOF_INT128__)
    ,native_(l.native_slots)
#endif
    {
        for(std::size_t i=0;i<refs_.size();++i){
            const auto& n=l.program.nodes[i];
            if(n.code==Code::constant)refs_[i]=n.value.get_mpz_t();
            else if(n.code!=Code::input)refs_[i]=storage_[l.slot[i]].get_mpz_t();
        }
        if(l.decode_gmp){
            auto small=[](const auto& n){return n.code==Code::constant&&n.fits&&n.small>=std::numeric_limits<long>::min()&&n.small<=std::numeric_limits<long>::max();};
            gmp_tape_.reserve(l.program.arithmetic);
            for(std::size_t i=0;i<refs_.size();++i){
                const auto& n=l.program.nodes[i];
                if(n.code==Code::input){bindings_.push_back({i,n.a});continue;}
                if(n.code==Code::constant)continue;
                auto dst=storage_[l.slot[i]].get_mpz_t();
                if(n.code==Code::add)gmp_tape_.push_back({GmpCode::add,dst,&refs_[n.a],&refs_[n.b],0});
                else if(small(l.program.nodes[n.a]))gmp_tape_.push_back({GmpCode::mul_small,dst,&refs_[n.b],nullptr,static_cast<long>(l.program.nodes[n.a].small)});
                else if(small(l.program.nodes[n.b]))gmp_tape_.push_back({GmpCode::mul_small,dst,&refs_[n.a],nullptr,static_cast<long>(l.program.nodes[n.b].small)});
                else gmp_tape_.push_back({GmpCode::mul,dst,&refs_[n.a],&refs_[n.b],0});
            }
        }
    }
    // Self-referential tape must never be copied or relocated.
    Workspace(const Workspace&)=delete;
    Workspace& operator=(const Workspace&)=delete;
    Workspace(Workspace&&)=delete;
    Workspace& operator=(Workspace&&)=delete;
    bool native(const std::vector<Q>& row){
#if defined(__SIZEOF_INT128__)
        for(const auto& n:layout_.tape){
            if(n.code==Code::input){I v;if(!dag96::read64(dag102::Workspace::symbol(row,n.a),v))return false;native_[n.dst]=v;}
            else if(n.code==Code::constant){if(!n.fits)return false;native_[n.dst]=n.small;}
            else{
                // Capture both source values before overwriting an alias.
                // On overflow abandon this row; GMP restarts from inputs.
                const auto a=native_[n.a],b=native_[n.b];dag102::W value;
                const bool overflow=n.code==Code::add?__builtin_add_overflow(a,b,&value):__builtin_mul_overflow(a,b,&value);
                if(overflow)return false;
                native_[n.dst]=value;
            }
        }
        return true;
#else
        (void)row;return false;
#endif
    }
    void gmp(const std::vector<Q>& row){
        if(layout_.decode_gmp){
            for(const auto& b:bindings_)refs_[b.node]=dag102::Workspace::symbol(row,b.symbol);
            for(const auto& s:gmp_tape_){
                switch(s.code){
                    case GmpCode::add:mpz_add(s.dst,*s.a,*s.b);break;
                    case GmpCode::mul:mpz_mul(s.dst,*s.a,*s.b);break;
                    case GmpCode::mul_small:mpz_mul_si(s.dst,*s.a,s.small);break;
                }
            }
            return;
        }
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
    Q output(std::size_t index,bool used_native,std::size_t* reduced=nullptr)const{
        auto [n,d]=layout_.program.outputs[index];Q q;
#if defined(__SIZEOF_INT128__)
        if(used_native){
            auto [nn,dd]=layout_.native_outputs[index];
            const auto a=native_[nn],b=native_[dd];
            if(layout_.reduce_native&&reduce_word_fraction(q.get_mpq_t(),a,b)){
                if(reduced)++*reduced;return q;
            }
            dag102::set_w(mpq_numref(q.get_mpq_t()),a);dag102::set_w(mpq_denref(q.get_mpq_t()),b);
        }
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
        inputs_.clear();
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
    static std::shared_ptr<const Plan> compile(const Builder& b,const std::vector<Id>& out,dag96::Limits limits={},bool reuse=true,bool compact=true,bool decode=true,bool reduce=true){
        auto base=dag96::Plan::compile(b,out,limits);if(!base)return {};
        std::shared_ptr<Plan> p(new Plan);
        try{
            p->integral_=Layout(Program::compile(base->formulas(),true),reuse,compact,decode,reduce);
            p->fraction_=Layout(Program::compile(base->formulas(),false),reuse,compact,decode,reduce);
        }catch(const std::length_error&){return {};}
        p->inputs_=base->inputs();p->map_=base->output_map();
        p->last_.resize(base->formulas().size());
        for(std::size_t i=0;i<p->map_.size();++i)p->last_[p->map_[i]]=i;
        return p;
    }
    const auto& inputs()const noexcept{return inputs_;}
    Stats stats()const noexcept{return {integral_.program.arithmetic,fraction_.program.arithmetic,integral_.slots,fraction_.slots,0,0,0,integral_.aliases,fraction_.aliases,integral_.native_slots,fraction_.native_slots};}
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
            if(plan_->map_.size()==1)out.push_back(w.output(plan_->map_[0],native,&s.native_reduced));
            else{
                for(std::size_t i=0;i<plan_->last_.size();++i)unique[i]=w.output(i,native,&s.native_reduced);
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
    r.push_back({"v160/native_word_rational",[p](){auto s=std::make_shared<Session>(p);return [s](const Rows& rows){return s->evaluate(rows);};}});
}
}
