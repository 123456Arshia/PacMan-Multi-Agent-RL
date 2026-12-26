// Replays the DAgger collection from the saved round models and checks the overlap between the
// collected states and the held-out novel states. Scratch tool, not part of the repository.
#include "rl/imit_diag.hpp"
#include "rl/oracle_imit.hpp"
#include "rl/trainer.hpp"
#include "exact/opponents.hpp"
#include <array>
#include <cstdio>
#include <set>
#include <string>
#include <vector>
using namespace pm;
static std::array<int,3> pkey(int p,int a,int b){ if(a>b) std::swap(a,b); return {p,a,b}; }
int main(int argc,char**argv){
    if(argc<8){ std::fprintf(stderr,"usage: replay ROOT TRAIN_SET DATA TABLES MODELDIR ROUNDS STARTS\n"); return 2; }
    const std::string root=argv[1], set=argv[2], data=argv[3], tables=argv[4], mdir=argv[5];
    setvbuf(stdout,nullptr,_IOLBF,0); const int rounds=std::atoi(argv[6]), starts=std::atoi(argv[7]); const int H=100; const uint64_t seed=0;
    const EvaderSet lab=parse_evader_set("p5");
    const std::vector<ImitMapData> train=load_imit_maps(set,data,"p5",H,root);
    const std::vector<ValSetLine> lines=load_val_set(resolve_path(set,root),root);
    const size_t N=train.size();
    std::vector<std::shared_ptr<const ForcedTable>> W(N); std::vector<std::unique_ptr<SimTable>> T(N);
    std::vector<std::unique_ptr<PacmanPolicy>> P(N); std::vector<std::set<std::array<int,3>>> excl(N), dag(N), dagord(N);
    int bench_total=0, bench100_in_dag=0;
    std::vector<std::vector<State>> bench(N);
    for(size_t i=0;i<N;i++){ const Maze&m=train[i].maze;
        W[i]=load_or_build_forced_table(m,forced_table_golden_path(root+"/configs",m),false,4);
        T[i]=std::make_unique<SimTable>(load_or_build_sim_table(m,lab,tables,W[i].get(),4));
        P[i]=make_pacman("P5",m,W[i]);
        StartSet ss=StartSet::load(lines[i].starts,m); bench[i]=ss.starts;
        for(const State&s:ss.starts) excl[i].insert(pkey(s.pac,s.ghost[0],s.ghost[1])); }
    for(int r=1;r<=rounds;r++){
        ImitEvalPolicy policy(ImitModel::load(mdir+"/round_"+std::to_string(r-1)+".pt",H,1),"replay","-");
        long long forced=0; int cap=0, ep=0;
        for(size_t i=0;i<N;i++){ const Maze&m=train[i].maze;
            for(int j=0;j<starts;j++){ const uint64_t id=(uint64_t)r*1000000ULL+(uint64_t)j;
                Stream ss(stream_key("imitdiag-dagger-start-"+m.name(),seed,id)); State s;
                do { s=sample_start(m,2,ss); } while(excl[i].count(pkey(s.pac,s.ghost[0],s.ghost[1]))||T[i]->at(s)==SimTable::kNotForced);
                s.t=0; Stream env(stream_key("imitdiag-dagger-env-"+m.name(),seed,id)); ep++;
                while(true){ const int pa=P[i]->act(m,s,env); int ga[2]; policy.act(m,s,0.0,env,ga,nullptr);
                    if(T[i]->at(s)!=SimTable::kNotForced){ forced++; dag[i].insert(pkey(s.pac,s.ghost[0],s.ghost[1])); dagord[i].insert({s.pac,s.ghost[0],s.ghost[1]}); }
                    const StepResult sr=step(m,s,pa,ga,H); s=sr.next; if(sr.done){ cap+=sr.captured; break; } } } }
        std::printf("round %d: new_states %lld collect_catch %.6f\n",r,forced,(double)cap/ep);
    }
    // overlap
    for(size_t i=0;i<N;i++){ int k=0; for(const State&s:bench[i]){ if(k++>=100) break; bench_total++; if(dag[i].count(pkey(s.pac,s.ghost[0],s.ghost[1]))) bench100_in_dag++; } }
    std::printf("first-100 benchmark starts in DAgger data: %d of %d\n",bench100_in_dag,bench_total);
    struct Ref{ size_t map; const OracleSample*o; bool in, inord; };
    std::vector<Ref> ho;
    for(int kind=0;kind<2;kind++){ long long n=0,nin=0,ninord=0; std::set<std::pair<size_t,std::array<int,3>>> dist, distin;
        for(size_t i=0;i<N;i++) for(const OracleSample&o:train[i].data.samples) if(o.heldout==kHeldout && o.kind==kind){
            const bool in=dag[i].count(pkey(o.p,o.g0,o.g1)), inord=dagord[i].count({o.p,o.g0,o.g1});
            n++; nin+=in; ninord+=inord; dist.insert({i,pkey(o.p,o.g0,o.g1)}); if(in) distin.insert({i,pkey(o.p,o.g0,o.g1)});
            ho.push_back(Ref{i,&o,in,inord}); }
        std::printf("held-out novel kind %d: states %lld, in DAgger (unordered ghosts) %lld, in DAgger (exact order) %lld; distinct positions %zu, of them in DAgger %zu\n",kind,n,nin,ninord,dist.size(),distin.size()); }
    for(int r: {0,rounds}){
        std::unique_ptr<ImitModel> model=ImitModel::load(mdir+"/round_"+std::to_string(r)+".pt",H,1);
        const ImitModelConfig mc=model->config(); torch::NoGradGuard ng;
        long long n[2][2]={{0,0},{0,0}}, v[2][2]={{0,0},{0,0}}; // [kind][in]
        for(size_t from=0;from<ho.size();from+=1024){ const size_t cnt=std::min<size_t>(1024,ho.size()-from); std::vector<ImitItem> items;
            for(size_t b=0;b<cnt;b++){ const OracleSample&o=*ho[from+b].o; State s; s.k=2; s.pac=o.p; s.ghost[0]=o.g0; s.ghost[1]=o.g1; s.t=o.t; items.push_back(ImitItem{&train[ho[from+b].map].maze,s}); }
            const ObsBatch ob=encode_items(items.data(),(int64_t)cnt,H,mc.obs_dist_plane,mc.obs_egocentric,1);
            const std::vector<int> g=model->greedy(ob,(int64_t)cnt);
            for(size_t b=0;b<cnt;b++){ const Ref&x=ho[from+b]; n[x.o->kind][x.in]++; v[x.o->kind][x.in]+=(x.o->optimal>>g[b])&1; } }
        const long long nn=n[0][0]+n[0][1]+n[1][0]+n[1][1], vv=v[0][0]+v[0][1]+v[1][0]+v[1][1];
        std::printf("round %d held-out novel: pooled all %lld/%lld = %.6f | never collected %lld/%lld = %.6f | collected %lld/%lld\n",r,vv,nn,(double)vv/nn,
            v[0][0]+v[1][0],n[0][0]+n[1][0],(double)(v[0][0]+v[1][0])/(n[0][0]+n[1][0]),v[0][1]+v[1][1],n[0][1]+n[1][1]);
        std::printf("   on-trajectory never collected %lld/%lld = %.6f, collected %lld/%lld ; uniform never collected %lld/%lld = %.6f, collected %lld/%lld\n",
            v[0][0],n[0][0],(double)v[0][0]/n[0][0],v[0][1],n[0][1],v[1][0],n[1][0],(double)v[1][0]/n[1][0],v[1][1],n[1][1]);
    }
    return 0;
}
