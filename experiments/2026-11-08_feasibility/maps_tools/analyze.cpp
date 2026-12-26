// wf2 map analysis: exact pursuit-evasion game solving (1 and 2 ghosts) + scripted-baseline Monte Carlo.
// Build: g++ -std=c++20 -O2 -march=native -fopenmp analyze.cpp -o analyze
// Run:   ./analyze <map.txt> [episodes]
// Rules (DESIGN.md section 4 subset): simultaneous moves; ghosts must move (4-neighbour, walls masked);
// Pac-Man may move or STAY; capture if a ghost ends on Pac-Man's cell, or a ghost and Pac-Man swap cells.
// Parsing: first 20 lines; free = '0','p','G','4'; vendored.txt ghosts = (7,12),(7,13),(7,15),(7,16).
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
static const int H = 20, W = 29;
int n;
vector<pair<int,int>> cells;
vector<vector<int>> adj;   // ghost moves
vector<vector<int>> padj;  // Pac-Man moves incl. STAY (stay last)
vector<vector<int>> D;
int pstart; vector<int> gstart;

void load(const string& path) {
    ifstream f(path); vector<string> g; string s;
    while ((int)g.size() < H && getline(f, s)) g.push_back(s);
    map<pair<int,int>,int> idx;
    for (int r = 0; r < H; r++) for (int c = 0; c < W; c++) {
        char ch = g[r][c];
        if (ch=='0'||ch=='p'||ch=='G'||ch=='4') { idx[{r,c}] = cells.size(); cells.push_back({r,c}); }
    }
    n = cells.size(); adj.assign(n, {}); padj.assign(n, {});
    int dr[4]={-1,1,0,0}, dc[4]={0,0,-1,1};
    for (int i = 0; i < n; i++) { for (int k=0;k<4;k++){ auto it=idx.find({cells[i].first+dr[k],cells[i].second+dc[k]}); if(it!=idx.end()) adj[i].push_back(it->second);} padj[i]=adj[i]; padj[i].push_back(i); }
    bool vend = path.size()>=12 && path.substr(path.size()-12)=="vendored.txt";
    for (int r=0;r<H;r++) for(int c=0;c<W;c++){ if(g[r][c]=='p') pstart=idx[{r,c}]; if(!vend && g[r][c]=='G') gstart.push_back(idx[{r,c}]); }
    if (vend) for (auto rc : vector<pair<int,int>>{{7,12},{7,13},{7,15},{7,16}}) gstart.push_back(idx.at(rc));
    D.assign(n, vector<int>(n, -1));
    for (int s=0;s<n;s++){ deque<int> q{s}; D[s][s]=0; while(!q.empty()){int u=q.front();q.pop_front(); for(int v:adj[u]) if(D[s][v]<0){D[s][v]=D[s][u]+1;q.push_back(v);} } }
}

inline bool cap(int p, int pn, int g, int gn) { return pn == gn || (pn == g && gn == p); }

// ---------------- exact solver, 1 ghost ----------------
void solve1() {
    vector<int> win(n*n, 0); // step at which ghost guarantees capture (0 = no)
    int k = 0; bool ch = true;
    while (ch) { k++; ch = false; vector<int> nw = win;
        for (int p=0;p<n;p++) for (int g=0;g<n;g++) { if (p==g || win[p*n+g]) continue;
            for (int gn : adj[g]) { bool ok = true;
                for (int pn : padj[p]) { if (cap(p,pn,g,gn)) continue; int w = win[pn*n+gn]; if (!w) { ok=false; break; } }
                if (ok) { nw[p*n+g] = k; ch = true; break; } }
        }
        win.swap(nw);
    }
    vector<char> safe(n*n, 0); for (int p=0;p<n;p++) for(int g=0;g<n;g++) safe[p*n+g] = p!=g;
    ch = true; while (ch) { ch=false;
        for (int p=0;p<n;p++) for (int g=0;g<n;g++) { if(!safe[p*n+g]) continue; bool any=false;
            for (int pn : padj[p]) { bool ok=true; for (int gn: adj[g]) { if (cap(p,pn,g,gn) || !safe[pn*n+gn]) { ok=false; break; } } if (ok){any=true;break;} }
            if (!any) { safe[p*n+g]=0; ch=true; } } }
    long tot=0, gw=0, es=0, tot8=0, gw8=0, es8=0; long sumk=0; int maxk=0;
    for (int p=0;p<n;p++) for (int g=0;g<n;g++) { if(p==g) continue; tot++; int w=win[p*n+g]; if(w){gw++; sumk+=w; maxk=max(maxk,w);} if(safe[p*n+g]) es++;
        if (D[p][g]>=8){ tot8++; if(w) gw8++; if(safe[p*n+g]) es8++; } }
    printf("SOLVE1 ordered_starts=%ld ghost_forced_capture=%ld evader_sure_safe=%ld neither=%ld | dist>=8: starts=%ld ghost_forced=%ld evader_safe=%ld | forced_capture_steps mean=%.2f max=%d\n",
        tot, gw, es, tot-gw-es, tot8, gw8, es8, gw? (double)sumk/gw : 0.0, maxk);
    for (int i=0;i<4;i++){ int w=win[pstart*n+gstart[i]]; printf("SOLVE1 default p vs G%d: forced_capture_steps=%d evader_safe=%d\n", i, w, (int)safe[pstart*n+gstart[i]]); }
}

// ---------------- exact solver, 2 ghosts (unordered ghost pair, g1<=g2) ----------------
void solve2() {
    size_t N = (size_t)n*n*n;
    vector<uint16_t> win(N, 0);
    auto id = [&](int p,int a,int b)->size_t{ if(a>b) swap(a,b); return ((size_t)p*n+a)*n+b; };
    int k = 0; long changed = 1;
    while (changed) { k++; changed = 0;
        #pragma omp parallel for schedule(dynamic,1) reduction(+:changed)
        for (int p=0;p<n;p++) for (int a=0;a<n;a++) for (int b=a;b<n;b++) {
            if (p==a||p==b) continue; size_t s=((size_t)p*n+a)*n+b; if (win[s]) continue;
            bool found=false;
            for (int an : adj[a]) { for (int bn : adj[b]) { bool ok=true;
                for (int pn : padj[p]) { if (cap(p,pn,a,an)||cap(p,pn,b,bn)) continue; uint16_t w = win[id(pn,an,bn)]; if (!w || w>=k) { ok=false; break; } }
                if (ok) { found=true; break; } } if (found) break; }
            if (found) { win[s]=k; changed++; }
        }
    }
    // evader sure-safe (greatest fixed point)
    vector<char> safe(N, 0);
    for (int p=0;p<n;p++) for (int a=0;a<n;a++) for (int b=a;b<n;b++) safe[((size_t)p*n+a)*n+b] = (p!=a && p!=b);
    long ch=1; while (ch) { ch=0;
        #pragma omp parallel for schedule(dynamic,1) reduction(+:ch)
        for (int p=0;p<n;p++) for (int a=0;a<n;a++) for (int b=a;b<n;b++) { size_t s=((size_t)p*n+a)*n+b; if(!safe[s]) continue; bool any=false;
            for (int pn : padj[p]) { bool ok=true; for (int an: adj[a]) { for (int bn: adj[b]) { if (cap(p,pn,a,an)||cap(p,pn,b,bn)||!safe[id(pn,an,bn)]) { ok=false; break; } } if(!ok) break; } if(ok){any=true;break;} }
            if(!any){ safe[s]=0; ch++; } } }
    // statistics over ordered, distinct-ghost starts with p not on a ghost; and the "random start" subset (each ghost at BFS dist >= 8 from p)
    long tot=0,gw=0,es=0,tot8=0,gw8=0,es8=0; double sumk=0; int maxk=0;
    for (int p=0;p<n;p++) for (int a=0;a<n;a++) for (int b=0;b<n;b++) { if(a==b||p==a||p==b) continue; size_t s=id(p,a,b); int w=win[s];
        tot++; if(w){gw++; sumk+=w; maxk=max(maxk,w);} if(safe[s]) es++;
        if (D[p][a]>=8 && D[p][b]>=8) { tot8++; if(w) gw8++; if(safe[s]) es8++; } }
    printf("SOLVE2 sweeps=%d ordered_starts=%ld ghost_forced_capture=%ld (%.4f) evader_sure_safe=%ld (%.4f) neither=%ld | both ghosts dist>=8: starts=%ld ghost_forced=%ld (%.4f) evader_safe=%ld (%.4f) | forced_steps mean=%.2f max=%d\n",
        k, tot, gw, (double)gw/tot, es, (double)es/tot, tot-gw-es, tot8, gw8, (double)gw8/tot8, es8, (double)es8/tot8, gw? sumk/gw:0.0, maxk);
    for (int i=0;i<4;i++) for (int j=i+1;j<4;j++) { size_t s=id(pstart,gstart[i],gstart[j]); printf("SOLVE2 default p vs G%d,G%d: forced_capture_steps=%d evader_safe=%d\n", i,j,(int)win[s],(int)safe[s]); }
}

// ---------------- scripted Monte Carlo ----------------
enum GPol { GREEDY_BFS, GREEDY_MANH, GRANDOM };
enum PPol { STATIONARY, PRANDOM, FLEE };
struct Res { int caps=0, eps=0; vector<int> steps; long bunch=0, gsteps=0; };

Res run(int K, GPol gp, PPol pp, bool fixed, int episodes, uint64_t seed0) {
    Res R; const int HOR = 500;
    for (int e=0;e<episodes;e++) {
        mt19937_64 rng(seed0*1000003ULL + e);
        auto ri=[&](int m){ return (int)(rng()%m); };
        int p; vector<int> g(K);
        if (fixed) { p=pstart; for(int i=0;i<K;i++) g[i]=gstart[i]; }
        else { while (true) { p=ri(n); bool ok=true; for(int i=0;i<K && ok;i++){ int tries=0; do { g[i]=ri(n); tries++; } while ((D[p][g[i]]<8 || count(g.begin(), g.begin()+i, g[i])) && tries<10000); if(tries>=10000) ok=false; } if(ok) break; } }
        int t=0; bool c=false;
        for (; t<HOR && !c; t++) {
            // Pac-Man
            int pn;
            if (pp==STATIONARY) pn=p;
            else if (pp==PRANDOM) pn=padj[p][ri(padj[p].size())];
            else { int best=-1; vector<int> cand; for(int x:padj[p]){ int dm=INT_MAX; for(int gi:g) dm=min(dm,D[x][gi]); if(dm>best){best=dm;cand={x};} else if(dm==best) cand.push_back(x);} pn=cand[ri(cand.size())]; }
            vector<int> gn(K);
            for (int i=0;i<K;i++) {
                if (gp==GRANDOM) { gn[i]=adj[g[i]][ri(adj[g[i]].size())]; continue; }
                int best=INT_MAX; vector<int> cand;
                for (int x:adj[g[i]]) { int d = gp==GREEDY_BFS ? D[x][p] : abs(cells[x].first-cells[p].first)+abs(cells[x].second-cells[p].second);
                    if(d<best){best=d;cand={x};} else if(d==best) cand.push_back(x); }
                gn[i]=cand[ri(cand.size())];
            }
            for (int i=0;i<K;i++) if (cap(p,pn,g[i],gn[i])) c=true;
            p=pn; g=gn;
            if (K>=2) { R.gsteps++; set<int> u(g.begin(),g.end()); if ((int)u.size()<K) R.bunch++; }
        }
        R.eps++; if (c) { R.caps++; R.steps.push_back(t); }
    }
    return R;
}

int main(int argc, char** argv) {
    load(argv[1]); int EP = argc>2? atoi(argv[2]) : 1000;
    printf("MAP %s n=%d\n", argv[1], n);
    auto t0 = chrono::steady_clock::now();
    solve1();
    if (argc<=3 || string(argv[3])!="no2") solve2();
    printf("SOLVE_TIME %.1fs\n", chrono::duration<double>(chrono::steady_clock::now()-t0).count());
    const char* gname[]={"greedyBFS","greedyManhattan","random"}; const char* pname[]={"stationary","random","flee"};
    struct Cfg{int K; GPol g; PPol p;};
    vector<Cfg> cfgs={{1,GREEDY_BFS,STATIONARY},{1,GREEDY_MANH,STATIONARY},{1,GREEDY_BFS,PRANDOM},{1,GREEDY_MANH,PRANDOM},{1,GREEDY_BFS,FLEE},
                      {2,GREEDY_BFS,FLEE},{2,GREEDY_MANH,FLEE},{3,GREEDY_BFS,FLEE},{4,GREEDY_BFS,FLEE},{4,GRANDOM,PRANDOM}};
    for (auto& cf: cfgs) for (int fx=1; fx>=0; fx--) {
        Res R = run(cf.K, cf.g, cf.p, fx, EP, 7);
        sort(R.steps.begin(), R.steps.end());
        int med = R.steps.empty()? -1 : R.steps[R.steps.size()/2];
        printf("SIM K=%d ghosts=%s pac=%s start=%s eps=%d capture_rate=%.3f median_steps=%d bunching=%.3f\n", cf.K, gname[cf.g], pname[cf.p], fx?"default":"random_d8", R.eps, (double)R.caps/R.eps, med, R.gsteps? (double)R.bunch/R.gsteps : 0.0);
    }
}
