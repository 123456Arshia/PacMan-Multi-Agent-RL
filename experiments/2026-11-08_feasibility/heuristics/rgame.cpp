// R-game: forced-capture analysis vs adversarial Pac-Man for k=1 and k=2 ghosts, two information orders.
//  order a: ghosts commit first, Pac-Man sees their joint move (exists g-move, forall pac option)
//  order b: Pac-Man commits first, ghosts see it               (forall pac option, exists g-move)
// win[s] = minimal number of joint steps in which ghosts can force capture (0 = cannot force).
// Build: g++ -std=c++20 -O2 -march=native -fopenmp rgame.cpp -o rgame ; ./rgame out.csv
#define main sim_main
#include "sim.cpp"
#undef main

struct Stat { long starts = 0, forced = 0, forced500 = 0, forced200 = 0; double sumt = 0; int maxt = 0; int deft = -1; };

template <class F> void accum(Stat& st, const Map& M, F get, int k) {
    // all valid R starts: every ghost at BFS distance >= 8 from Pac-Man (ordered ghost tuples)
    int n = M.n;
    if (k == 1) { for (int p = 0; p < n; p++) for (int g = 0; g < n; g++) if (M.d(p, g) >= 8) { int w = get(p, g, -1); st.starts++; if (w) { st.forced++; st.sumt += w; st.maxt = max(st.maxt, w); if (w <= 500) st.forced500++; if (w <= 200) st.forced200++; } } }
    else { for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) if (M.d(p, a) >= 8) for (int b = 0; b < n; b++) if (M.d(p, b) >= 8) { int w = get(p, a, b); st.starts++; if (w) { st.forced++; st.sumt += w; st.maxt = max(st.maxt, w); if (w <= 500) st.forced500++; if (w <= 200) st.forced200++; } } }
}

int main(int argc, char** argv) {
    auto maps = load_all();
    FILE* f = fopen(argv[1], "w");
    fprintf(f, "map,k,order,valid_starts,frac_forced,frac_forced_le500,frac_forced_le200,mean_forced_T,max_forced_T,default_forced_T,sweeps,seconds\n");
    for (auto& M : maps) {
        int n = M.n;
        for (int order = 0; order < 2; order++) {
            // ---- k = 1
            {
                auto T0 = chrono::steady_clock::now();
                vector<uint16_t> win((size_t)n * n, 0); int t = 0; long ch = 1;
                while (ch) { t++; ch = 0; vector<uint16_t> nw = win;
                    for (int p = 0; p < n; p++) for (int g = 0; g < n; g++) { if (p == g || win[(size_t)p * n + g]) continue;
                        auto ok_pair = [&](int o, int gm) { if (capt(p, o, g, gm)) return true; uint16_t w = win[(size_t)o * n + gm]; return w != 0; };
                        bool good;
                        if (order == 0) { good = false; for (int gm : M.gl[g]) { bool all = true; for (int o : M.po[p]) if (!ok_pair(o, gm)) { all = false; break; } if (all) { good = true; break; } } }
                        else { good = true; for (int o : M.po[p]) { bool any = false; for (int gm : M.gl[g]) if (ok_pair(o, gm)) { any = true; break; } if (!any) { good = false; break; } } }
                        if (good) { nw[(size_t)p * n + g] = t; ch++; } }
                    win.swap(nw); }
                Stat st; accum(st, M, [&](int p, int g, int) { return (int)win[(size_t)p * n + g]; }, 1);
                st.deft = win[(size_t)M.pstart * n + M.gstart[0]];
                fprintf(f, "%s,1,%c,%ld,%.6f,%.6f,%.6f,%.2f,%d,%d,%d,%.1f\n", M.name.c_str(), order ? 'b' : 'a', st.starts, (double)st.forced / st.starts, (double)st.forced500 / st.starts, (double)st.forced200 / st.starts,
                    st.forced ? st.sumt / st.forced : 0.0, st.maxt, st.deft, t - 1, chrono::duration<double>(chrono::steady_clock::now() - T0).count()); fflush(f);
            }
            // ---- k = 2 (unordered ghost pair a<=b)
            {
                auto T0 = chrono::steady_clock::now();
                auto id = [n](int p, int a, int b) -> size_t { if (a > b) swap(a, b); return ((size_t)p * n + a) * n + b; };
                size_t N = (size_t)n * n * n; vector<uint16_t> win(N, 0); int t = 0; long ch = 1;
                while (ch) { t++; ch = 0;
                    #pragma omp parallel for schedule(dynamic, 1) reduction(+ : ch)
                    for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) for (int b = a; b < n; b++) {
                        if (p == a || p == b) continue; size_t s = ((size_t)p * n + a) * n + b; if (win[s]) continue;
                        auto okj = [&](int o, int an, int bn) { if (capt(p, o, a, an) || capt(p, o, b, bn)) return true; uint16_t w = win[id(o, an, bn)]; return w != 0 && w < t; };
                        bool good;
                        if (order == 0) { good = false; for (int an : M.gl[a]) { for (int bn : M.gl[b]) { bool all = true; for (int o : M.po[p]) if (!okj(o, an, bn)) { all = false; break; } if (all) { good = true; break; } } if (good) break; } }
                        else { good = true; for (int o : M.po[p]) { bool any = false; for (int an : M.gl[a]) { for (int bn : M.gl[b]) if (okj(o, an, bn)) { any = true; break; } if (any) break; } if (!any) { good = false; break; } } }
                        if (good) { win[s] = t; ch++; } }
                }
                Stat st; accum(st, M, [&](int p, int a, int b) { return (int)win[id(p, a, b)]; }, 2);
                st.deft = win[id(M.pstart, M.gstart[0], M.gstart[1])];
                fprintf(f, "%s,2,%c,%ld,%.6f,%.6f,%.6f,%.2f,%d,%d,%d,%.1f\n", M.name.c_str(), order ? 'b' : 'a', st.starts, (double)st.forced / st.starts, (double)st.forced500 / st.starts, (double)st.forced200 / st.starts,
                    st.forced ? st.sumt / st.forced : 0.0, st.maxt, st.deft, t - 1, chrono::duration<double>(chrono::steady_clock::now() - T0).count()); fflush(f);
                fprintf(stderr, "%s k=2 order %c done\n", M.name.c_str(), order ? 'b' : 'a');
            }
        }
    }
    fclose(f);
}
