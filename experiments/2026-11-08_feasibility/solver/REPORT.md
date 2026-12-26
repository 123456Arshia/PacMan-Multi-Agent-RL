# wf2 exact solver: R-game (forced capture) and R-opt(P) (optimal ghosts vs known Pac-Man)

All numbers below were computed by the code in this directory, on this machine (4 vCPU, OpenMP 4 threads).
Nothing here is estimated unless marked. Scratch dir:
`/tmp/claude-0/-home-user-Dqn/dd0e8b6f-c812-5319-8593-aca13ddb7306/scratchpad/wf2_solver`

| file | role |
|---|---|
| `solver.cpp` / `solver` | C++20 exact solver (`g++ -std=c++20 -O2 -march=native -fopenmp solver.cpp -o solver`) |
| `run_all.sh` | the exact pipeline that produced `final/*` |
| `final/<map>.game_m1.out` | R-game k=1,2 (`GAME`, `GAMECDF` lines), R-opt k=1 (`MDP`, `CURVE`), P4 self-check (`CHECKP4`), sampled-start fingerprint (`SAMPLES`) |
| `final/<map>.m2.out` | R-opt k=2, H=200 and 500 (`MDP`) and curve (`CURVE`) |
| `final/<map>.gamed.out` | R-game k=2 restricted to pairwise-distinct cells |
| `final/timing.txt`, `final/*.err` | wall times / progress logs |
| `make_tables.py` -> `tables.md` | table generation (all tables below are pasted from `tables.md`) |
| `brute.py` | independent pure-Python brute-force reference (literal definitions) used for validation |
| `val/` | tiny validation maps, C++ dumps, `validation_log_final.txt`, `handcheck.py`, `handcheck_log.txt`, P1 fast-path cross-check |

Maps were read from `/tmp/claude-0/-home-user-Dqn/dd0e8b6f-c812-5319-8593-aca13ddb7306/scratchpad/wf2_maps/maps/*.txt`
(`vendored.txt` verified byte-identical in its first 20 lines to
`/home/user/Dqn/third_party/qt-pac-man/game_objects/map_objects/map.txt`; nothing in `/home/user/Dqn` was modified, nothing in third_party was built or run).

## 1. Model (exactly as implemented)

* **Cells / moves.** First 20 lines, 29 columns. Wall = `'1'`; for the vendored map also `'2'`, `'3'`, `'g'`. Component = 4-connected free component containing `'p'`. No wrap-around. Cell ids are reading order of component cells. Ghost moves: legal up/down/left/right (must move). Pac-Man options: STAY + legal moves.
* **Starts.** Pac-Man on `'p'`; ghosts: vendored (7,12),(7,13),(7,15),(7,16); designed maps the `'G'` cells in reading order. k=1 uses the first, k=2 the first two.
* **State** s = (p, g1[, g2]); ghosts may share a cell; s is *captured* if p equals some g_i (not a game state).
* **Capture** after simultaneous move (p→p', g_i→a_i): some a_i = p', or some (a_i = p and g_i = p') (swap).
* **R-game, order (a) ghosts commit first:** W_1 = {s : ∃ joint ghost move a, ∀ Pac-Man option p': capture}; W_{t+1} = {s : ∃a ∀p': capture or (p',a) ∈ W_t}.
  **Order (b) Pac-Man commits first:** ∀p' ∃a: capture or (p',a) ∈ W_t. Forced capture time T(s) = least t with s ∈ W_t (= min over ghost strategies of max over Pac-Man strategies of the capture step). Iterated to the fixpoint (no horizon cap). Pure (deterministic) strategies; with the commit order fixed the game is turn-based, hence determined.
* **R-opt(P):** finite-horizon MDP with the Pac-Man policy P known. Implemented on the survival probability
  E_t(s) = min_a (1/c(s)) Σ_{p' ∈ A_P(s)} [no capture]·E_{t-1}(p',a), E_0 = 1, where A_P(s) is P's arg-max option set (|A_P(s)| = c(s); P is uniform over it). V_H(s) = P(capture within H) = 1 − E_H(s). The maximiser is the optimal (time-dependent) joint ghost policy; it knows P and observes the state only (not Pac-Man's realised move). Double precision; survival form keeps full relative precision when V is within 1e-300 of 1.
* **Policies.** P1: uniform over STAY + legal moves. P3: arg-max over STAY+moves of min_i BFS(option, g_i) (current ghost cells), ties uniform. P4: literal definition; implemented through the identity "a reply of ghost i captures option o iff BFS(o,g_i) ≤ 1" and "min over ghost i's moves a of BFS(o,a) = BFS(o,g_i) − 1 for o ≠ g_i"; the implementation was checked against a literal enumeration of all joint replies on every map (`CHECKP4 ... mismatches=0`, 28M (state,k) pairs on arena). Consequence (exact): **P4 differs from P3 only in states where every Pac-Man option is within BFS distance 1 of some ghost** (then P4 is uniform over all options, P3 still prefers distance-1 options over distance-0).
* **Protocol R.** Episode i: `std::mt19937_64` seeded with i; uniform integer in [0,n) by rejection (draw x until x < 2^64 − (2^64 mod n), return x mod n); draw Pac-Man then ghosts 1..k; if any ghost has BFS distance < 8 the WHOLE tuple is redrawn. Hence the start law is uniform over valid ordered tuples, and I also report the **exact expectation over that law ("exact-R")**, which is RNG-independent. The 500-sample means depend on this RNG choice (another implementation with another RNG will draw other starts); fingerprints are in the `SAMPLES` lines (e.g. vendored seed 0, k=2: Pac-Man (2,27), ghosts (5,11),(7,8)).
* **Symmetry / storage.** k=2 game: full n³ uint16 table, only canonical states (g1 ≤ g2) evaluated, both orientations written; retrograde with candidate sets (only predecessors of states won at level t−1 are re-examined at level t). k=2 MDP: triangular storage of the unordered ghost pair (n·n(n+1)/2 doubles, 395 MB per buffer on arena). P1 fast path: per Pac-Man cell, S(a,b) = Σ_{p'} E(p',a,b) is formed once (non-swap captures are stored zeros); joint moves where a ghost enters p are summed directly (no subtraction, so no cancellation). Fast path was cross-checked bit-for-bit against the generic path on loops_a H≤200 (`val/xcheck_*.txt`, identical output).
* **Exact early stop.** If E_t equals E_{t−1} bit-for-bit for every state, the deterministic Bellman operator keeps it fixed, so all larger horizons equal E_t ("fixpoint at t" in the tables). Used only when that happens; otherwise all 500 steps were run.

## 2. Validation

1. **Independent brute force (`brute.py`, pure Python, literal definitions, generic over joint moves)** vs C++ on four tiny maps (`val/corridor.txt` 7-cell corridor, `val/ring.txt` 8-cycle, `val/mixed.txt` 18 cells, `val/twoloop.txt` 13 cells), k=1 and k=2, both orders, policies P0/P1/P3/P4, H ∈ {1,2,3,5,8,13,20}: **0 mismatches** in every forced-time table (16/16 comparisons), max |V_python − V_cpp| = 4.96e-13 over all policies (P0: 0; P3/P4: ≤ 3.3e-13; P1: ≤ 4.96e-13). Log: `val/validation_log_final.txt`.
2. **Closed-form hand checks (`val/handcheck.py`, log `val/handcheck_log.txt`), all agree:**
   * vs stationary Pac-Man (P0), optimal ghosts capture within H iff min_i BFS(g_i,p) ≤ H: 41,390/41,390 (state,H) pairs over the 4 maps, k=1,2.
   * 7-cell corridor, 1 ghost at x, Pac-Man at y: forced time = 6−x if y > x else x (Pac-Man runs to the far end and waits; ghost walks to it), both orders: 42/42 states. (Max 6, mean 4.333 = 182/42.)
   * On bipartite graphs with minimum degree ≥ 2 a single ghost can never force capture (Pac-Man at distance 1 steps to any other neighbour, which is at distance 2 by parity; at distance ≥ 2 it stays) and can never catch P3: ring/mixed/twoloop give 0 forced states and capture probability 0. All six real maps are grid graphs (bipartite); all except branch_a have minimum degree 2 (branch_a has 23 dead ends).
   * 8-cycle with 2 ghosts: forced from all 392 states, max 4 (also = Python).
3. **Internal consistency on the real maps.** P1 has full support, so V_H(s) = 1 exactly iff T_(a)(s) ≤ H (a ghost plan that beats every Pac-Man response is exactly an order-(a) win). Observed: the fraction of protocol starts with V exactly 1 under P1 equals the order-(a) protocol forced fraction on every map (arena 0.000368, choke 0.000512, branch k=1 0.036914, others 1.0), the P1 exact fixpoint occurs at max T_(a)+1 (vendored 77, branch_a 67, loops_a 56, loops_b 52), and on loops_a P(T_(a) ≤ 30) = 0.225582 = P1 sure-capture fraction at H=30.
4. **Cross-check with an independent implementation.** `/tmp/claude-0/-home-user-Dqn/dd0e8b6f-c812-5319-8593-aca13ddb7306/scratchpad/wf2_maps/tables.md` (written by another workflow step, read only after my numbers were produced) reports "ghost forces capture" counts over pairwise-distinct cells that equal my order-(a) distinct-cell numbers exactly: arena 204,564 (mean 63.47, max 93), vendored 23,148,840 (57.00/75), branch_a 8,614,920 (39.66/65), loops_a 2,924,064 (34.78/55), loops_b 3,374,850 (33.40/50), choke_rooms 137,154 (24.11/43); 1 ghost: branch_a 2,283, others 0; its "evader sure-safe" column equals the complement of my order-(b) results (k=1: all states; k=2: 0).

## 3. Results

### Maps

| map | family/split | cells n | Pac-Man start | default ghosts (first 2 used for k=2) |
|---|---|---|---|---|
| arena_pillars | F-debug/debug | 462 | (17,14) | (2,12)(2,13)(2,15)(2,16) |
| vendored | F-vendored/train | 286 | (18,14) | (7,12)(7,13)(7,15)(7,16) |
| branch_a | F-branch/train | 206 | (10,6) | (17,19)(18,16)(18,17)(18,18) |
| loops_a | F-loops/train | 144 | (9,1) | (1,24)(1,26)(2,27)(4,27) |
| loops_b | F-loops/validation | 151 | (14,27) | (1,3)(1,5)(3,1)(5,1) |
| choke_rooms | F-chokepoints/test-heldout | 353 | (15,4) | (3,25)(3,26)(6,25)(6,26) |

### R-game: forced capture (worst case vs adversarial Pac-Man), no horizon cap

All non-captured ordered states (Pac-Man not on a ghost cell; ghosts may share a cell). "prot" = protocol-R-valid states (every ghost at BFS distance >= 8). T = forced capture time in joint steps (min over ghost strategies, max over Pac-Man strategies).

| map | k | order | states | forced | frac forced | max T | mean T (forced) | prot frac forced | prot max T | prot mean T | default-start T | 500 sampled starts: forced / mean T / max T | cap H=500 differs? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arena_pillars | 1 | (a) ghosts first | 212982 | 0 | 0.000000 | - | - | 0.000000 | - | - | not forced | 0/500 / - / - | no |
| arena_pillars | 1 | (b) Pac-Man first | 212982 | 0 | 0.000000 | - | - | 0.000000 | - | - | not forced | 0/500 / - / - | no |
| arena_pillars | 2 | (a) ghosts first | 98184702 | 204568 | 0.002084 | 93 | 63.47 | 0.000368 | 93 | 72.89 | not forced | 0/500 / - / - | no |
| arena_pillars | 2 | (b) Pac-Man first | 98184702 | 98184702 | 1.000000 | 55 | 39.12 | 1.000000 | 55 | 40.39 | 34 | 500/500 / 39.98 / 55 | no |
| vendored | 1 | (a) ghosts first | 81510 | 0 | 0.000000 | - | - | 0.000000 | - | - | not forced | 0/500 / - / - | no |
| vendored | 1 | (b) Pac-Man first | 81510 | 0 | 0.000000 | - | - | 0.000000 | - | - | not forced | 0/500 / - / - | no |
| vendored | 2 | (a) ghosts first | 23230350 | 23230350 | 1.000000 | 76 | 57.02 | 1.000000 | 76 | 58.27 | 56 | 500/500 / 57.93 / 73 | no |
| vendored | 2 | (b) Pac-Man first | 23230350 | 23230350 | 1.000000 | 73 | 51.05 | 1.000000 | 73 | 52.20 | 46 | 500/500 / 51.84 / 70 | no |
| branch_a | 1 | (a) ghosts first | 42230 | 2283 | 0.054061 | 20 | 11.62 | 0.036914 | 20 | 14.10 | not forced | 23/500 / 14.39 / 20 | no |
| branch_a | 1 | (b) Pac-Man first | 42230 | 2283 | 0.054061 | 20 | 11.62 | 0.036914 | 20 | 14.10 | not forced | 23/500 / 14.39 / 20 | no |
| branch_a | 2 | (a) ghosts first | 8657150 | 8657150 | 1.000000 | 66 | 39.74 | 1.000000 | 66 | 41.63 | 53 | 500/500 / 41.85 / 63 | no |
| branch_a | 2 | (b) Pac-Man first | 8657150 | 8657150 | 1.000000 | 66 | 39.74 | 1.000000 | 66 | 41.63 | 53 | 500/500 / 41.85 / 63 | no |
| loops_a | 1 | (a) ghosts first | 20592 | 0 | 0.000000 | - | - | 0.000000 | - | - | not forced | 0/500 / - / - | no |
| loops_a | 1 | (b) Pac-Man first | 20592 | 0 | 0.000000 | - | - | 0.000000 | - | - | not forced | 0/500 / - / - | no |
| loops_a | 2 | (a) ghosts first | 2944656 | 2944656 | 1.000000 | 55 | 34.83 | 1.000000 | 55 | 36.38 | 52 | 500/500 / 36.29 / 54 | no |
| loops_a | 2 | (b) Pac-Man first | 2944656 | 2944656 | 1.000000 | 55 | 34.48 | 1.000000 | 55 | 36.01 | 52 | 500/500 / 35.94 / 54 | no |
| loops_b | 1 | (a) ghosts first | 22650 | 0 | 0.000000 | - | - | 0.000000 | - | - | not forced | 0/500 / - / - | no |
| loops_b | 1 | (b) Pac-Man first | 22650 | 0 | 0.000000 | - | - | 0.000000 | - | - | not forced | 0/500 / - / - | no |
| loops_b | 2 | (a) ghosts first | 3397500 | 3397500 | 1.000000 | 51 | 33.42 | 1.000000 | 51 | 34.78 | 41 | 500/500 / 34.83 / 48 | no |
| loops_b | 2 | (b) Pac-Man first | 3397500 | 3397500 | 1.000000 | 50 | 32.89 | 1.000000 | 50 | 34.23 | 41 | 500/500 / 34.24 / 47 | no |
| choke_rooms | 1 | (a) ghosts first | 124256 | 0 | 0.000000 | - | - | 0.000000 | - | - | not forced | 0/500 / - / - | no |
| choke_rooms | 1 | (b) Pac-Man first | 124256 | 0 | 0.000000 | - | - | 0.000000 | - | - | not forced | 0/500 / - / - | no |
| choke_rooms | 2 | (a) ghosts first | 43738112 | 137178 | 0.003136 | 43 | 24.10 | 0.000512 | 43 | 32.05 | not forced | 0/500 / - / - | no |
| choke_rooms | 2 | (b) Pac-Man first | 43738112 | 43738112 | 1.000000 | 60 | 40.76 | 1.000000 | 60 | 42.90 | 54 | 500/500 / 42.65 / 59 | no |

### R-game: CDF of forced capture time over protocol-valid starts, k=2 (fraction with T <= h; unforced counted as never)

| map | order | T<=20 | T<=30 | T<=40 | T<=50 | T<=60 | T<=70 | T<=80 | T<=100 |
|---|---|---|---|---|---|---|---|---|---|
| arena_pillars | a | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0001 | 0.0003 | 0.0004 |
| arena_pillars | b | 0.0041 | 0.0864 | 0.5133 | 0.9143 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| vendored | a | 0.0036 | 0.0305 | 0.0898 | 0.2026 | 0.4016 | 0.9832 | 1.0000 | 1.0000 |
| vendored | b | 0.0052 | 0.0401 | 0.1255 | 0.3858 | 0.7555 | 0.9993 | 1.0000 | 1.0000 |
| branch_a | a | 0.1051 | 0.2306 | 0.4215 | 0.6537 | 0.9706 | 1.0000 | 1.0000 | 1.0000 |
| branch_a | b | 0.1051 | 0.2306 | 0.4215 | 0.6537 | 0.9706 | 1.0000 | 1.0000 | 1.0000 |
| loops_a | a | 0.0505 | 0.2256 | 0.6389 | 0.9905 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| loops_a | b | 0.0512 | 0.2322 | 0.6667 | 0.9926 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| loops_b | a | 0.0536 | 0.2509 | 0.7604 | 0.9998 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| loops_b | b | 0.0548 | 0.2633 | 0.8046 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| choke_rooms | a | 0.0000 | 0.0002 | 0.0005 | 0.0005 | 0.0005 | 0.0005 | 0.0005 | 0.0005 |
| choke_rooms | b | 0.0379 | 0.1429 | 0.3337 | 0.7175 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### R-opt(P): optimal ghost team vs KNOWN Pac-Man policy, P(capture within H)

"1 - x" = value is 1 minus survival probability x (survival computed directly in double precision). "exact" = survival probability is exactly 0 or 1 (no rounding). samp500 = mean over the 500 protocol-R starts (seeds 0..499); exact-R = expectation over the protocol-R start distribution (uniform over all valid tuples); sure = fraction of protocol-valid starts with capture probability exactly 1.

| map | k | P | H | default start | samp500 mean | exact-R mean | min over valid starts | sure-capture frac |
|---|---|---|---|---|---|---|---|---|
| arena_pillars | 1 | P1 | 200 | 1 - 1.45e-43 | 1 - 1.70e-41 | 1 - 2.10e-41 | 1.000000 | 0.000000 |
| arena_pillars | 1 | P1 | 500 | 1 - 3.09e-114 | 1 - 3.61e-112 | 1 - 4.45e-112 | 1.000000 | 0.000000 |
| arena_pillars | 1 | P3 | 200 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| arena_pillars | 1 | P3 | 500 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| arena_pillars | 1 | P4 | 200 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| arena_pillars | 1 | P4 | 500 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| arena_pillars | 2 | P1 | 200 | 1 - 8.24e-88 | 1 - 1.79e-52 | 1 - 5.63e-52 | 1.000000 | 0.000368 |
| arena_pillars | 2 | P1 | 500 | 1 - 8.47e-233 | 1 - 1.10e-138 | 1 - 3.48e-138 | 1.000000 | 0.000368 |
| arena_pillars | 2 | P3 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| arena_pillars | 2 | P3 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| arena_pillars | 2 | P4 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| arena_pillars | 2 | P4 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| vendored | 1 | P1 | 200 | 1 - 1.58e-64 | 1 - 9.10e-61 | 1 - 5.25e-61 | 1.000000 | 0.000000 |
| vendored | 1 | P1 | 500 | 1 - 1.04e-188 | 1 - 7.00e-185 | 1 - 3.93e-185 | 1.000000 | 0.000000 |
| vendored | 1 | P3 | 200 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| vendored | 1 | P3 | 500 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| vendored | 1 | P4 | 200 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| vendored | 1 | P4 | 500 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| vendored | 2 | P1 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| vendored | 2 | P1 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| vendored | 2 | P3 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| vendored | 2 | P3 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| vendored | 2 | P4 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| vendored | 2 | P4 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| branch_a | 1 | P1 | 200 | 1 - 3.40e-45 | 1 - 5.45e-43 | 1 - 4.54e-43 | 1.000000 | 0.036914 |
| branch_a | 1 | P1 | 500 | 1 - 5.76e-174 | 1 - 3.52e-170 | 1 - 2.93e-170 | 1.000000 | 0.036914 |
| branch_a | 1 | P3 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| branch_a | 1 | P3 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| branch_a | 1 | P4 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| branch_a | 1 | P4 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| branch_a | 2 | P1 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| branch_a | 2 | P1 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| branch_a | 2 | P3 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| branch_a | 2 | P3 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| branch_a | 2 | P4 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| branch_a | 2 | P4 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_a | 1 | P1 | 200 | 1 - 1.94e-56 | 1 - 1.02e-55 | 1 - 7.02e-56 | 1.000000 | 0.000000 |
| loops_a | 1 | P1 | 500 | 1 - 9.45e-187 | 1 - 8.52e-186 | 1 - 5.58e-186 | 1.000000 | 0.000000 |
| loops_a | 1 | P3 | 200 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| loops_a | 1 | P3 | 500 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| loops_a | 1 | P4 | 200 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| loops_a | 1 | P4 | 500 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| loops_a | 2 | P1 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_a | 2 | P1 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_a | 2 | P3 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_a | 2 | P3 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_a | 2 | P4 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_a | 2 | P4 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_b | 1 | P1 | 200 | 1 - 1.85e-57 | 1 - 4.72e-58 | 1 - 4.62e-58 | 1.000000 | 0.000000 |
| loops_b | 1 | P1 | 500 | 1 - 2.11e-188 | 1 - 6.11e-189 | 1 - 6.15e-189 | 1.000000 | 0.000000 |
| loops_b | 1 | P3 | 200 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| loops_b | 1 | P3 | 500 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| loops_b | 1 | P4 | 200 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| loops_b | 1 | P4 | 500 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| loops_b | 2 | P1 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_b | 2 | P1 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_b | 2 | P3 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_b | 2 | P3 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_b | 2 | P4 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| loops_b | 2 | P4 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| choke_rooms | 1 | P1 | 200 | 1 - 4.62e-41 | 1 - 5.39e-42 | 1 - 5.14e-42 | 1.000000 | 0.000000 |
| choke_rooms | 1 | P1 | 500 | 1 - 4.00e-117 | 1 - 5.15e-118 | 1 - 5.14e-118 | 1.000000 | 0.000000 |
| choke_rooms | 1 | P3 | 200 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| choke_rooms | 1 | P3 | 500 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| choke_rooms | 1 | P4 | 200 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| choke_rooms | 1 | P4 | 500 | 0 (exact) | 0 (exact) | 0 (exact) | 0.000000 | 0.000000 |
| choke_rooms | 2 | P1 | 200 | 1 - 9.64e-80 | 1 - 3.38e-55 | 1 - 1.19e-55 | 1.000000 | 0.000512 |
| choke_rooms | 2 | P1 | 500 | 1 - 6.70e-228 | 1 - 4.28e-152 | 1 - 2.43e-152 | 1.000000 | 0.000512 |
| choke_rooms | 2 | P3 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| choke_rooms | 2 | P3 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| choke_rooms | 2 | P4 | 200 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |
| choke_rooms | 2 | P4 | 500 | 1 (exact) | 1 (exact) | 1 (exact) | 1.000000 | 1.000000 |

### R-opt(P), k=2: capture-within-H curve (exact-R mean over protocol starts; default start in brackets)


**P1**

| map | H=10 | H=20 | H=30 | H=40 | H=50 | H=60 | H=80 | H=100 | fixpoint (all values exact) at t |
|---|---|---|---|---|---|---|---|---|---|
| arena_pillars | 0.2405 (0.001) | 0.8561 (0.915) | 0.9932 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | none |
| vendored | 0.2054 (0.000) | 0.8056 (0.612) | 0.9819 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 77 |
| branch_a | 0.1219 (0.000) | 0.5140 (0.000) | 0.7541 (0.000) | 0.8925 (0.068) | 0.9734 (0.781) | 0.9995 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 67 |
| loops_a | 0.1545 (0.000) | 0.6545 (0.000) | 0.9332 (0.073) | 0.9975 (0.774) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 56 |
| loops_b | 0.1666 (0.000) | 0.6913 (0.000) | 0.9406 (0.159) | 0.9990 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 52 |
| choke_rooms | 0.1525 (0.000) | 0.6637 (0.000) | 0.9421 (0.009) | 0.9991 (0.726) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | none |

**P3**

| map | H=10 | H=20 | H=30 | H=40 | H=50 | H=60 | H=80 | H=100 | fixpoint (all values exact) at t |
|---|---|---|---|---|---|---|---|---|---|
| arena_pillars | 0.0016 (0.000) | 0.1579 (0.333) | 0.6780 (1.000) | 0.9895 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 44 |
| vendored | 0.0114 (0.000) | 0.4113 (0.000) | 0.8887 (1.000) | 0.9994 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 44 |
| branch_a | 0.0190 (0.000) | 0.2965 (0.000) | 0.5592 (0.000) | 0.7427 (0.000) | 0.8866 (0.500) | 0.9945 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 67 |
| loops_a | 0.0065 (0.000) | 0.1867 (0.000) | 0.6495 (0.000) | 0.9708 (0.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 47 |
| loops_b | 0.0075 (0.000) | 0.2229 (0.000) | 0.6493 (0.000) | 0.9843 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 47 |
| choke_rooms | 0.0038 (0.000) | 0.1838 (0.000) | 0.6875 (0.000) | 0.9885 (0.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 52 |

**P4**

| map | H=10 | H=20 | H=30 | H=40 | H=50 | H=60 | H=80 | H=100 | fixpoint (all values exact) at t |
|---|---|---|---|---|---|---|---|---|---|
| arena_pillars | 0.0018 (0.000) | 0.1673 (0.375) | 0.6844 (1.000) | 0.9898 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 44 |
| vendored | 0.0114 (0.000) | 0.4113 (0.000) | 0.8887 (1.000) | 0.9994 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 44 |
| branch_a | 0.0190 (0.000) | 0.2965 (0.000) | 0.5592 (0.000) | 0.7427 (0.000) | 0.8866 (0.500) | 0.9945 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 67 |
| loops_a | 0.0065 (0.000) | 0.1867 (0.000) | 0.6495 (0.000) | 0.9708 (0.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 47 |
| loops_b | 0.0075 (0.000) | 0.2229 (0.000) | 0.6493 (0.000) | 0.9843 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 47 |
| choke_rooms | 0.0039 (0.000) | 0.1848 (0.000) | 0.6889 (0.000) | 0.9887 (0.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 1.0000 (1.000) | 52 |

### R-opt(P), k=1: capture-within-H curve for P1 (exact-R mean; default in brackets)

| map | H=10 | H=20 | H=30 | H=50 | H=100 |
|---|---|---|---|---|---|
| arena_pillars | 0.1304 (0.001) | 0.6483 (0.794) | 0.9416 (0.998) | 1.0000 (1.000) | 1.0000 (1.000) |
| vendored | 0.1099 (0.000) | 0.5769 (0.446) | 0.8988 (0.979) | 1.0000 (1.000) | 1.0000 (1.000) |
| branch_a | 0.0653 (0.000) | 0.3219 (0.000) | 0.5363 (0.000) | 0.8696 (0.370) | 1.0000 (1.000) |
| loops_a | 0.0815 (0.000) | 0.4277 (0.000) | 0.7839 (0.073) | 0.9981 (0.993) | 1.0000 (1.000) |
| loops_b | 0.0896 (0.000) | 0.4785 (0.000) | 0.8184 (0.073) | 0.9994 (0.994) | 1.0000 (1.000) |
| choke_rooms | 0.0798 (0.000) | 0.4210 (0.000) | 0.7625 (0.007) | 0.9997 (0.996) | 1.0000 (1.000) |

### R-game k=2 restricted to all-distinct cells (Pac-Man, ghost 1, ghost 2 pairwise distinct)

| map | order | distinct states | forced | frac | max T | mean T | prot states | prot frac |
|---|---|---|---|---|---|---|---|---|
| arena_pillars | a | 97971720 | 204564 | 0.002088 | 93 | 63.47 | 67214768 | 0.000369 |
| arena_pillars | b | 97971720 | 97971720 | 1.000000 | 55 | 39.11 | 67214768 | 1.000000 |
| vendored | a | 23148840 | 23148840 | 1.000000 | 75 | 57.00 | 18008000 | 1.000000 |
| vendored | b | 23148840 | 23148840 | 1.000000 | 72 | 51.02 | 18008000 | 1.000000 |
| branch_a | a | 8614920 | 8614920 | 1.000000 | 65 | 39.66 | 7177610 | 1.000000 |
| branch_a | b | 8614920 | 8614920 | 1.000000 | 65 | 39.66 | 7177610 | 1.000000 |
| loops_a | a | 2924064 | 2924064 | 1.000000 | 55 | 34.78 | 2264028 | 1.000000 |
| loops_a | b | 2924064 | 2924064 | 1.000000 | 54 | 34.43 | 2264028 | 1.000000 |
| loops_b | a | 3374850 | 3374850 | 1.000000 | 50 | 33.40 | 2612056 | 1.000000 |
| loops_b | b | 3374850 | 3374850 | 1.000000 | 49 | 32.87 | 2612056 | 1.000000 |
| choke_rooms | a | 43613856 | 137154 | 0.003145 | 43 | 24.11 | 31607234 | 0.000514 |
| choke_rooms | b | 43613856 | 43613856 | 1.000000 | 60 | 40.73 | 31607234 | 1.000000 |

## 4. Reading the results (what the numbers say)

* **One ghost (k=1) can force capture nowhere except branch_a**, under either commit order: 0 of all states on arena_pillars, vendored, loops_a, loops_b, choke_rooms (they are bipartite with min degree 2, see §2). On branch_a (dead ends) 2,283/42,230 states (5.41%; 3.69% of protocol starts, 23 of the 500 sampled starts), max forced time 20, mean 11.62; the default start is not forced. Orders (a) and (b) coincide for k=1 on all six maps.
* **Two ghosts (k=2):** with **Pac-Man committing first (order b) the ghosts force capture from 100% of states on every map** (max forced time: arena 55, vendored 73, branch_a 66, loops_a 55, loops_b 50, choke_rooms 60). With **ghosts committing first (order a)** they still force capture from 100% of states on vendored (max 76), branch_a (66), loops_a (55), loops_b (51), but only from **0.208% of states on arena_pillars (0.037% of protocol starts; max 93)** and **0.314% on choke_rooms (0.051% of protocol starts; max 43)**; none of the 500 sampled starts nor the default start is forced there. So on the two open maps the information order decides the worst case.
* No forced time exceeds 93, so the H=500 cap changes nothing (column "cap H=500 differs?" = no everywhere); H=200 would also change nothing.
* **R-opt(P), k=1:** vs P3 and P4 the optimal single ghost has capture probability **exactly 0** for every start and every H on the five min-degree-2 maps (E_1 = E_0 bit-for-bit, i.e. not even one step can produce capture), and **exactly 1** from every protocol-valid start (and the default start) on branch_a at H=200 and H=500 (exact fixpoint of the iteration at t=120). Vs P1 (random) capture within 200 (exact-R mean) is between 1 − 2.1e-41 (arena) and 1 − 5.2e-61 (vendored) on every map; exactly 1 only for the order-(a)-forced states of branch_a.
* **R-opt(P), k=2:** P(capture within 200) is **exactly 1 from every start for P3 and P4 on all six maps** (exact fixpoints at t = 44 arena/vendored, 47 loops_a/b, 52 choke_rooms, 67 branch_a) and exactly 1 for P1 on vendored/branch_a/loops_a/loops_b; for P1 on arena and choke_rooms the exact-R mean is 1 − 5.6e-52 and 1 − 1.2e-55 (only the order-(a)-forced states are exactly 1). H=200 and H=500 values are therefore all 1 or 1 − tiny; **the discriminating information is in the small-H curve** (tables in §3): e.g. exact-R mean P(capture within 20) vs P3 ranges from 0.158 (arena) to 0.411 (vendored), within 30 from 0.559 (branch_a) to 0.889 (vendored).
* P4 vs P3: bit-identical printed values (all horizons, k=1 and k=2) on vendored, branch_a, loops_a, loops_b, and for k=1 on all maps; tiny differences on arena (e.g. H=20 exact-R 0.1673 vs 0.1579) and choke_rooms (0.1848 vs 0.1838), consistent with the analytic note in §1.

## 5. What was not computed / caveats

* G0–G4 ghost heuristics and P0/P2 are part of the contract but were not required for these references, so they are not implemented here (P0 exists only for validation).
* k=3,4 not attempted (k=3 game would be n⁴ ≈ 4.6e10 states on arena).
* All requested items were computed: R-game k=1,2 × orders (a),(b) on all 6 maps (no map had to be dropped); R-opt k=1 and k=2 for P1/P3/P4 at H=200 **and** H=500 on all 6 maps (not only vendored).
* "Fraction of start states": main tables count ordered tuples with Pac-Man not on a ghost cell and ghosts allowed to coincide (the contract allows shared ghost cells); a second table restricts to pairwise-distinct cells. Differences are in the 4th significant digit at most.
* The sampled-start means use my RNG choice (mt19937_64 + rejection, whole-tuple redraw); the exact-R columns do not depend on it. If the contract intended "redraw only the offending ghost", the start law differs (Pac-Man would be uniform); not computed.
* Values printed as "1 − x" are exact up to double rounding of x (relative error ~1e-15 per step); "exact" means x is exactly 0 or 1 in the computation (no rounding involved, since only sums of zeros/ones and exact fixpoints occur).
* Wall time of the full pipeline (`final/timing.txt`): games + k=1 MDPs 35 s total; k=2 MDPs: loops_a 1 s, loops_b 1 s, branch_a 5 s, vendored 9 s, choke_rooms 83 s, arena_pillars 239 s. Peak memory not measured; estimated from array sizes at < 2 GB (arena: k=2 game 197 MB table + 98 MB candidate bytes + one 197 MB copy; MDP 2×395 MB + 4 thread buffers of 0.86 MB).
