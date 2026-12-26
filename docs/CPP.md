# A tour of the C++ code

[Overview](../README.md) · [Build and run](GETTING_STARTED.md) · [Rules and terms](DEFINITIONS.md) · [Full interface notes](ARCHITECTURE.md)

The main piece of this code is an exact solver for a pursuit game. On a map with 203 cells it solves 8.3 million positions in about 0.9 seconds on one Apple M2 core, and it agrees with a brute-force solver on six small maps. A small simulator plays the games.

Both are plain C++20. They need a compiler and CMake, and use OpenMP when it is available. Only the early neural-network learners need LibTorch. An AI assistant, Anthropic's Claude, wrote this code under the direction of Arshia Taghavinejad. [Who did what](../README.md#who-did-what)

| Part | What it does | Lines |
|---|---|---:|
| [src/sim](../src/sim/) | Maps, rules, random streams, scripted players | 2,026 |
| [src/exact](../src/exact/) | Exact solver, the evader P5, labelled data | 2,404 |
| [src/app](../src/app/) | Command-line programs | 2,195 |
| [src/rl](../src/rl/) | Early deep Q-learning in LibTorch: replay, networks, three multi-agent learners | 9,591 |
| [tests](../tests/) | 182 test cases and a [small test framework](../tests/harness.hpp) in one header | 12,969 |

## The exact solver

**The problem.** Two pursuers and an evader move at the same time. From which positions can the pursuers guarantee a capture, and in how many moves?

For a position $s$, let $T(s)$ be the smallest number of moves that guarantees a capture. It is 0 if the evader is already caught. Otherwise

$$T(s) = 1 + \min_{\text{pursuer moves } a}\ \max_{\text{evader moves } e}\ T(\text{next}(s, a, e)),$$

where a capture during the move counts as 0. If no pair of moves guarantees a capture, $T(s)$ is infinite. The minimum comes first because the pursuers cannot see the evader's move before they choose.

The solver builds two tables. One allows **any** evader move. The other is made for [P5](DEFINITIONS.md), the scripted evader used in all studies. P5 assumes that the pursuers see its move, picks the move that delays a capture the longest, and breaks ties at random. This table allows only the moves P5 might pick. It gives the fastest pursuit that is certain to catch P5, even if every tie goes P5's way.

**How it works** ([sim_table.cpp](../src/exact/sim_table.cpp))

1. **One flat array.** With $n$ free cells, the position (evader $p$, pursuers $a$ and $b$) is entry $(pn+a)n+b$ in an array of 16-bit numbers. For a map with 255 cells, one table takes 33 MB. Solving for P5 keeps two such tables and one byte per position in memory, about 83 MB.
2. **Rounds.** Round $t$ looks at every unsolved position. If some pair of pursuer moves leads, for every evader move, to a capture or to a position solved in an *earlier* round, the position gets the value $t$. The solver stops when a round solves nothing new.
3. **Less work.** Swapping the two pursuers changes nothing, so only about half of the positions are computed and the rest are copied. Positions that share the evader's cell and the first pursuer's cell form a row. A row is skipped when no position it can reach in one move was solved in the previous round.
4. **Safe threads.** While one thread reads an entry, another may be writing it. The reader sees either "unsolved" or the number of the current round, and treats both as unsolved. The result therefore cannot depend on which thread runs first. Shared entries are read and written through `std::atomic_ref`, because an unprotected read during a write is a data race, which is undefined behaviour in C++. Relaxed memory order is enough, since values from the current round are ignored and all threads wait for each other at the end of a round.

**Speed.** One Apple M2 core fills the any-evader table of [a map with 203 cells](../maps/e3/val/maze_b_s2001.txt), 8,283,212 positions, in about 0.9 seconds. The table for P5 takes about 2.6 seconds in total, because it needs two others first: the one P5 uses to choose its moves, which takes about 1.6 seconds, and a list of the moves P5 might pick in each position. With OpenMP, four threads need 0.67 seconds and one thread 2.46 seconds for the any-evader table of the largest test map (255 cells, GCC 15). The archive holds results for [48 maps and 686,763,694 positions](../results/imit/oracle_stats.csv).

**What it does not say.** The tables have no 100-move limit, so compare $T(s)$ with 100. An infinite value means that for every rule without random choices, even one that reacts to each position, some evader moves escape the pursuers. The evader may still be caught, for example if it plays badly or if the pursuers choose some moves at random.

## Why the answer can be trusted

- **Brute force.** A second, much simpler solver applies the definition through the simulator's own `step()` function. Both agree on all 136,502 positions of six small maps, for both tables. One of these maps wraps around in both directions. ([test_exact_simtable.cpp](../tests/test_exact_simtable.cpp))
- **Played games.** Tests play the solver's moves in the simulator and check that each capture comes within the guaranteed number of moves.
- **Known answers.** On a corridor and on a small ring, the values can be worked out by hand.
- **Threads.** The any-evader table of a 29-cell map, and the table P5 uses on a 144-cell map, must be the same with one and with four threads. This is a real test only in a build with OpenMP, such as the one on GitHub. Apple's compiler does not find OpenMP by default and uses one thread. On the largest test map, both final tables were also identical with one, two and four threads.
- **Files.** A saved table records the solver version and the SHA-256 of its map. A table made for another map is refused.

The brute-force solver shares the map reader and P5's move rule with the fast one, so it would not find a mistake in those two parts. They have their own tests.

## The simulator

- **One function plays every game.** [`step()`](../src/sim/game.cpp) moves everyone at once and then checks for a capture. A capture means sharing a cell or swapping cells. Illegal moves throw an exception. For speed, the solver does not call `step()`. It has its own loop and a short capture check in [game.hpp](../src/sim/game.hpp). The brute-force test uses `step()`, so it would find a difference between the two.
- **Repeatable games.** Each game has its own [random stream](../src/sim/rng.hpp), made from a purpose, a seed and a game number. Its random numbers don't depend on the order of the games or on the C++ standard library.
- **Teams and evaders.** [Scripted pursuers](../src/sim/heuristics.hpp) and [simple evaders](../src/sim/pacman.hpp) serve as baselines and test opponents.

## How Python uses it

The Python learners play every game through this simulator, so training and testing follow the same rules.

- A [Cython module](../python/pursuit/_engine.pyx) gives Python access to the maps, the games and the solver's tables.
- For GPU training, [fleet.hpp](../python/controls_study/fleet.hpp) plays the games of many models at once on several CPU threads. It writes their inputs into one array, so the GPU can score many models in one batch.

## Try the solver

From the repository root, after the [build commands](GETTING_STARTED.md#2-try-the-exact-solver):

```bash
build/core/src/app/pm_oracle --map maps/loops_a.txt --cache build/tour \
  --stats-out build/tour/stats.tsv \
  --starts maps/starts/loops_a_test.txt --starts-out build/tour/games.csv
```

This solves one map in about two seconds and plays 500 games against P5. In `games.csv`, `T_start` is the number of moves the solver guarantees and `T_episode` is when the game really ended.

## Known limits

- The solver handles exactly two pursuers. Memory grows with the cube of the number of cells.
- Apple Clang prints ten harmless warnings: unused variables without OpenMP, and an unknown GCC option in a test file.
- The LibTorch learners have 112 test cases that GitHub does not run, because it does not install LibTorch.
- The studies record the hash of many source files. Changing one of them, even its formatting, makes their checks fail. That is why small clean-ups in `src/` were left out.
