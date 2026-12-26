# What P5, the oracle and the controllers are

These definitions apply to every study in this repository. Earlier reports use the short names *minimax evader*, *exact oracle*, *multi-agent* and *unfamiliar maps*. Read them as defined here.

## P5, the evader

P5 is a fixed scripted policy. Before each move it rates every legal option by one number, the time the two pursuers would need to force a capture **if they saw P5's move before choosing theirs**. An [exact table](../src/exact/forced_table.hpp) solves that sequential game for the whole map. P5 picks the option with the longest time and breaks ties at random. If an option cannot be forced at all, P5 prefers it and maximizes its distance to the nearer pursuer.

The game itself is **simultaneous**. The pursuers never see P5's move in advance. P5 is therefore a worst-case (maximin) policy for a game in which it commits first. It is not an equilibrium strategy of the game that is played, and nothing here shows it to be the hardest opponent for a given team. It is also deterministic apart from ties, so a controller trained against it can learn its habits.

`P5eta:e` is P5 with one change. With probability e per move it plays a uniformly random legal option, including standing still.

## The oracle

The [oracle](../src/exact/sim_table.hpp) knows P5's rule. In each position it lists the moves P5 might play, allowing for ties, and chooses the pair of pursuer moves that minimizes the worst-case number of moves to capture over that list. It is the **worst-case best response to P5**. "Oracle-optimal" means belonging to that set of pairs. It does not mean optimal against evaders in general.

How much this matters depends on the map. The same solver can let the evader play any legal move. The [table](../results/controls/guarantees.csv) counts the starts from which some deterministic pursuit is certain to capture, however the evader plays. These guarantees have no limit on the number of moves, while a game ends after 100.

| Twelve published test maps | Eligible starts | Guaranteed against P5 | Guaranteed against any evader |
|---|---:|---:|---:|
| Mazes | 31,242,592 | 100% | 100% |
| Rooms | 26,659,798 | 100% | 41.2% |
| Open arenas | 14,224,006 | 100% | 21.9% |

On the [36 maps](../maps/controls/README.md) of the matched-control study the pattern repeats. P5 can be caught from all 249,187,798 eligible starts. Without a limit on the number of moves, capture of any evader is guaranteed from 60.9% of them, which is all starts in mazes, 30.5% in rooms and 32.8% in open arenas.

A start without the second guarantee may still end in capture. No deterministic plan can promise it against an evader that anticipates the pursuers.

## The controllers

Every learned policy in the Python studies is **one central controller for both pursuers**. It observes all three positions and the full map, scores up to 16 joint moves and plays the best one. There is no communication, no private observation and no separate learner per pursuer. The learning problem is single-agent reinforcement learning with a joint action, applied to a pursuit by two bodies. The early [C++ experiments](../results/README.md) with independent and shared Q-learning and value decomposition are the multi-agent part of the project.

The graph network passes messages between **alternative joint moves**, not between maze cells. Two of its up to 16 nodes are linked when they differ in one pursuer's move. Knowledge of the maze enters only through [43 hand-made features](../python/pursuit/policy.py) per joint move, such as shortest-path distances, the area the evader can reach first and its escape options after the move.

## The maps

Training, validation and test maps come from the same three generators (mazes, rooms, open arenas) with bordered or wrapping edges. Test maps have new seeds and new graph shapes, and a solver filter keeps those on which P5 can be caught in time. Results describe **new instances of familiar map types**. They do not show transfer to other kinds of layout.
