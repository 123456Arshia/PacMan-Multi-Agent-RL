# Algorithms as implemented (mathematical specification)

This document matches the code in `src/` (commit `be71751` and later). Notation: $k$ is the number of ghosts (slots $i = 1..k$),
$H = 100$ the horizon, $\gamma = 0.99$, $\mathcal{A} = \{\uparrow, \downarrow, \leftarrow, \rightarrow\}$ the ghost actions, and $\mathcal{A}_P = \mathcal{A} \cup \{\text{stay}\}$ the Pac-Man actions.

---

## 1. Environment (`src/sim/game.cpp`)

**Maze.** $G = (V, E)$ is the free component of the 20 x 29 grid (4-neighbourhood with wrap-around, below). $d(u, v)$ is the BFS distance in $G$, and $N(c, a)$ is the neighbour of cell $c$ in direction $a$ ($\bot$ if a wall).

**Wrap-around (borderless maps, `src/sim/maze.hpp`).** A move that leaves the grid re-enters on the opposite edge when both edge cells are free: with $c = (r, x)$,

$$N(c, a) = \big((r + \Delta r_a) \bmod 20,\; (x + \Delta x_a) \bmod 29\big) \text{ if that cell is free, else } \bot.$$

So a *horizontal wrap edge* joins $(r, 0)$ and $(r, 28)$ when both are free, and a *vertical wrap edge* joins $(0, x)$ and $(19, x)$ when both are free. Wrap edges are ordinary edges of $G$: they enter $\mathcal{L}$, $d$, the components, capture (a swap across a wrap edge captures), $W$ and every policy below. A map with a solid outer wall has no wrap edges, and all definitions reduce to the plain grid.

**Bipartiteness.** A bordered map is bipartite (colour $(r + x) \bmod 2$). A closed walk with horizontal winding $w_h$ and vertical winding $w_v$ has length $\equiv 29 w_h + 20 w_v \equiv w_h \pmod 2$, so a borderless map is non-bipartite exactly when some cycle winds an odd number of times through horizontal wrap edges (`Maze::bipartite()`). On a non-bipartite map the parity of $d(g^i, p)$ is not an invariant of the dynamics, and the evaluator writes the start parity as `-` (section 7).

**State.** $s_t = (p_t, g^1_t, \dots, g^k_t, t)$, where $p_t, g^i_t \in V$ and $t \in \{0, \dots, H\}$.

**Legal actions.**
- $\mathcal{L}(c) = \{a \in \mathcal{A} : N(c,a) \neq \bot\}$ for ghosts; it is never empty.
- $\mathcal{L}_P(c) = \{\text{stay}\} \cup \{a : N(c,a) \neq \bot\}$ for Pac-Man.

**Simultaneous transition.** Given the joint action $(a^P, a^1, \dots, a^k)$:

$$p_{t+1} = N(p_t, a^P)\ (\text{or } p_t \text{ if stay}), \qquad g^i_{t+1} = N(g^i_t, a^i).$$

**Capture** (same cell or swap):

$$C_{t+1} = \bigvee_{i=1}^{k} \Big[\, g^i_{t+1} = p_{t+1} \;\;\lor\;\; \big(g^i_{t+1} = p_t \,\land\, p_{t+1} = g^i_t\big) \Big].$$

**Reward and termination.**

$$r_t = \mathbb{1}[C_{t+1}], \qquad d_t = \mathbb{1}\big[C_{t+1} \lor t+1 \ge H\big].$$

The timeout is a terminal failure, not a truncation, because the remaining time is part of the observation.

**Return** of an episode that captures at step $T$: $G = \gamma^{T-1}$; a timeout gives $G = 0$.

**Start distribution (protocol R).** $p_0$ and each $g^i_0$ are drawn uniformly from $V$. The whole tuple is redrawn until $\min_i d(g^i_0, p_0) \ge 8$.

---

## 2. Pac-Man policies (`src/sim/pacman.cpp`, `src/exact/p5.cpp`)

Let $o \in \mathcal{L}_P(p)$ denote an option and $\mathrm{cell}(o)$ its target cell.

- **P1 (random):** $\pi(o) = 1/|\mathcal{L}_P(p)|$.
- **P2 / P3 (flee):** take $\arg\max_o \min_i \delta(\mathrm{cell}(o), g^i)$, where $\delta$ is the Manhattan distance $\delta_M$ (P2) or the BFS distance $d$ (P3). Ties are broken uniformly at random. $\delta_M$ is wrap-aware per axis:

$$\delta_M(u, v) = \tilde{\Delta}_r + \tilde{\Delta}_x, \quad \tilde{\Delta}_r = \begin{cases} \min(\Delta_r, 20 - \Delta_r) & G \text{ has a vertical wrap edge} \\ \Delta_r & \text{otherwise,} \end{cases} \quad \tilde{\Delta}_x = \begin{cases} \min(\Delta_x, 29 - \Delta_x) & G \text{ has a horizontal wrap edge} \\ \Delta_x & \text{otherwise,} \end{cases}$$

with $\Delta_r = |r_u - r_v|$ and $\Delta_x = |x_u - x_v|$ (`Maze::manhattan`). On bordered maps it is the plain Manhattan distance. The same $\delta_M$ is used by the Manhattan ghost rule G1.
- **P5 (minimax evader, $k=2$).** First, the **forced-capture time** $W(p, a, b)$ for an evader that commits first is the least fixed point of

$$W(p,a,b) = \max_{o \in \mathcal{L}_P(p)} \; \min_{a' \in \mathcal{L}(a),\, b' \in \mathcal{L}(b)} \begin{cases} 1 & \text{if } (o, a', b') \text{ captures}, \\ 1 + W(\mathrm{cell}(o), N(a,a'), N(b,b')) & \text{otherwise,} \end{cases}$$

with $W = \infty$ where capture is not forced. It is computed by synchronous (Jacobi) sweeps $W^{(n+1)} = \mathcal{T} W^{(n)}$, starting from $W^{(0)} \equiv \infty$, until a fixed point is reached.

P5 then plays

$$o^\star = \arg\max_o T(o), \qquad T(o) = \min_{a',b'} \begin{cases} 1 & \text{capture} \\ 1 + W(\cdot) & \text{otherwise.} \end{cases}$$

If $T(o) = \infty$, ties are broken by the larger $\min_i d(\mathrm{cell}(o), g^i)$; other ties are broken uniformly.

- **P5-$\eta$:** with probability $\eta$, a uniform option; otherwise P5.

---

## 3. Scripted ghost teams (`src/sim/heuristics.cpp`)

- **G2 (shortest path):** each ghost independently picks $a^i \in \arg\min_{a \in \mathcal{L}(g^i)} d(N(g^i, a), p)$.
- **G3 (Voronoi team).** Pac-Man's *safe region* after a joint ghost move $\mathbf{g}'$ is

$$S(p, \mathbf{g}') = \{\, c \in V : d(p, c) < \min_i d(g'^i, c) \,\}.$$

G3 chooses $\arg\min_{\mathbf{a}} |S(p, \mathbf{g}')|$ over all joint moves, then the smallest $\sum_i d(g'^i, p)$, then uniformly at random.

- **Epsilon perturbation:** each ghost independently, with probability $\epsilon$, takes a uniform action in $\mathcal{L}(g^i)$.

---

## 4. Observation (`src/rl/obs.cpp`)

For ghost $i$: $o^i = (X^i, u^i)$, with spatial planes $X^i \in \{0,1\}^{6 \times 20 \times 29}$.

| Plane | Content |
|---|---|
| $X_0$ | walls |
| $X_1$ | $\mathbb{1}[\text{cell} = p]$ |
| $X_2$ | $\mathbb{1}[\text{cell} = g^i]$ |
| $X_3, X_4, X_5$ | $\mathbb{1}[\text{cell} = g^j]$ for the other slots $j \neq i$ in increasing slot order; zero if inactive |

Context:

$$u^i = \big[\,\mathrm{onehot}_4(i),\; k/4,\; (H - t)/H\,\big] \in \mathbb{R}^6.$$

**Optional distance plane** (`obs_dist_plane=1`; default `0` = the six planes above, unchanged). A seventh plane $X_6 \in [0, 1]^{20 \times 29}$ is appended after $X_5$ (channel 6), the BFS distance field to Pac-Man normalised by the map diameter $D = \max(1, \max_{u,v \in V} d(u, v))$ (`Maze::diameter()`):

$$X_6[x] = \begin{cases} d(x, p) / D & x \in V, \\ 1 & x \text{ a wall (or a free cell outside the component).} \end{cases}$$

$d$ is the wrap-aware BFS distance of section 1 (`Maze::dist`, a precomputed table, so the plane costs $20 \times 29$ lookups): on a borderless map a cell across a wrap edge from Pac-Man has $X_6 = 1/D$, although the wall plane shows it at the opposite edge. Walls are set to 1, the value of the farthest reachable cell, so that "blocked" reads as "far": the plane is monotone in how hard a cell is to reach, and a filter never sees a wall as close to Pac-Man (0 would equal Pac-Man's own cell; any value above 1 would put walls off the reachable scale). The plane is identical for every slot $i$.

$X_6$ is a deterministic function of $X_0$ (walls), $X_1$ (Pac-Man's cell) and the known wrap rule, so it adds no information the ghosts did not already have; it only precomputes it. Motivation: the CNN-lite network (zero-padded $3 \times 3$ stride-2 convolutions, position-bound fully connected head) can memorise shortest-path directions on one map (E1) but cannot compute them from the raw wall plane across many layouts, and it cannot see wrap adjacency at all (E3: training flat at the random-ghost level). With $X_6$, the direction that decreases the distance to Pac-Man is a local $3 \times 3$ pattern around the ghost.

The replay stores positions only, so the plane is computed when a batch is encoded, for $s$ and $s'$ of each row with that row's own map (multi-map training); acting and validation encode it in the same way.

**Optional egocentric observation** (`obs_egocentric=1`; default `0` = the allocentric planes above, unchanged). For ghost $i$ at cell $(r_i, c_i)$, *every* plane $X_0, \dots, X_5$ (and $X_6$ if the distance plane is on) is rolled circularly over the $20 \times 29$ torus so that the ghost's own cell lands at the centre cell $(10, 14)$:

$$\tilde X^i_p\big[(r + 10 - r_i) \bmod 20,\; (c + 14 - c_i) \bmod 29\big] = X^i_p[r, c] \qquad \text{for every plane } p \text{ and cell } (r, c).$$

The context $u^i$ and the legal mask are unchanged (a translation does not change the meaning of UP, DOWN, LEFT, RIGHT), and so is the network (same planes, same parameters). Properties:

* The roll is a bijection, so no information is lost: un-rolling by $(r_i, c_i)$ recovers $X^i$ exactly (tested). After the roll the self plane $\tilde X^i_2$ is always the single 1 at $(10, 14)$; it is kept so that the plane count (6, or 7 with the distance plane) does not change.
* On a borderless (wrap) map the torus roll *is* the map's topology: a cell across a wrap edge from the ghost becomes its plain neighbour in the window, and translating the whole map and every position by one offset leaves $\tilde X^i$ unchanged (tested). On a bordered map the outer wall rows and columns simply appear somewhere inside the window (still walls); nothing is invented, since only walls lie on the border.
* Why $(10, 14)$: conv1 is $3 \times 3$, stride 2, padding 1, so its output cell $(y, x)$ reads input rows $2y - 1 \dots 2y + 1$ and columns $2x - 1 \dots 2x + 1$. Output cell $(5, 7)$ therefore covers input rows 9-11 and columns 13-15, exactly the ghost's $3 \times 3$ neighbourhood (its own cell and its four possible moves). Any even row and column would align in this way (an odd one, e.g. row 9, splits the neighbourhood across two output cells); $(10, 14)$ is the even cell nearest the grid centre, so the window reaches 10 rows up / 9 down and 14 columns each side.

Motivation: the allocentric network reads out position-specifically (flatten of a $32 \times 5 \times 8$ map into a fully connected layer), so a local rule such as "step toward the neighbour with the lower distance to Pac-Man" has to be relearned at every board position, and it did not transfer to unseen maps (E3b: greedy capture against P1 0.13-0.31 on the training maps, 0.10-0.16 on unseen maps, where the BFS chase gets 1.0, even with the distance plane and shaping). Egocentrically, the ghost's neighbourhood is always the same input cells and feeds the same fully connected weights, whatever the board position.

Like the distance plane it is applied at encoding time: acting, validation, `pm_eval`, `pm_imitate`, and replay batches, where row $b$, slot $i$ of $s$ is rolled by ghost $i$'s cell in $s$ and of $s'$ (or $s_{t+m}$ for $n$-step) by its cell in that state, each on the row's own map. The roll is index arithmetic while the planes are written (the shared wall plane and distance field are copied into each row in two contiguous segments per grid row), not an extra pass. Snapshots record it in `obs_spec` (`obs-v1+ego ...`, `obs-v1+dist+ego ...`); a learner refuses a snapshot or a batch of the other setting.

---

## 5. Network: CNN with dueling head (`src/rl/net.cpp`)

$$h = \mathrm{ReLU}\Big(W_f \big[\, \mathrm{flat}\big(\mathrm{ReLU}(\mathrm{Conv}_{16 \to 32}^{3\times3, s2}(\mathrm{ReLU}(\mathrm{Conv}_{6 \to 16}^{3\times3, s2}(X))))\big);\; u \,\big] + b_f\Big) \in \mathbb{R}^{64}$$

$$V(o) = w_V^\top h + b_V, \qquad A(o, \cdot) = W_A h + b_A \in \mathbb{R}^4.$$

**Dueling aggregation over legal actions only:**

$$Q_\theta(o, a) = V(o) + A(o, a) - \frac{1}{|\mathcal{L}|} \sum_{b \in \mathcal{L}} A(o, b).$$

It has 88,213 parameters; with the distance plane the first convolution is $\mathrm{Conv}_{7 \to 16}^{3\times3, s2}$ (144 more weights) and the network has 88,357. Nothing else changes, and with the default six planes the parameters are created in the same order and initialised exactly as before.

**Optional variants (`net_width`, `net_fc`, `combine`; used only by the RL-initialisation experiment).** The
channels become $16w$ and $32w$ and the FC layer has `net_fc` units. With `combine=max` the aggregation is

$$Q_\theta(o, a) = V(o) + \beta \Big( A(o, a) - \max_{b \in \mathcal{L}} A(o, b) \Big),$$

with a fixed scale $\beta > 0$ that is stored with the network and not trained. The greedy action is
$\arg\max_{a \in \mathcal{L}} A(o, a)$ for every $V$ and $\beta$, and $Q_\theta(o, a_{\text{greedy}}) = V(o)$. The
defaults ($w = 1$, 64 units, the mean aggregation above) are unchanged.

---

## 6. Learning (`src/rl/replay.cpp`, `src/rl/learner.cpp`)

**Replay.** A ring buffer of 100,000 joint transitions $(s_t, \mathbf{a}_t, r_t, s_{t+1}, d_t)$. Each batch draws $B = 64$ indices uniformly, with replacement.

**n-step return** ($n = 3$). For the entry at $t$, let $m = \min\{\, n,\ \text{steps to the end of the episode},\ \text{entries available} \,\}$. Then

$$R^{(m)}_t = \sum_{j=0}^{m-1} \gamma^j r_{t+j}, \qquad s' = s_{t+m}, \qquad d = d_{t+m-1}.$$

**Double-DQN next action** (online network $\theta$ selects, target network $\theta^-$ evaluates) for each slot $i$:

$$a^{i\star} = \arg\max_{a \in \mathcal{L}(g'^i)} Q_\theta(o'^i, a), \qquad \hat{Q}^{i} = Q_{\theta^-}(o'^i, a^{i\star}).$$

### The three methods

**Shared DQN** (one $\theta$ for all ghosts; independent targets with the team reward):

$$y^i = R^{(m)}_t + \gamma^m (1 - d)\, \hat{Q}^i,$$

$$\mathcal{L}_{\text{IQL}}(\theta) = \frac{1}{B} \sum_{b=1}^{B} \frac{1}{k} \sum_{i=1}^{k} \ell_\delta\big(Q_\theta(o^i_b, a^i_b) - y^i_b\big).$$

**Independent DQN** (separate $\theta_i$ per ghost): the same loss with $Q_{\theta_i}$ in place of $Q_\theta$. Ghost $i$'s network sees only ghost $i$'s rows of the same joint batch.

**VDN** (one shared $\theta$; additive team value):

$$Q_{\text{tot}}(\mathbf{o}, \mathbf{a}) = \sum_{i=1}^{k} Q_\theta(o^i, a^i),$$

$$y = R^{(m)}_t + \gamma^m (1 - d) \sum_{i=1}^{k} Q_{\theta^-}(o'^i, a^{i\star}),$$

$$\mathcal{L}_{\text{VDN}}(\theta) = \frac{1}{B} \sum_{b=1}^{B} \ell_\delta\big(Q_{\text{tot}}(\mathbf{o}_b, \mathbf{a}_b) - y_b\big).$$

Because the value is additive, the decentralised greedy actions maximise $Q_{\text{tot}}$ (Individual-Global-Max holds).

With $k = 1$ all three losses are identical; a test checks they are bit-identical.

**Huber loss** ($\delta = 1$):

$$\ell_\delta(x) = \begin{cases} \tfrac12 x^2 & |x| \le 1 \\ |x| - \tfrac12 & \text{otherwise.} \end{cases}$$

**Optimisation.** Per update:
1. compute $g = \nabla_\theta \mathcal{L}$, with targets held fixed (no gradient through $y$);
2. clip: $g \leftarrow g \cdot \min(1, 10/\|g\|_2)$, per network;
3. take an Adam step with $\alpha = 3 \times 10^{-4}$.

The target network is copied, $\theta^- \leftarrow \theta$, every 100 updates.

**Behaviour policy (epsilon-greedy, independent per ghost).**

$$a^i = \begin{cases} \mathrm{Uniform}(\mathcal{L}(g^i)) & \text{w.p. } \epsilon_t \\ \arg\max_{a \in \mathcal{L}(g^i)} Q(o^i, a) & \text{otherwise,} \end{cases}$$

$$\epsilon_t = \begin{cases} 1 & t < 5000 \text{ (warm-up)} \\ 1 - 0.95 \cdot \min\big(1, \tfrac{t - 5000}{10^5}\big) & \text{otherwise.} \end{cases}$$

**Schedule.** One update every 4 joint steps after warm-up, and $10^6$ joint steps per run.

**Divergence guard.** Let the fitted value be $Q^i$ for the DQN arms and $Q_{\text{tot}}$ for VDN. A run stops if:
- the loss or the fitted value is non-finite;
- the fitted value leaves $[-10 - c_s,\; 10 + c + b\,G_H]$; or
- the fitted value stays outside $[-1 - c_s,\; 2 + c + b\,G_H]$ for 1,000 consecutive updates.

Here $c$ is the shaping coefficient below, and $c_s$, $b$ and $G_H = \sum_{j<H} \gamma^j$ belong to the sight reward below. All are $0$ by default, which gives the original bounds $[-10, 10]$ and $[-1, 2]$.

### Potential-based reward shaping (optional; `shaping_coef`, `shaping_potential`, `src/rl/shaping.hpp`)

Shaping is off by default ($c = 0$). With $c$ = `shaping_coef` $> 0$ and `shaping_potential=bfs` (the only potential), the potential of a non-terminal state is

$$\Phi(s) = -\,c\, \frac{\sum_{i=1}^{k} d(g^i, p)}{k\, D}, \qquad D = \max_{u, v \in V} d(u, v),$$

where $d$ is the BFS distance of section 1 (wrap-aware, `Maze::dist`, the distance P3 and the scripted ghosts use) and $D$ is the diameter of the map the transition was played on (`Maze::diameter()`). So $\Phi(s) \in [-c, 0]$, and $\Phi = 0$ when every ghost stands on Pac-Man. The time step $t$ does not enter $\Phi$.

**Terminal convention.** $\Phi(s) = 0$ for every terminal state, CAPTURE **and** TIMEOUT. The shaped reward of one joint step is

$$r'_t = r_t + \gamma\, (1 - d_t)\, \Phi(s_{t+1}) - \Phi(s_t).$$

**Why the optimal policy is preserved** (Ng, Harada and Russell 1999). For any policy $\pi$, the discounted shaped return from $(s_t, \mathbf{a}_t)$ telescopes: $\sum_j \gamma^j r'_{t+j} = \sum_j \gamma^j r_{t+j} - \Phi(s_t)$, because every intermediate $\Phi$ appears once with $+\gamma^{j+1}$ and once with $-\gamma^{j+1}$, and the last one is $\Phi(\text{terminal}) = 0$. Hence $Q'_\pi(s, \mathbf{a}) = Q_\pi(s, \mathbf{a}) - \Phi(s)$ for every policy, including the optimal one. The offset depends only on the state, not on the joint action, so the greedy actions, and the ordering of policies, are unchanged. This needs $\Phi(\text{terminal}) = 0$ for both terminal kinds: the timeout is a true terminal state here (the remaining time is observed, section 1), so the episodic form of the theorem applies (Grześ 2017). Nothing is claimed about learning speed or about which equilibrium the multi-agent learners reach (Devlin and Kudenko 2011).

**Interaction with n-step returns.** For the window of section 6 (length $m \le n$, cut at CAPTURE / TIMEOUT / the newest entry), the shaped return telescopes to

$$R'^{(m)}_t = \sum_{j=0}^{m-1} \gamma^j r'_{t+j} = R^{(m)}_t + \gamma^m (1 - d)\, \Phi(s_{t+m}) - \Phi(s_t),$$

which `build_batch` computes at sample time from the stored positions and the entry's map index (in double, then cast to float32); the replay buffer stores the true reward $r$ and its format is unchanged. The bootstrap target is then $y = R'^{(m)}_t + \gamma^m (1 - d)\,\hat{Q}$ as before. A window cut at the newest entry (no successor stored yet) is non-terminal and uses $\Phi(s_{t+m})$. Every row uses the potential of its own map (distances and diameter of `mazes[map index]`). The shaping term must use the same $\gamma$ as the bootstrap or it does not telescope, so a shaped batch records its $\gamma$ (also for $n = 1$) and `Learner::update` refuses a shaped batch whose $\gamma$ differs from the learner's.

**Interaction with VDN and the DQN arms.** The shaping term is a team quantity, used exactly like $r$: it is added **once** to the team return $R$, which is the target of $Q_{\text{tot}} = \sum_i Q_\theta(o^i, a^i)$ for VDN and the target of every ghost's $Q^i$ for Shared and Independent DQN (it is never multiplied by $k$). For VDN the offset $-\Phi(s)$ of $Q'_{\text{tot}}$ is action-independent, so it can be spread over the utilities without affecting Individual-Global-Max.

**What stays on the true reward.** Training captures, `captures_last1000`, `replay_captures`, `training_captures`, validation and evaluation never see the shaping term.

**Divergence bounds.** The true value lies in $[0, 1]$, and the shaped value is $Q - \Phi(s)$ with $-\Phi(s) \in [0, c]$, so shaped fitted values legitimately reach $1 + c$ (per ghost for the DQN arms; for $Q_{\text{tot}}$ as well, since $\Phi$ is added once to the team return). The trainer therefore widens only the upper bounds by $c$: $[\texttt{div\_lo}, \texttt{div\_hi} + c]$ and $[-\texttt{div\_hard}, \texttt{div\_hard} + c]$ (`div_hi_effective`, `div_hard_hi_effective`); `run.txt` records the bounds in force. The `FAILED_divergence` message quotes the widened bounds only when shaping is on; unshaped runs keep the original wording. (The plan's E2 shaping, section 4.3 of `EXPERIMENT_PLAN.md`, instead checks the de-shaped value $Q' + \Phi(s)$; widening the bounds by the range of $\Phi$ is the coarser equivalent that needs no per-row potential in the update statistics.)

**Bit-identity at $c = 0$.** With `shaping_coef=0` no potential is evaluated, no stream is drawn and no value changes: `train_log.csv`, `val.csv` and the snapshot weights are identical to the unshaped trainer's (only `run.txt` gains the two config lines and `shaping=off`).

The potential differs from the plan's E2 ablation potential ($-|S|/|V|$, section 4.3 of `EXPERIMENT_PLAN.md`): it is the remedy chosen for the E3 reward desert, where random ghosts almost never catch P5 on the generated maps. Other potentials would be added as new `shaping_potential` values.

### Multi-component reward: capture plus sight (optional; `sight_coef`, `sight_bonus`, `src/rl/shaping.hpp`)

**The idea.** The base reward has one component: $r_t = 1$ on capture, else $0$. The proposal is a reward with several components: $+1$ for catching Pac-Man, plus a reward when a ghost *sees* Pac-Man, paid to the whole team, in the hope that the team learns to make use of a sighting. Two variants are implemented so that an experiment can compare them. Both are off by default.

**What the ghosts already know.** Every ghost observes the full board (section 4): Pac-Man's cell is in every observation at every step, and there is no communication channel between the ghosts. A sighting therefore gives the team no information it did not have, and no ghost can "inform" another. What the sight reward can change is the *learning signal*: it is a dense, frequently occurring event on the way to a capture, where the capture reward alone is rare.

**Line of sight.** Ghost $g$ sees Pac-Man $p$, written $\mathrm{los}(g, p)$, iff $g = p$, or $g$ and $p$ are in the same row or the same column and every cell strictly between them along that line is free. On a borderless map the line may pass through a wrap edge, by the simulator's rule (section 1): `line_of_sight` walks from $g$ with the neighbour function $N$ in the two directions along the shared line until it meets $p$, a wall, a grid edge without a wrap edge, or $g$ again (a row or column that is a closed loop). The relation is symmetric.

**Team sight.**

$$\mathrm{sight}(s) = \frac{1}{k}\,\big|\{\, i : \mathrm{los}(g^i, p) \,\}\big| \in [0, 1].$$

It is a team quantity, used exactly like $r$: it enters the team return once (the target of $Q_{\text{tot}}$ for VDN, of every ghost's $Q^i$ for the DQN arms). A ghost that does not see Pac-Man is rewarded when its teammate does.

**Variant A, policy-preserving** (`sight_coef` $= c_s > 0$). The sight is added to the potential of the previous subsection:

$$\Phi(s) = \underbrace{-\,c\,\frac{\sum_i d(g^i, p)}{k\,D}}_{\text{bfs term, if } c > 0} \; + \; c_s\, \mathrm{sight}(s), \qquad \Phi(\text{terminal}) = 0,$$

and the shaped reward and its n-step form are those above, $r'_t = r_t + \gamma (1 - d_t) \Phi(s_{t+1}) - \Phi(s_t)$ and $R'^{(m)}_t = R^{(m)}_t + \gamma^m (1 - d)\,\Phi(s_{t+m}) - \Phi(s_t)$, through the same code path. The sight term is in $[0, c_s]$. For a non-terminal $s_{t+1}$ the sight part of the shaped reward is $r'_t - r_t = \gamma c_s \left(\mathrm{sight}(s_{t+1}) - \mathrm{sight}(s_t)\right) - (1 - \gamma)\, c_s\, \mathrm{sight}(s_t)$: $+\gamma c_s\,\Delta$ when the sight rises by $\Delta$, $-\gamma c_s\,\Delta$ when it falls by $\Delta$, and in every case $-(1 - \gamma)\, c_s\, \mathrm{sight}(s_t)$ for the sight held at $s_t$. At a terminal $s_{t+1}$ it is $-c_s\,\mathrm{sight}(s_t)$.

*Policy invariance.* The argument of the previous subsection applies unchanged, because it uses only that $\Phi$ is a function of the state with $\Phi(\text{terminal}) = 0$: $Q'_\pi(s, \mathbf{a}) = Q_\pi(s, \mathbf{a}) - \Phi(s)$ for every policy, the offset does not depend on the joint action, so the optimal policy and the ordering of policies are those of the capture reward alone. In particular the team cannot gain anything by keeping Pac-Man in view: whatever sight it is paid for gaining, it pays back when the sight ends, at the latest at the end of the episode. Only the speed and the path of learning can change.

**Variant B, the literal idea** (`sight_bonus` $= b > 0$). A per-step team reward on top of the capture reward:

$$r'_t = r_t + b \,(1 - d_t)\, \mathrm{sight}(s_{t+1}),$$

that is $b \cdot \mathrm{sight}$ of the state the step arrives in, and nothing when that state is terminal (CAPTURE or TIMEOUT). Over the n-step window,

$$R'^{(m)}_t = R^{(m)}_t + \sum_{j=0}^{m-1} \gamma^j\, b\,(1 - d_{t+j})\, \mathrm{sight}(s_{t+j+1}).$$

`build_batch` computes the sum at sample time: the replay stores every joint step, so each step of the window is a stored entry with its own next positions and done flag. With both variants on, the bonus is added to $R$ first and the potential term after.

*This variant is not potential-based and can change the optimal policy.* The bonus is paid for being in a state, it is never paid back, so a team can collect it by keeping Pac-Man in view **instead of** catching it ("farming"). The arithmetic for $\gamma = 0.99$, $H = 100$, with $\sigma \in \{\tfrac12, 1\}$ the sight the team can hold ($k = 2$):

- *Delaying a sure capture.* Catch now: return $1$. Hold the sight for $d$ more steps, then catch: $b\sigma\,\frac{1 - \gamma^d}{1 - \gamma} + \gamma^d$. The delay pays iff $b\sigma > 1 - \gamma = 0.01$. So with $b \le 0.01$ a capture that is available now is never worth postponing; with $b = 0.02$ and both ghosts in view it already is.
- *Never capturing.* Holding the sight for a whole episode from $t = 0$ returns $b\sigma \sum_{j=0}^{H-2} \gamma^j = 63.03\, b\sigma$ (states $s_1, \dots, s_{H-1}$ are non-terminal, $s_H$ is the timeout). That exceeds the $1$ of an immediate capture iff $b\sigma > 1/63.03 = 0.0159$: $b > 0.0159$ with both ghosts in view, $b > 0.0317$ with one.
- *Below the threshold the policy can still change.* $b \le 0.01$ only removes the incentive to postpone a *certain* capture. The whole-episode bonus is up to $63.03\,b$ ($0.63$ at $b = 0.01$), the same order as the capture reward, so wherever a capture is uncertain (a strong evader, capture probability $q$ over the episode) a policy that follows Pac-Man in view without closing in can be worth more than one that risks losing sight to cut it off, roughly whenever $63\, b\, \sigma > q$. Small values ($b \approx 0.001$, at most $0.063$ per episode) keep the bonus a tie-breaker.

Whether farming happens is an empirical question for the comparison; the capture rate (true reward) is the criterion, not the shaped return.

**What stays on the true reward** (both variants). The replay stores $r$; training captures, `captures_last1000`, `replay_captures`, `training_captures`, validation and evaluation never see either term.

**Divergence bounds.** Variant A: the sight term is $\ge 0$ and shaped values are $Q - \Phi(s)$, so they can go *down* to $-c_s$; the lower bounds become $\texttt{div\_lo} - c_s$ and $-\texttt{div\_hard} - c_s$ (`div_lo_effective`, `div_hard_lo_effective`), the mirror image of what the bfs term does to the upper bounds. Variant B: no return can contain more than $b \sum_{j<H} \gamma^j = b\,G_H$ of bonus ($G_H = 63.40$ for $\gamma = 0.99$, $H = 100$; $G_H = H$ for $\gamma = 1$; `sight_bonus_bound`), so both upper bounds are raised by $b\,G_H$. This is the horizon-capped form of $b / (1 - \gamma)$; it is slightly loose (the exact maximum is $63.03\,b$). `run.txt` records the bounds in force as `reward_divergence_bounds=`.

**Records and bit-identity.** When on, the keys are in the config dump of `run.txt` (with a `sight_potential=` / `sight_bonus_reward=` line stating the formula) and in the snapshot's `extra`. With `sight_coef` on and `shaping_coef=0` the `shaping=` line of `run.txt` says that the bfs term is off and the sight potential is the whole potential (not `shaping=off`); the explanation after `reward_divergence_bounds=` lists only the clauses of the keys that are on. With both keys $0$ no line of sight is evaluated, no stream is drawn and no value or output changes: `train_log.csv`, `val.csv`, the snapshot weights and `run.txt` are those of the trainer before the keys existed.

### Opponent curriculum (optional; `opponent_schedule`, `src/rl/trainer.cpp`)

**Why.** On the 24 generated E3 training maps, ghosts trained against strong evaders (P5 minimax, P3 BFS-flee) do not learn to chase: whatever the ghosts do early on, the distance to Pac-Man hardly shrinks, so neither the capture reward nor the shaping term above carries a usable signal. Against the uniformly random Pac-Man P1 (with shaping and the distance plane) they do learn. The curriculum starts on an opponent that gives a learning signal and moves to the strong evaders once chasing has been learned.

**Definition.** Without a curriculum, every training episode $e$ draws its Pac-Man from one fixed mixture $w$ (`opponent_mix`, or the single `opponent`): with $u_e$ = `Stream("train-opp", seed, e).uniform01()` it takes the first entry $i$ with $u_e \sum_j w_j < \sum_{j \le i} w_j$. A schedule (`opponent_schedule`) with segment starts $b_0 = 0 < b_1 < \dots < b_{S-1}$ and mixtures $w^{(0)}, \dots, w^{(S-1)}$ makes the mixture piecewise constant in the joint step:

$$\sigma(e) = \max\{\, s : b_s \le J_e \,\}, \qquad \text{opponent}(e) = \text{draw}\big(u_e;\ w^{(\sigma(e))}\big),$$

where $J_e$ is the 0-based joint step at which episode $e$ begins (the number of joint steps already played). An episode that straddles a boundary keeps the opponent drawn at its start, so no episode changes opponent midway and every episode in the replay was generated by a single Pac-Man policy. The draw is the same single `uniform01` of the same stream as without a schedule, so `0=`$w$ reproduces `opponent_mix=`$w$ bit for bit, and a schedule changes no other stream (maps, starts, environment, exploration, replay sampling).

**What does not change.** The learning target is unchanged: replay entries from earlier segments stay in the buffer and are replayed after a switch (with `replay=100000` the buffer holds the last 100,000 joint steps, so the previous opponent's data fades out over that many steps). Epsilon follows its own absolute schedule, independent of the segments. Validation uses its own opponents (`val_file` with `opponent`, or the `val_set` lines), so validation curves are comparable across segments and across runs with and without a curriculum. The opponent is not observed by the ghosts. Example: `opponent_schedule=0=P1:1;300000=P1:0.5,P5eta:0.1:0.5;700000=P5:0.5,P5eta:0.1:0.25,P3:0.25`. `run.txt` records the segments and, per segment and mix entry, the finished episodes and training captures (`schedule_segment`, `schedule_opponent`); `train_log.csv` is unchanged, since the segment in force is a function of `joint_step`. Without the key (default) the trainer is bit-identical to the trainer before it existed.

---

## 7. Evaluation (`src/rl/evaluate.cpp`, `scripts/analyze_e1.py`)

**Start parity** (per-episode CSV, `start_parity`): for each ghost slot, $d(p_0, g^i_0) \bmod 2$ on a bipartite map (equal to the plain Manhattan parity on bordered maps), and `-` on a non-bipartite map (section 1). Results are broken down by parity only on bipartite maps.

**Per policy** on a fixed start set $\mathcal{S}$ ($|\mathcal{S}| = 500$):

$$\widehat{P}_{\text{cap}} = \frac{1}{|\mathcal{S}|} \sum_{s \in \mathcal{S}} \mathbb{1}[T_s \le H], \qquad \mathrm{RMST} = \frac{1}{|\mathcal{S}|} \sum_s \min(T_s, H).$$

**Selection on validation only.** The checkpoint is $\arg\max$ of validation capture. The evaluation epsilon is $\arg\max$ over $\{0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5\}$.

**Across seeds.** The arm estimate is $\bar{P} = \frac{1}{n} \sum_{\text{seeds}} \widehat{P}$, with 95% bootstrap intervals that resample seeds.

**Differences.** H2 and H3 use bootstrap p-values with Holm correction. The minimum detectable difference is $\approx 2.97\, \hat\sigma \sqrt{2/n}$.

---

## 8. Exact references (`src/exact/`), not learning algorithms

**R-opt(P)** maximises the capture probability within $h$ steps against a known Pac-Man policy $\pi_P$:

$$V_h(s) = \max_{\mathbf{a}} \sum_{a^P} \pi_P(a^P \mid s)\,\big[\, C + (1 - C)\, V_{h-1}(s') \,\big], \qquad V_0 \equiv 0.$$

**Discounted optimum** (the learners' objective):

$$U_h(s) = \max_{\mathbf{a}} \mathbb{E}_{a^P}\big[\, C + (1 - C)\, \gamma\, U_{h-1}(s') \,\big].$$

## 9. Simultaneous-game oracle and imitation (`src/exact/sim_table.cpp`, `src/rl/oracle_imit.cpp`)

Not a learning algorithm of the benchmark; a separate, supervised experiment (`results/imit/PROTOCOL.md`).

The P5 table W of section 8 assumes that the ghosts see Pac-Man's move before they reply. In the real game
the moves are simultaneous, so W is not a guaranteed capture time. The guaranteed time is

```
T(s) = 0 if captured;  T(s) = 1 + min over joint ghost actions  max over evader options O(s)  T(next state)
```

with `O(s)` = all legal options (**T_all**, any evader) or the options P5 plays with positive probability
(**T_p5**, the benchmark evader). `W <= T_p5 <= T_all`. The optimal joint actions `A*(s)` are those that attain
the minimum. Measured on the 48 E3 maps (`results/imit/ORACLE.md`): T_p5 is finite from every protocol-R start
on all 24 training and 6 validation maps (at most 85 steps); T_all only on the maze maps.

Imitation: a network is trained to put its probability on `A*(s)`, with the loss
`-log sum_{a in A*(s)} pi(a|s)`. The decentralized model is the Shared network; its joint policy is the
product of the two ghosts' softmaxes, so the loss asks for marginals whose *combination* is optimal. The
joint model outputs 16 joint logits. Both are evaluated by the fraction of states where the greedy joint
action is in `A*(s)` and by full episodes against P5.

### RL initialisation from the imitation model (optional; `results/rlinit/PROTOCOL.md`)

The imitation network gives action logits $\ell(o, a)$, not Q-values. It becomes the start of DQN without
any gradient step and without changing its policy:

1. **Copy.** The body is copied; the advantage head is the logit head ($A = \ell$); the aggregation is the max
   variant of section 5. The greedy policy is then the imitation policy for every $V$ and $\beta$.
2. **Calibrate** (`src/rl/calibrate.cpp`). The start network plays warm-up episodes with $\epsilon = 0.05$. For
   every stored step the real return is $G = \gamma^{\tau}$ (capture $\tau$ steps later) or 0 (timeout). With the
   FC features $f(o)$ and $\Delta_i = A(o_i, a_i) - \max_{b \in \mathcal{L}} A(o_i, b) \le 0$, the model

   $$G \approx \sum_i \big( w^\top f(o_i) + b \big) + \beta \sum_i \Delta_i$$

   is fitted by ridge least squares (normal equations, Cholesky, 80% of the episodes; 20% held out). Then
   $V(o) = w^\top f(o) + b$. By default $\beta$ is the least-squares value clamped to $[0.005 / g,\, 0.05 / g]$,
   $g$ = the median gap between the two largest legal logits. The experiment uses `calib_beta=floor`: $\beta = 0.005 / g$
   by rule (the least-squares $\beta$ turned out to be noise) and only $w$, $b$ are fitted with that $\beta$. So
   $Q_{tot}$ of the start network is the best linear fit of the real returns of its own (slightly noisy) policy.

   The start is exact for the policy but not stable: $V$ and $A$ share the body, the value error (about 0.1)
   is much larger than the action gaps in $Q$ (about 0.005), and Adam makes every parameter step about the
   learning rate whatever $\beta$ is. Fitting the value therefore moves the policy. `freeze_trunk=1` (only the
   heads learn) is the control for this.

Targets used by the arms of the experiment (all with the VDN loss of this section):

* **TD:** the 3-step Double-DQN target above; $a^*$ is the legal argmax of the online advantage.
* **Monte Carlo:** `nstep = H`. Every row of a finished episode then ends at the episode's end, so
  $y = \sum_j \gamma^j r_{t+j}$ with no bootstrap.
* **Oracle (a control, not RL):** $y = \gamma^{\,\text{worst}(s, a_G)}$ if the capture is forced within the remaining
  steps, else 0, where $\text{worst}(s, a_G) = \max_{a_P \in O(s)} T(F(s, a_G, a_P))$ is read from the P5
  simultaneous-game table of section 9 for the stored state and the joint action that was taken.
* **Frozen behaviour (`behavior=`):** the data comes from the imitation model with $\epsilon = 0.05$; the learner
  never acts.
