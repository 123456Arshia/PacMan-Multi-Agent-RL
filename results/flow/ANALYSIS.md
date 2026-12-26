# Does flow matching improve two-agent pursuit?

**Imitation-initialized flow captured the evader in 59.71% of episodes.** The matched QR-DQN controller reached 62.24%. The observed difference was −2.53 percentage points, with an exploratory 95% paired interval of −6.60 to +1.54 points across ten training seeds. The evidence does not establish a flow advantage. Imitation initialization itself helped flow on every seed and every layout.

[Paired report](REPORT.md) · [Protocol](PROTOCOL.md) · [Model](../../python/flow_study/model.py) · [Reproduction guide](../../docs/FLOW.md) · [Checkpoints](models/)

![Ten capture rates per controller and the difference between warm flow and warm QR-DQN on every map. Flow led on the four rooms and one open map.](capture.png)

## The experiment

The two pursuers share a central graph network. Each node represents a legal pair of moves. Two node updates compare choices that change one pursuer's move. Each action gets a learned velocity field. Four integration steps transport 16 Gaussian starting values into predicted team returns. The controller picks the legal action with the highest mean. The [training objective](../../docs/FLOW.md) matches velocities to sampled Bellman targets. Only the warm version uses previously trained imitation weights.

Flow and QR-DQN each use 10,816 parameters, 122,880 environment transitions and 1,920 optimizer updates per run. Flow also clips nonterminal targets to a global shaped-return range. Equal update counts allow different computational costs. Each warm model inherits a supervised teacher trained on 85,997 examples. The imitation policy uses a penalty for repeated choices. The RL policies act greedily, so the comparison with imitation includes a difference in how decisions are made.

We trained 20 new models and evaluated them in 48,000 episodes against the scripted minimax evader P5. All 20 checkpoints were frozen before the first benchmark rollout. We matched each model to archived [Phase 2](../phase2/ANALYSIS.md) controls using seed, map and starting position. The same 2,400 unique starts appear in every run. The maps were held out from training, and their earlier scores were known when designing this extension. This is a retrospective comparison.

| Joint-action GNN | Random initialization | Imitation initialization |
|---|---:|---:|
| Scalar Double DQN | 49.55% ± 4.45 | 60.24% ± 3.33 |
| QR-DQN | 49.03% ± 3.65 | **62.24% ± 5.24** |
| Flow matching | 40.99% ± 14.82 | 59.71% ± 5.47 |

Each entry shows mean capture and sample SD in percentage points across ten seeds. Graph imitation alone reached 66.29% ± 1.74 and scripted G4 caught 492 of 2,400 starts (20.50%). The primary interval uses the ten paired rate differences and a Student t critical value with nine degrees of freedom. It describes seed uncertainty conditional on these maps. It excludes uncertainty about sampling new maps.

## Where the difference came from

**Warm flow versus warm QR-DQN.** Flow gained 2,410 captures on starts where QR-DQN failed and lost 3,017 where QR-DQN succeeded. The resulting deficit of 607 captures included a deficit of 514 on mazes, a gain of 131 on rooms and a deficit of 224 on open layouts. Flow led on all four room maps, one open map and three training seeds. The room gains ranged from 0.45 to 3.05 points. Four layouts per family leave the family effect uncertain. Against warm Double DQN, flow trailed by 0.53 points and won five seeds.

**Training stability.** Imitation increased mean flow capture by 18.72 points. The weakest [random run, seed 1](train/gnn_flow_s1.csv), recorded only 31 captures in training, compared with 253–402 in the other nine random runs. It then won 8 of 2,400 episodes (0.33%) and failed on all room and open starts. Its [warm counterpart](train/gnn_warm_flow_s1.csv) won 1,348 (56.17%). All ten runs remain in the main results. As a sensitivity check only, removing seed 1 from both conditions gives 45.50% from scratch and a 14.60-point warm advantage. The cause of the weak run remains unresolved.

**Action quality.** From scratch, flow chose an oracle-optimal move on 65.91% of decisions and QR-DQN on 66.02%. Their capture rates differed by 8.05 points. The weakest flow seed still chose an optimal move 56.43% of the time, with repeated states on 30.43% of decisions. These are on-policy measurements. A controller can accumulate many optimal actions in long failed episodes, and different controllers encounter different states.

[Paired differences](paired.csv) · [Individual seeds](by_seed.csv) · [Map and seed counts](by_map_seed.csv) · [Episodes](test_episodes.csv)

## Did the flow predict the returns it earned?

For each initial action we saved 16 unshaped return predictions. The realized discounted return was zero for a timeout or 0.99 raised to the number of moves before capture. The smallest positive return was about 0.370. Returns strictly between zero and this level cannot occur.

| Initial-action diagnostic | Random flow | Warm flow |
|---|---:|---:|
| Mean predicted return | 0.324 | 0.465 |
| Mean realized return | 0.255 | 0.371 |
| Empirical CRPS, lower is better | 0.251 | 0.232 |
| CRPS for a point at the same mean | 0.325 | 0.295 |
| Coverage of the central 80% interval | 14.21% | 29.14% |
| Predictions in the gap between zero and 0.370 | 52.30% | 29.71% |
| Predictions outside [0, 1] | 5.25% | 0.87% |

Both distributions scored better than a point at their own mean. Both overpredicted returns and their intervals covered far fewer outcomes than the nominal 80%. The flow assigns substantial mass to impossible returns. Each forecast has only one observed outcome for its policy and start. These scores describe aggregate behavior and cannot establish state-by-state calibration or compare the forecast quality of QR-DQN, whose particles were absent from the Phase 2 archive.

In a [separate synthetic diagnostic](toy.csv), a hypothetical action gives equal probability to timeout and capture on step 36. Fitting the velocity grid directly by least squares gave a mean of 0.304 against the exact 0.352. Increasing integration from four to 64 steps gave 0.295. The grid and matching objective can introduce error even when the endpoint law is known. This test does not identify the cause of the observed policy gap.

[Forecast summary](forecasts_summary.csv) · [All 768,000 particles, compressed CSV](https://github.com/123456Arshia/PacMan-Multi-Agent-RL/releases/download/v2.0.0/flow-forecasts.csv.gz) · [Scoring code](../../scripts/flow_forecasts.py)

To restore the particle file locally, run `python3 scripts/fetch_forecasts.py --study flow` from the repository root.

## Follow-up experiment

The [hybrid comparison](../hybrid/ANALYSIS.md) tested a separate timeout probability and conditional distribution over capture times 1–100. It stored forecasts from all three methods on a fresh set of layouts. The [later finite-horizon study](../horizon/ANALYSIS.md) tested which individual changes improved capture.

## Audit trail

Colab Pro ran eight CPU workers on the high-memory setting with Python 3.13.18, PyTorch 2.14.1+cpu and NumPy 2.4.6. Training took 6.3 minutes and evaluation 1.4 minutes, excluding setup. The downloaded archive matched Colab's SHA-256 of `ffe0696af989403bbc847b745cdbf3af533ecc4561712f20fef6aa0f166004c5`. All 20 checkpoints loaded with finite tensors. The verifier checked model and input hashes, teacher identity, training schedules, shared start streams, G4 replay, oracle times, episode coverage and all 48,000 forecasts.

Two [local replays](mac_replay.csv) of seed 0 on the first maze agreed with each other. Relative to Colab, 17 of 400 episode records differed in at least one field and three changed capture outcome. The largest initial particle difference was 0.000000149. We have not isolated the cause. All headline rates use the original Colab episodes.

[Run metadata](run.json) · [Frozen artifacts](frozen.json) · [Checksums](SHA256SUMS) · [Runtime log](runtime.txt) · [Replay script](../../scripts/flow_replay.py)
