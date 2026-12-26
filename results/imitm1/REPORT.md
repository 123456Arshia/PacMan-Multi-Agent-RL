# Experiment M1: near-oracle imitation on the 24 training maps. Report

This report reads the measured tables (`TABLES.md`) by the rules that were fixed before the run
(`PROTOCOL.md`). It adds no new run.

Where the numbers come from:

* **[T]** copied from `TABLES.md` (the authoritative tables).
* **[C]** computed for this report from the raw files in this directory
  (`final/*.csv`, `<arm>/dagger_bench.csv`, `<arm>/train_log.csv`, `<arm>/train.txt`,
  `<arm>/dagger.txt`). These are extra breakdowns (per map family, per round and family). The
  protocol did not ask for them; they are descriptions made after the results were seen.

One seed per arm. All rates on the training maps are "on the maps the model was trained on".

Arms: **w0** wide network (1.39M parameters), 60 epochs; **wd** = w0 + 6 DAgger rounds; **wc** =
w0 + the same number of gradient steps on the original states only (control of wd); **b200**
existing network (88k parameters), 200 epochs; **bd** = b200 + 6 DAgger rounds; **bc** = control
of bd.

## 1. Summary

Final evaluation, 200 benchmark starts on each of the 24 training maps against P5 (4,800
episodes per arm) [T, section 1]:

| arm | valid, trained states | valid, held-out novel | valid in own episodes | catch vs P5 | lowest map | maps >= 0.90 | near-oracle |
|---|---|---|---|---|---|---|---|
| w0 | 0.999 | 0.919 | 0.782 | 0.585 | 0.090 | 0 / 24 | no |
| wc | 1.000 | 0.919 | 0.785 | 0.645 | 0.115 | 7 / 24 | no |
| **wd** | 1.000 | 0.924 | **0.915** | **0.921** | 0.545 | 19 / 24 | **no** |
| b200 | 0.993 | 0.880 | 0.718 | 0.482 | 0.090 | 0 / 24 | no |
| bc | 0.999 | 0.879 | 0.724 | 0.519 | 0.080 | 2 / 24 | no |
| bd | 0.953 | 0.893 | 0.812 | 0.710 | 0.120 | 7 / 24 | no |

* **The goal was missed by the fixed rule.** "Near-oracle" needs a valid rate in own episodes of
  at least 0.95 **and** a catch rate of at least 0.90. wd has a catch rate of 0.921 (above the
  threshold) and a valid rate in its own episodes of 0.915 (below it). The verdict is "no".
* **The extension rule said no.** The catch rate of wd on the per-round benchmark rose by 0.018
  in round 6; the rule needed at least 0.02. So wd and wc stayed at 6 rounds.
* **The DAgger states cause the gain, not the extra training.** wd - wc = +0.276 (standard
  error 0.041 over the 24 maps). The control with the same gradient steps gains only +0.060
  over w0 [T, section 2].
* **The wide arm is ahead, and more so with DAgger (description, not a tested cause).**
  w0 - b200 = +0.103 (standard error 0.022), wd - bd = +0.211 (0.030). The arms differ in the
  network and also in the base training, so this run cannot say that size is the cause. The
  existing network loses fit on the original states during DAgger (0.993 -> 0.953) [T].
* **Mazes are the remaining gap.** wd: mazes 0.801, rooms 0.983, open 0.979 (mean catch rate of
  the 8 maps of a family) [C]. The five maps of wd below 0.90 are all mazes [T, section 5].
* **Unseen maps are not helped.** On the 6 validation maps every arm catches P5 in 0.006-0.062
  of the episodes [T, section 6].

## 2. The reading rules and their verdicts

### R1. Does the wide network fit 24 maps?

**Verdict: yes.** w0 has a valid rate of 0.999 on the 345,127 trained states (threshold 0.99)
[T]. On the monitor it first passed 0.99 at epoch 15 of 60 [T, section 3].

### R2. Can the existing network fit 24 maps?

**Verdict by the rule: yes** (first row of the table of R2). b200 has 0.993 on the trained
states, so the rule reads: "the 88k network can fit 24 maps; the 0.93 of the registered run was
training length" [T].

What this verdict hides:

* The fit is just above the line (0.993 against 0.99). The monitor first passed 0.99 at epoch
  165 of 200, and the train loss was still falling (0.0286 -> 0.0239, -16.4% over the last 20
  epochs) [T, section 3]. The wide network reached the same point at epoch 15.
* The fit does not survive more data. In bd the valid rate on the same trained states falls
  from 0.993 to 0.953 over the six DAgger rounds, the train loss stays at 0.16-0.19, and the
  valid rate on the DAgger states themselves is only 0.915 at the end [T, section 4]. The wide
  network holds 1.000 on both sets with the same schedule. With more training alone (bc) the
  existing network goes to 0.999. So the existing network can fit the 345,127 original states,
  but not these plus 485,265 DAgger states at 8 epochs per round. This fits a limit of its
  size. It is not proof: more epochs per round were not tried for it.

### R3. Is the goal reached?

**Verdict: no.** wd: valid rate in own episodes 0.915 (needs >= 0.95), catch rate 0.921 (needs
>= 0.90) [T]. By the protocol no model of an earlier round is picked, and `wd/last.pt` is not
"the model proposed as the starting point for RL" by this rule.

**Extension rule: evaluated, condition not met.** On the per-round benchmark after round 6:
catch 0.922, valid in own episodes 0.917, thresholds not reached, gain of the last round +0.018
(0.017916), below the 0.02 the rule needs. `EXTENSION.txt`: `extend=no` [T]. So no extension
was due and none was run, and the final evaluation was made once, on the 6-round models.

What these two verdicts hide:

* **How close the miss is, and on which side.** wd fails only the valid-rate half. It catches
  P5 in 4,421 of 4,800 episodes [C], and 19 of 24 maps are at 0.90 or more [T]. A non-optimal
  move does not always lose the capture: it can cost time only, and the limit of 100 steps
  leaves room for that.
* **The 4-map result that M1 repeats also missed the valid threshold.** The diagnostics run had
  catch 0.943 and valid 0.947 (`PROTOCOL.md`, section 0). By the M1 rule that is also "no".
* **The mean gain of round 6 hides that the mazes were still rising fast.** Catch rate on the
  per-round benchmark by family, round 5 -> round 6 [C, from `wd/dagger_bench.csv`]:
  mazes 0.741 -> 0.800 (+0.059), rooms 0.988 -> 0.990, open 0.984 -> 0.976. The rooms and open
  maps are at the ceiling, so they pull the mean gain below 0.02 while the family that still
  has a gap gained about three times that. The rule was applied as written; it stopped a run
  whose remaining problem was still improving.
* **R3 cannot say why the goal was missed.** The protocol said so in advance (section 8): wd
  got 300 collection episodes per map against 400 in the 4-map run, and 389,445 DAgger states
  in total [T], which is 16,227 per map or 1.13 times the original states [C] (the 4-map run:
  22,900 per map, 1.6 times). "24 maps are harder" and "the dose was too small" are not
  separated.

### R4. DAgger states or extra training?

**Verdict, wide network: the DAgger states cause the gain (for this seed).** wc is not
near-oracle, and wd - wc = +0.276 with a standard error of 0.041, more than 2 standard errors
[T, section 2].

**Verdict, existing network: the same.** bc is not near-oracle, and bd - bc = +0.191 with a
standard error of 0.038 [T].

The extra training alone: wc - w0 = +0.060 (0.017), bc - b200 = +0.036 (0.013) [T]. Both are
more than 2 standard errors, so the extra training on the original states is not worth
nothing, but it is about a fifth of the DAgger gain. The valid rate in own episodes hardly
moves in the controls (wc 0.785 against w0 0.782; bc 0.724 against b200 0.718) [T].

The per-round tables show the same from round 1 on: the difference wd - wc is +0.132 after one
round and +0.251 to +0.277 from round 2 on [T, section 4].

This answers the open control of the diagnostics. It is one seed: the standard error is over
maps, not over training runs.

### R5. Network size (descriptive)

| comparison | difference in catch rate | standard error |
|---|---|---|
| w0 - b200 (base training) | +0.103 | 0.022 |
| wd - bd (with DAgger) | +0.211 | 0.030 |

[T, section 2]. The two arms also differ in the base training (60 against 200 epochs, final
learning rate 1e-4 against 3e-4) and in the number of threads, and no arm separates the network
size from these. So this is a description; that the size is the cause is a hypothesis. The gap
doubles with DAgger (difference of the two rows, per map: +0.108, standard error 0.040 [C]).
Both networks gain from DAgger (wide +0.336 from w0 to wd, existing +0.228 from b200 to bd;
differences of the catch rates in [T, section 1]), but only the wide one fits the added states
(see R2).

## 3. Picture per map family

Mean catch rate vs P5 over the 8 maps of a family, final evaluation [C, from
`final/<arm>.train.episodes.csv`; the per-map values are in `TABLES.md`, section 5]:

| family | w0 | wc | wd | b200 | bc | bd |
|---|---|---|---|---|---|---|
| maze | 0.283 | 0.304 | 0.801 | 0.219 | 0.234 | 0.481 |
| rooms | 0.759 | 0.837 | 0.983 | 0.650 | 0.693 | 0.866 |
| open | 0.713 | 0.794 | 0.979 | 0.578 | 0.630 | 0.783 |
| all 24 | 0.585 | 0.645 | 0.921 | 0.482 | 0.519 | 0.710 |

Valid rate in own episodes, pooled over the decisions of a family [C]:

| family | w0 | wc | wd | b200 | bc | bd |
|---|---|---|---|---|---|---|
| maze | 0.744 | 0.743 | 0.882 | 0.672 | 0.674 | 0.780 |
| rooms | 0.839 | 0.841 | 0.954 | 0.777 | 0.784 | 0.870 |
| open | 0.783 | 0.800 | 0.935 | 0.723 | 0.737 | 0.808 |

Maps with and without a border do not differ for wd (0.922 against 0.920, 12 maps each) [C].

* **Rooms and open maps are solved in the sense of the catch rate.** All 16 are at 0.935 or
  more for wd; four are at 1.000 [T, section 5]. The rooms family alone also passes the valid
  threshold (0.954); the open family does not (0.935) [C].
* **Mazes carry the gap.** The five maps of wd below 0.90 are `maze_nb_s1001` 0.545,
  `maze_b_s1004` 0.640, `maze_b_s1007` 0.700, `maze_nb_s1004` 0.785 and `maze_b_s1003` 0.880
  [T]. The other three mazes are at 0.910-0.995.
* **DAgger helps the mazes most, and extra training hardly helps them.** wd - wc by family:
  mazes +0.497, rooms +0.146, open +0.185 [C]. The control gains on rooms and open (+0.078,
  +0.082 over w0) and little on mazes (+0.021) [C]. These absolute gains cannot be compared
  across families: rooms and open maps were near the ceiling in the control (0.837 and 0.794),
  so at most 0.163 and 0.206 could be gained there. Relative to the room that was left, DAgger
  closed about 90% on rooms and open maps and about 70% on mazes [C]. So "most" is true for
  the absolute gain only.
* **Mazes rose in every round and had not stopped.** wd, per-round benchmark, rounds 0 to 6
  [C]: 0.265, 0.440, 0.555, 0.661, 0.694, 0.741, 0.800. Rooms and open were at 0.96 after
  round 2.
* **With the existing network DAgger barely moves the hard mazes.** bd: `maze_b_s1004` 0.120,
  `maze_nb_s1001` 0.155, `maze_b_s1007` 0.160 [T].
* Mazes are also where new states of the same map are hardest: the valid rate of wd on the
  novel held-out states is 0.887 on mazes, 0.952 on rooms, 0.934 on open [C, from
  `final/wd.train.states.csv`].

### What kind of gain is it?

Between w0 and wd, on the same maps [T, section 1]:

| measure | w0 | wd |
|---|---|---|
| valid rate on novel held-out states (never trained on, in any round) | 0.919 | 0.924 |
| valid rate in own episodes | 0.782 | 0.915 |

The held-out states are states along oracle paths and uniformly drawn states. The model is
hardly better on those. It is much better on the states it visits itself. So the gain is
coverage of the model's own states, not better generalisation to arbitrary states of the same
maps. In the diagnostics the held-out column was not clean; here held-out positions were kept
out of the DAgger data, so the two columns can be compared. The interpretation is still a
reading of two columns, not a separate test.

## 4. Unseen (validation) maps

Descriptive only, evaluated once, 6 maps, 1,200 episodes per arm [T, section 6]:

| arm | valid, on-trajectory states | valid, uniform states | valid in own episodes | catch vs P5 |
|---|---|---|---|---|
| w0 | 0.651 | 0.738 | 0.558 | 0.053 |
| wc | 0.640 | 0.735 | 0.557 | 0.044 |
| wd | 0.607 | 0.731 | 0.536 | 0.062 |
| b200 | 0.536 | 0.681 | 0.506 | 0.031 |
| bc | 0.537 | 0.679 | 0.505 | 0.012 |
| bd | 0.531 | 0.692 | 0.505 | 0.006 |

* All arms are between 0.006 and 0.062. In episodes [C]: w0 64, wc 53, wd 75, b200 37, bc 15,
  bd 7 captures of 1,200. Most of them are on one map (`open_b_s2001`: 49 of the 75 of wd).
  Both maze maps give 0 or 1 capture in every arm.
* **DAgger on the training maps does not help unseen maps**, the result the protocol expected.
  wd has a slightly higher catch rate than w0 (0.062 against 0.053, 11 episodes) and lower
  valid rates (on-trajectory 0.607 against 0.651; own episodes 0.536 against 0.558). For the
  existing network the catch rate goes down (0.031 -> 0.006). With 6 maps and catches
  concentrated on one map these differences are not reliable in either direction.
* The wide network is somewhat better than the existing one on unseen maps (valid 0.61-0.65
  against 0.53-0.54 on-trajectory), but both are far from useful: a valid rate of about 0.4 is
  what an untrained network gets (`docs/RESEARCH_LOG.md`, entry 20).
* **The existing network gets worse on validation states during its base training.** The
  monitor on the validation states is best at epoch 5 (0.690, `b200/train.txt`) and then
  falls: 0.675 at epoch 15, 0.609 at epoch 200. Over the same epochs the valid rate on the
  trained states rises from 0.878 (epoch 5) over 0.917 (epoch 15) to 0.993 (epoch 200)
  [T, section 3; `b200/train_log.csv`]. That is the measured curve: one monitoring column,
  one seed. "Memorisation" (the longer it trains, the worse it is on new maps) is a hypothesis
  for it, not a tested cause: the learning rate also changes over these epochs, and the fall
  does not go on with more training. bc, with 119,360 more gradient steps on the same states,
  has the same validation rates as b200 (on-trajectory 0.537 against 0.536, uniform 0.679
  against 0.681) [T, section 6]. The wide network does not show the fall: 0.707 at epoch 5
  and 0.687-0.694 from epoch 10 to 60 [T]. It does not improve either.

## 5. Limits

* **One seed per arm.** Standard errors are over the 24 maps. They describe how even a
  difference is across maps, not how it would vary with another training run.
* **Training maps only.** Every "catch rate 0.92" above is on maps the model was trained on.
* **The thresholds are not sharp facts about the game.** 0.95 / 0.90 were taken from the
  earlier experiments. wd is on different sides of the two.
* **Dose and difficulty are confounded** for the miss of R3 (section 2).
* **The control sees the original states more often** than its DAgger run: wc made about 81
  passes over the trained states in the six rounds (28.1M samples / 345,127 [C]), wd 48.
  This favours the control, so it does not weaken R4.
* **Network size is confounded with the base training** (60 against 200 epochs, final learning
  rate 1e-4 against 3e-4) and with the number of threads. "A larger network helps" is a
  hypothesis; measured is only the difference between the two arms.
* **"Capacity limit" of the existing network under DAgger is a reading**, not a test: more
  epochs per round were not tried.
* **The per-family tables and the reading "coverage, not generalisation" were made after the
  results were seen.**
* **Benchmark starts.** They were used after every round for monitoring and for the extension
  rule. So the number of rounds was decided on them (answer: stop at 6). Stopping adds no
  rounds that were chosen on the benchmark, so the optimism that the protocol warned of for an
  extended run does not apply. 13 of the
  4,800 start positions are also positions of trained states, the same in all arms
  (`PROTOCOL.md`, section 8).
* **Validation maps**: 6 maps, 200 episodes each; used for monitoring during the two base
  trainings and for one final evaluation. No decision read them. The 18 test maps were not
  read.
* DAgger keeps duplicate states and leaves out held-out positions (218-597 held-out states
  skipped per round of wd [T]). A model made for later use would not need the second rule.

## 6. Deviations from the protocol

No rule, arm, seed or setting was changed. The differences are in the conduct of the run:

* **No interruption.** One runner start (`runner_invocations.txt`), `resumes=0` in all six
  arms, no checkpoint fallback [T; `<arm>/train.txt`, `<arm>/dagger.txt`]. So the open point of
  the protocol about identity after a resume with more than one thread does not concern this
  run.
* **Time.** The run took 478 minutes (about 8.0 h; `runs/imitm1/run_main.log`, not in the
  repository) against an estimate of 9-9.5 h. Wall time per arm against the estimate of the
  protocol [T, section 1; `PROTOCOL.md`]:

  | arm | measured, h | estimate, h | |
  |---|---|---|---|
  | w0 | 2.28 | 2.8 | faster |
  | wd | 5.40 | 5.4-6.3 | low end |
  | wc | 5.53 | 5.2-6.1 | inside |
  | b200 | 2.47 | 3.3-3.6 | faster |
  | bd | 1.35 | 1.8-2.1 | faster |
  | bc | 1.45 | 1.7-2.0 | faster |

  The check named in the protocol failed: the first epoch of wd in round 1 took 346 s (5.8
  minutes) against the expected 4.1-4.5 minutes, and it was not only the first epoch. All 24
  epochs of rounds 1-3 took 346-486 s (5.8-8.1 minutes), which is about 1,080-1,300 samples
  per second against the 1,640 assumed (`runs/imitm1/logs/wd.log`, not in the repository;
  samples per epoch from the states in [T, section 4]). In this time the existing chain ran
  next to wd and wc. The protocol said the times would then grow by the same factor. They did
  not, for two reasons. First, the existing chain was faster than estimated and ended after
  about 5.3 h instead of 7.7 h, at the time round 3 of wd ended; rounds 4-6 then ran at
  281-357 s per epoch (about 1,750-2,240 samples per second) and took 43.5-50.3 minutes each
  against 53.3-64.2 minutes for rounds 1-3, although they train more samples [T, section 4].
  Second, wd collected fewer DAgger states than the upper assumption and trained 28.1M
  samples, the low end of the assumed 27-32M [C]. Nothing was changed because of the timing.
* **DAgger states per round.** wd collected 81,328 states in round 1 and 57,018 in round 6;
  rounds 4-6 are slightly below the assumed range of 60,000-95,000 [T].
* **Paths.** The runner was started with `--tables` and `--data` pointing to read-only links
  to the tables and labelled state sets of the imitation experiment (`results/imit`), reached
  through `runs/imitdiag/*_ro` (`runner_invocations.txt`). These are the inputs the protocol
  fixed.
* **Commit lines.** The DAgger and control jobs record another `git_commit` than the base
  trainings, because interim results were committed during the run. The source digest is the
  same in all six arms and `build_matches_source=yes` (`<arm>/train.txt`, `<arm>/dagger.txt`).
  The protocol named this case.
* **Extension.** The extension rule was evaluated and its condition was not met (gain +0.018
  < 0.02). No extension was due and none was run. This is not the case "the rule asks for the
  extension and it is not started" that the protocol names in section 5.
* **Additions in this report** that the protocol did not ask for: the per-family tables, the
  per-round values by family, the capture counts on the validation maps. They are marked [C].

## 7. What follows (proposal; nothing here is done or decided)

1. **RL fine-tuning from the supervised model.** The next milestone step is "use the
   supervised model as the starting point for RL and measure whether fine-tuning improves or
   degrades it". The protocol would have proposed `wd/last.pt` for this only with a
   near-oracle verdict, and the verdict is "no". It can still be tried with wd: a model that
   catches P5 in 0.921 of the episodes on the training maps is a far better start than any RL
   run so far, and the question "does fine-tuning keep, improve or destroy it" can be measured
   from 0.92 as well as from 0.95. This would be a **choice made after seeing the result, not
   an outcome of the rule**, and should be written down as such. Two practical problems must
   be solved first:
   * The imitation network outputs **action logits, not Q-values**. Its greedy action is good,
     but the numbers have no meaning as expected returns, and a TD update would first pull
     them towards the return scale and can destroy the ordering on the way. Options to compare
     in a new protocol: fit the outputs to oracle values first (the tables give the capture
     time of every state, so target values exist); start with a small learning rate and a low
     exploration rate; or use a method that works on action preferences directly.
   * The good model is the **wide** network. The RL runs so far used the 88k network, whose
     best supervised model reaches 0.710 (bd). Either the RL code is made to accept the wide
     network, or the experiment starts from bd and says so.
2. **More DAgger for the mazes.** The mazes rose in every round and by +0.059 in the last one.
   More rounds, or more starts per round on the maze maps, is the direct test of "the dose was
   too small". It needs its own short protocol (the M1 extension rule said no, so this would
   be a new experiment, not a continuation under M1), and a second seed.
3. **Unseen maps are not solved and are a different question.** Near-oracle behaviour on 24
   known maps does not carry over to 6 new ones (0.006-0.062), and DAgger on the known maps
   does not change that. This is about what the network represents and how many maps it sees
   (more training maps, a layout-aware input or network), not about more training on the
   same maps.
