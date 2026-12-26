# Test split of the matched-controls study

36 maps, six for each combination of family (maze, rooms, open arena) and boundary (bordered, wrapping). They come from the **same three generators** as the training maps, with new seeds. They test transfer to new instances of familiar layout types. They say nothing about other kinds of maze.

The [driver](../../scripts/controls_maps.py) keeps the generator, solver filters and start sampler of the [horizon split](../horizon/README.md). Each stratum draws from three disjoint blocks of generator seeds and keeps the first two eligible maps per block. 36 of 37 candidates qualified. The rejected map exceeded the order-b limit of 90 moves. No controller's score influences selection. The accepted graphs have 137–255 cells. P5 can be caught within 89 moves from all 249,187,798 eligible starts.

| Block | Maze b / nb | Rooms b / nb | Open b / nb |
|---|---|---|---|
| 1 | 7001– / 7101– | 7201– / 7301– | 7401– / 7501– |
| 2 | 7601– / 7701– | 7801– / 7901– | 8001– / 8101– |
| 3 | 8201– / 8301– | 8401– / 8501– | 8601– / 8701– |

Every map differs in graph shape from the other 35 and from all 204 earlier maps. The study plays the first 100 of the 200 frozen starts on each map.

```bash
python3 -B -E -S scripts/controls_maps.py --check
```

- [Test list](test_set.txt) · [Candidates](CANDIDATES.csv) · [Statistics](STATS.csv) · [Oracle rollouts](oracle/) · [Checksums](SHA256SUMS)
- [Guarantees against P5 and against any evader](../../results/controls/guarantees.csv)
