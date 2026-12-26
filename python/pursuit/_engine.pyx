"""Batched Python interface to the repository simulator and validation opponent."""
from pathlib import Path
import os
import numpy as np

from libc.stdint cimport uint8_t, uint16_t, uint64_t
from libcpp cimport bool as cppbool
from libcpp.memory cimport shared_ptr, unique_ptr
from libcpp.string cimport string
from libcpp.vector cimport vector


cdef extern from "sim/maze.hpp" namespace "pm":
    cdef cppclass Maze:
        @staticmethod
        Maze load(const string&) except +
        int n()
        int neighbor(int, int)
        uint16_t dist(int, int)


cdef extern from "sim/rng.hpp" namespace "pm":
    cdef cppclass Stream:
        Stream(uint64_t)
        double uniform01()
    uint64_t stream_key(const char*, uint64_t, uint64_t)


cdef extern from "sim/game.hpp" namespace "pm":
    cdef cppclass State:
        int pac
        int ghost[4]
        int k
    cdef cppclass StepResult:
        State next
        cppbool captured
        cppbool timeout
    StepResult advance "pm::step"(const Maze&, const State&, int, const int*, int) except +


cdef extern from "sim/startset.hpp" namespace "pm":
    cdef cppclass StartSet:
        int k
        vector[int] ids
        vector[State] starts
        @staticmethod
        StartSet load(const string&, const Maze&) except +


cdef extern from "sim/heuristics.hpp" namespace "pm":
    cdef cppclass GhostTeamPolicy:
        void act(const Maze&, const State&, Stream&, int*) except +
    shared_ptr[GhostTeamPolicy] make_ghost_team(const char*) except +


cdef extern from "exact/forced_table.hpp" namespace "pm":
    cdef cppclass ForcedTable:
        pass
    string forced_table_golden_path(const string&, const Maze&) except +
    shared_ptr[const ForcedTable] load_or_build_forced_table(
        const Maze&, const string&, cppbool, int) except +


cdef extern from "exact/p5.hpp" namespace "pm":
    cdef cppclass P5Policy:
        P5Policy(shared_ptr[const ForcedTable]) except +
        int act(const Maze&, const State&, Stream&) except +
        const ForcedTable& table()
    uint8_t p5_support(const Maze&, const ForcedTable&, const State&) except +


cdef extern from "exact/sim_table.hpp" namespace "pm":
    cdef enum class EvaderSet:
        P5
    cdef cppclass SimTable:
        @staticmethod
        SimTable load(const string&, const Maze&, EvaderSet) except +
    cdef cppclass JointEval:
        int T
        uint16_t optimal
    string sim_table_cache_path(const string&, const Maze&, EvaderSet) except +
    JointEval sim_joint_eval(const Maze&, const SimTable&, const State&, uint8_t) except +


cdef class Layout:
    """One graph. The P5 table is created on first reset and reused across policies."""
    cdef Maze maze
    cdef StartSet batch
    cdef vector[int] active
    cdef vector[Stream] streams
    cdef unique_ptr[P5Policy] pac
    cdef shared_ptr[GhostTeamPolicy] g4

    def __cinit__(self, map_path):
        self.maze = Maze.load(os.fsencode(map_path))

    def graph(self):
        """Return copies of neighbours in action order and all-pairs distances."""
        cdef int n = self.maze.n(), i, j
        neighbors = np.empty((n, 4), dtype=np.int16)
        distances = np.empty((n, n), dtype=np.int16)
        cdef short[:, :] links = neighbors, dist = distances
        for i in range(n):
            for j in range(4):
                links[i, j] = self.maze.neighbor(i, j)
            for j in range(n):
                dist[i, j] = self.maze.dist(i, j)
        return neighbors, distances

    cdef object _positions(self):
        cdef int i, idx, n = self.active.size()
        rows = np.empty((n, 4), dtype=np.int32)
        cdef int[:, :] out = rows
        for i in range(n):
            idx = self.active[i]
            out[i, 0] = self.batch.ids[idx]
            out[i, 1] = self.batch.starts[idx].pac
            out[i, 2] = self.batch.starts[idx].ghost[0]
            out[i, 3] = self.batch.starts[idx].ghost[1]
        return rows

    def reset(self, starts_path):
        """Load the frozen starts and return active (id, evader, pursuer 0, pursuer 1)."""
        cdef StartSet starts = StartSet.load(os.fsencode(starts_path), self.maze)
        cdef int i
        cdef string golden
        if starts.k != 2 or starts.ids.empty():
            raise ValueError("Expected a nonempty two-pursuer start set")
        if self.pac.get() == NULL:
            configs = Path(__file__).resolve().parents[2] / "configs"
            golden = forced_table_golden_path(os.fsencode(configs), self.maze)
            self.pac.reset(new P5Policy(load_or_build_forced_table(self.maze, golden, False, 1)))
            self.g4 = make_ghost_team(b"G4:0")
        self.batch = starts
        self.active.clear()
        self.streams.clear()
        for i in range(<int>starts.ids.size()):
            self.active.push_back(i)
            self.streams.push_back(Stream(stream_key(b"eval-ties", 0, starts.ids[i])))
        return self._positions()

    def restrict_batch(self, int count):
        """Keep a prefix for a partial final interaction batch in budgeted training."""
        if count < 1 or count > <int>self.active.size():
            raise ValueError("Invalid active prefix")
        self.active.resize(count)

    def step(self, const int[:] actions):
        """One joint code per active row, or None for G4. Returns active rows, captures, timeouts."""
        cdef int i, idx, j, move, n = self.active.size()
        cdef int pair[2]
        cdef StepResult result
        cdef vector[int] remaining
        if n == 0:
            raise RuntimeError("No active episodes. Call reset first.")
        if actions is not None:
            if actions.shape[0] != n:
                raise ValueError("Expected one int32 joint code per active start")
            # Reject bad input before changing any stream or episode.
            for i in range(n):
                idx = self.active[i]
                j = actions[i]
                if (j < 0 or j > 15 or
                        self.maze.neighbor(self.batch.starts[idx].ghost[0], j & 3) < 0 or
                        self.maze.neighbor(self.batch.starts[idx].ghost[1], j >> 2) < 0):
                    raise ValueError(f"Illegal joint action {j} at row {i}")
        captured, timed_out = [], []
        for i in range(n):
            idx = self.active[i]
            move = self.pac.get().act(self.maze, self.batch.starts[idx], self.streams[idx])
            if actions is None:
                self.g4.get().act(self.maze, self.batch.starts[idx], self.streams[idx], pair)
            else:
                # ImitEvalPolicy consumes one exploration draw per slot even at epsilon zero.
                self.streams[idx].uniform01()
                self.streams[idx].uniform01()
                pair[0] = actions[i] & 3
                pair[1] = actions[i] >> 2
            result = advance(self.maze, self.batch.starts[idx], move, pair, 100)
            if result.captured:
                captured.append(self.batch.ids[idx])
            elif result.timeout:
                timed_out.append(self.batch.ids[idx])
            else:
                self.batch.starts[idx] = result.next
                remaining.push_back(idx)
        self.active.swap(remaining)
        return self._positions(), captured, timed_out

    def audit(self, cache_path, const int[:, :] positions):
        """After evaluation only, read T and optimal-action masks from an existing P5 cache."""
        cdef string path = os.fsencode(cache_path)
        cdef SimTable table
        cdef State s
        cdef JointEval score
        cdef int i, n = self.maze.n()
        if self.pac.get() == NULL or not self.active.empty():
            raise RuntimeError("Complete all episodes before auditing decisions")
        if positions is None or positions.shape[1] != 3:
            raise ValueError("Expected int32 positions with three columns")
        if os.path.isdir(cache_path):
            path = sim_table_cache_path(path, self.maze, EvaderSet.P5)
        table = SimTable.load(path, self.maze, EvaderSet.P5)
        scores = np.empty((positions.shape[0], 2), dtype=np.int32)
        cdef int[:, :] out = scores
        s.k = 2
        for i in range(positions.shape[0]):
            s.pac, s.ghost[0], s.ghost[1] = positions[i, 0], positions[i, 1], positions[i, 2]
            if not (0 <= s.pac < n and 0 <= s.ghost[0] < n and 0 <= s.ghost[1] < n
                    and s.pac != s.ghost[0] and s.pac != s.ghost[1]):
                raise ValueError(f"Invalid nonterminal position at row {i}")
            score = sim_joint_eval(self.maze, table, s,
                                   p5_support(self.maze, self.pac.get().table(), s))
            out[i, 0] = score.T
            out[i, 1] = score.optimal
        return scores
