"""Batched pursuit with a selectable evader. Companion to pursuit._engine.

The archived studies hash pursuit/_engine.pyx, so it stays unchanged. This module
repeats its reset/step contract, including the order of random draws, and swaps in
any evader known to src/exact/opponents.hpp:

  P5            the reference evader used for labels, training and testing
  P5eta:<e>     with probability e per step a uniform legal option, otherwise P5
  P1, P2, P3    uniform random, flee by Manhattan distance, flee by path distance

With "P5" the outcomes must equal those of pursuit._engine for the same moves.
"""
from pathlib import Path
import os
import numpy as np

from libc.stdint cimport uint16_t, uint64_t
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


cdef extern from "sim/pacman.hpp" namespace "pm":
    cdef cppclass PacmanPolicy:
        int act(const Maze&, const State&, Stream&) except +


cdef extern from "exact/opponents.hpp" namespace "pm":
    unique_ptr[PacmanPolicy] make_pacman(const string&, const Maze&, const string&) except +


cdef class Arena:
    """One map and one evader. Reuse the instance across controllers."""
    cdef Maze maze
    cdef StartSet batch
    cdef vector[int] active
    cdef vector[Stream] streams
    cdef unique_ptr[PacmanPolicy] pac
    cdef shared_ptr[GhostTeamPolicy] g4
    cdef readonly str evader

    def __cinit__(self, map_path, str evader="P5"):
        configs = Path(__file__).resolve().parents[2] / "configs"
        self.maze = Maze.load(os.fsencode(map_path))
        self.pac = make_pacman(evader.encode(), self.maze, os.fsencode(configs))
        self.g4 = make_ghost_team(b"G4:0")
        self.evader = evader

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
        """Return active rows (id, evader, pursuer 0, pursuer 1) for a frozen start file."""
        cdef StartSet starts = StartSet.load(os.fsencode(starts_path), self.maze)
        cdef int i
        if starts.k != 2 or starts.ids.empty():
            raise ValueError("Expected a nonempty two-pursuer start set")
        self.batch = starts
        self.active.clear()
        self.streams.clear()
        for i in range(<int>starts.ids.size()):
            self.active.push_back(i)
            self.streams.push_back(Stream(stream_key(b"eval-ties", 0, starts.ids[i])))
        return self._positions()

    def step(self, const int[:] actions):
        """One joint code per active row, or None for G4. Returns rows, captures, timeouts."""
        cdef int i, idx, j, move, n = self.active.size()
        cdef int pair[2]
        cdef StepResult result
        cdef vector[int] remaining
        if n == 0:
            raise RuntimeError("No active episodes. Call reset first.")
        if actions is not None:
            if actions.shape[0] != n:
                raise ValueError("Expected one int32 joint code per active start")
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
                # Two draws per step, as in pursuit._engine.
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
