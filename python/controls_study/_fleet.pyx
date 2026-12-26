"""Python interface to fleet.hpp. Every heavy call releases the interpreter lock."""
from pathlib import Path
import os
import numpy as np

from libc.stdint cimport int32_t, uint8_t
from libcpp cimport bool as cppbool
from libcpp.memory cimport shared_ptr, unique_ptr
from libcpp.string cimport string
from libcpp.vector cimport vector


cdef extern from "sim/maze.hpp" namespace "pm":
    cdef cppclass Maze:
        pass


cdef extern from "sim/startset.hpp" namespace "pm":
    cdef cppclass StartSet:
        vector[int] ids
        @staticmethod
        StartSet load(const string&, const Maze&) except + nogil


cdef extern from "sim/pacman.hpp" namespace "pm":
    cdef cppclass PacmanPolicy:
        pass


cdef extern from "exact/forced_table.hpp" namespace "pm":
    cdef cppclass ForcedTable:
        pass


cdef extern from "exact/opponents.hpp" namespace "pm":
    unique_ptr[PacmanPolicy] make_pacman(const string&, const Maze&,
                                         shared_ptr[const ForcedTable]) except +


cdef extern from "fleet.hpp" namespace "fleet":
    cdef cppclass CWorld "fleet::World":
        CWorld(const string&, const string&) except + nogil
        Maze maze
        shared_ptr[const ForcedTable] table
        int n
    cdef cppclass CFleet "fleet::Fleet":
        CFleet(int, int) except +
        void assign(int, shared_ptr[const CWorld], shared_ptr[PacmanPolicy], const StartSet&,
                    int, cppbool) except +
        void restrict(const int32_t*) except +
        int lanes()
        int rows()
        void layout(int32_t*, int32_t*, int32_t*)
        void encode(float*, float*) except + nogil
        void step(const int32_t*, uint8_t*) except + nogil


cdef extern from *:
    """
    #include <memory>
    template <class T> std::shared_ptr<const T> freeze(T* p) { return std::shared_ptr<const T>(p); }
    template <class T> std::shared_ptr<T> share(std::unique_ptr<T> p) { return std::shared_ptr<T>(std::move(p)); }
    """
    shared_ptr[const CWorld] freeze(CWorld*)
    shared_ptr[PacmanPolicy] share(unique_ptr[PacmanPolicy])


cdef class Starts:
    """One frozen start file, parsed for its map."""
    cdef StartSet data

    @property
    def ids(self):
        return np.array(self.data.ids, dtype=np.int64)


cdef class World:
    """One map with its P5 table. Building the table takes a few seconds on one core."""
    cdef shared_ptr[const CWorld] data
    cdef dict evaders

    def __cinit__(self, map_path):
        cdef string path = os.fsencode(map_path)
        cdef string configs = os.fsencode(Path(__file__).resolve().parents[2] / "configs")
        cdef CWorld* raw
        with nogil:
            raw = new CWorld(path, configs)
        self.data = freeze(raw)
        self.evaders = {}

    def starts(self, path):
        cdef Starts out = Starts()
        cdef string name = os.fsencode(path)
        with nogil:
            out.data = StartSet.load(name, self.data.get().maze)
        return out


cdef class Fleet:
    """Lanes of episodes. Rows of all active episodes are packed in lane order."""
    cdef unique_ptr[CFleet] data

    def __cinit__(self, int lanes, int threads=1):
        self.data.reset(new CFleet(lanes, threads))

    def assign(self, int lane, World world, Starts starts, int count=-1, str evader="P5", bint scripted=False):
        cdef shared_ptr[PacmanPolicy] policy = share(
            make_pacman(evader.encode(), world.data.get().maze, world.data.get().table))
        self.data.get().assign(lane, world.data, policy, starts.data,
                               <int>starts.data.ids.size() if count < 0 else count, scripted)

    def restrict(self, const int32_t[::1] counts):
        if counts.shape[0] != self.data.get().lanes():
            raise ValueError("Expected one count per lane")
        self.data.get().restrict(&counts[0])

    @property
    def rows(self):
        return self.data.get().rows()

    def layout(self):
        """Active rows per lane, then each row's slot and its three positions."""
        counts = np.empty(self.data.get().lanes(), np.int32)
        slots = np.empty(max(1, self.rows), np.int32)
        cells = np.empty((max(1, self.rows), 3), np.int32)
        cdef int32_t[::1] c = counts, s = slots
        cdef int32_t[:, ::1] p = cells
        self.data.get().layout(&c[0], &s[0], &p[0, 0])
        return counts, slots[:self.rows], cells[:self.rows]

    def encode(self, float[:, :, ::1] features):
        """Write the features of all active rows and return their shaping potentials."""
        if features.shape[0] < self.rows or features.shape[1] != 16 or features.shape[2] != 43:
            raise ValueError("Feature buffer too small")
        potential = np.empty(max(1, self.rows), np.float32)
        cdef float[::1] phi = potential
        cdef CFleet* fleet = self.data.get()
        if self.rows:
            with nogil:
                fleet.encode(&features[0, 0, 0], &phi[0])
        return potential[:self.rows]

    def step(self, const int32_t[::1] actions):
        """Move every episode. Return 0 (continues), 1 (capture) or 2 (timeout) per row."""
        cdef int n = self.rows
        if n == 0 or actions.shape[0] != n:
            raise ValueError("Expected one int32 joint code per active row")
        outcome = np.empty(n, np.uint8)
        cdef uint8_t[::1] out = outcome
        cdef CFleet* fleet = self.data.get()
        with nogil:
            fleet.step(&actions[0], &out[0])
        return outcome
