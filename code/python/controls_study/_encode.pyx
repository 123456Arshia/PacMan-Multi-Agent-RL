"""Compiled version of pursuit.policy.Graph.encode with identical output.

The 43 features are defined in pursuit/policy.py. This copy only makes them faster.
test_controls.py requires bitwise equality on every layout family.
"""
import numpy as np

from libc.stdint cimport int16_t, int64_t

cdef extern from "features.hpp":
    void joint_features(const int16_t*, const int16_t*, const int64_t*, const int16_t*,
                        int, int, int, int, int, int, int, int, float*) nogil


cdef class Encoder:
    """Drop-in replacement for the encode method of a pursuit.policy.Graph."""
    cdef readonly object graph
    cdef readonly object distance
    cdef const int16_t[:, ::1] d, links
    cdef const int64_t[::1] deg
    cdef const int16_t[::1] junction

    def __init__(self, graph):
        self.graph = graph
        self.distance = graph.distance
        self.d = np.ascontiguousarray(graph.distance, dtype=np.int16)
        self.links = np.ascontiguousarray(graph.neighbors, dtype=np.int16)
        self.deg = np.ascontiguousarray(graph.degree, dtype=np.int64)
        self.junction = np.ascontiguousarray(graph.junctions, dtype=np.int16)

    def encode(self, positions):
        cdef const int[:, :] pos = np.asarray(positions, dtype=np.int32)
        cdef int i, j, c, m, p, a, b, x, y, n = self.d.shape[0], rows = pos.shape[0]
        cdef int safe_before, zero_before
        out = np.zeros((rows, 16, 43), dtype=np.float32)
        legal = np.zeros((rows, 16), dtype=bool)
        cdef float[:, :, ::1] f = out
        cdef unsigned char[:, ::1] ok = legal.view(np.uint8)
        with nogil:
            for i in range(rows):
                p, a, b = pos[i, 0], pos[i, 1], pos[i, 2]
                safe_before = zero_before = 0
                for c in range(n):
                    m = min(self.d[a, c], self.d[b, c]) - self.d[p, c]
                    safe_before += m > 0
                    zero_before += m >= 0
                for j in range(16):
                    x, y = self.links[a, j & 3], self.links[b, j >> 2]
                    if x < 0 or y < 0:
                        continue
                    ok[i, j] = 1
                    joint_features(&self.d[0, 0], &self.links[0, 0], &self.deg[0], &self.junction[0],
                                   n, safe_before, zero_before, p, a, b, x, y, &f[i, j, 0])
        return out, legal
