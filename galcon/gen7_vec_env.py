"""High-throughput lockstep vectorized environment pool for Gen 7 GPU-batched self-play RL.

Uses native C++17 ``SimState`` handles and ``SimBatchPool`` multi-threaded batch extraction &
stepping when ``HAS_FAST_SIM_CPP`` is True, and transparently falls back to an exact Python
``GalconSim`` backend when compiled C++ is unavailable (preserving identical tensor layouts
and numerical parity across both backends).
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from galcon.fast_sim_cpp import HAS_FAST_SIM_CPP, FastGalconCppSim, SimBatchPool, _LIB
from galcon.gen7_model import (
    GEN7_GLOB_DIM,
    GEN7_MAX_FLEETS,
    GEN7_TOKEN_DIM,
    extract_gen7_state,
)
from galcon.sim import NEUTRAL_SHIPS_MAX, GalconSim, Order, RedirOrder, SendOrder, generate_galcon_map


def gen7_potential(sim: GalconSim, player: int) -> float:
    """Antisymmetric ship+production potential matching C++ ``sim_potential_cpp`` exactly."""
    opp = 2 if player == 1 else 1
    ms = float(sim.total_ships(player))
    es = float(sim.total_ships(opp))
    mp = float(sim.total_production(player))
    ep = float(sim.total_production(opp))
    sa = (ms - es) / max(30.0, ms + es)
    pa = (mp - ep) / max(40.0, mp + ep)
    return 0.45 * sa + 0.55 * pa


@dataclass
class EnvSpec:
    """Configuration for a single Galcon episode inside ``Gen7VecEnv``."""

    seed: int
    num_planets: int = 26
    width: float = 618.0
    height: float = 412.0
    max_ticks: int = 240
    allow_redirect: bool = True
    symmetric: bool = True
    neutral_ships_max: int = NEUTRAL_SHIPS_MAX

    @property
    def map_diag(self) -> float:
        return max(1.0, math.hypot(max(1.0, float(self.width)), max(1.0, float(self.height))))


def make_env_spec(
    seed: int,
    *,
    is_s16: bool = False,
    is_s20: bool = False,
    allow_redirect: bool = True,
    max_ticks: int = 240,
) -> EnvSpec:
    if is_s16:
        return EnvSpec(
            seed=int(seed),
            num_planets=16,
            width=480.0,
            height=320.0,
            max_ticks=int(max_ticks),
            allow_redirect=bool(allow_redirect),
            symmetric=True,
        )
    if is_s20:
        return EnvSpec(
            seed=int(seed),
            num_planets=20,
            width=542.0,
            height=361.0,
            max_ticks=int(max_ticks),
            allow_redirect=bool(allow_redirect),
            symmetric=True,
            neutral_ships_max=35,  # match eval_arena_elo standard20 ladder (ns0-35)
        )
    return EnvSpec(
        seed=int(seed),
        num_planets=26,
        width=618.0,
        height=412.0,
        max_ticks=int(max_ticks),
        allow_redirect=bool(allow_redirect),
        symmetric=True,
    )


def _compute_initial_mirrors(sim: GalconSim) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    w = float(sim.width)
    h = float(sim.height)
    out: List[Tuple[int, int]] = []
    for pl in (1, 2):
        best_prod = -1.0
        bx, by = 0.0, 0.0
        for p in sim.planets.values():
            if p.owner == pl and p.production > best_prod:
                best_prod = float(p.production)
                bx, by = float(p.x), float(p.y)
        out.append((1 if bx > w * 0.5 else 0, 1 if by > h * 0.5 else 0))
    return out[0], out[1]


class Gen7VecEnv:
    """Lockstep vectorized batch of ``n_envs`` Galcon games with zero-copy C++ extraction & stepping.

    Layout convention for all extracted batch observations (``N`` items, typically ``2 * n_envs``):
    - Planet slots occupy ``[0 .. max_p - 1]`` (padded slots masked out in ``tok_mask`` & ``planet_mask``).
    - Fleet slots occupy ``[max_p .. max_p + cur_max_f - 1]`` (where ``cur_max_f <= max_f`` is
      trimmed dynamically per tick to avoid wasted attention FLOPs on empty fleet slots).
    - ``ftgt`` stores exact planet slot indices in ``[0 .. p_cnt - 1]`` (or ``-1`` for planets/padding).
    """

    def __init__(
        self,
        n_envs: int,
        *,
        max_p: int = 26,
        max_f: int = GEN7_MAX_FLEETS,
        n_threads: int = 8,
        use_cpp: Optional[bool] = None,
    ) -> None:
        self.n_envs = max(1, int(n_envs))
        self.max_p = max(1, int(max_p))
        self.max_f = max(1, int(max_f))
        self.max_t = self.max_p + self.max_f
        self.use_cpp = bool(HAS_FAST_SIM_CPP) if use_cpp is None else bool(use_cpp and HAS_FAST_SIM_CPP)

        self._pool: Optional[SimBatchPool] = SimBatchPool(n_threads) if self.use_cpp else None
        self._cpp_sims: List[Optional[FastGalconCppSim]] = [None] * self.n_envs
        self._py_sims: List[Optional[GalconSim]] = [None] * self.n_envs
        self._specs: List[Optional[EnvSpec]] = [None] * self.n_envs

        # Per-env cached geometry & status arrays
        self.mirror_x = np.zeros((self.n_envs, 2), dtype=np.int32)  # col 0 = p1, col 1 = p2
        self.mirror_y = np.zeros((self.n_envs, 2), dtype=np.int32)
        self.map_diag = np.full(self.n_envs, math.hypot(618.0, 412.0), dtype=np.float32)
        self.fleet_speed = np.full(self.n_envs, 40.0, dtype=np.float32)
        self.allow_redirect = np.ones(self.n_envs, dtype=np.bool_)
        self.num_planets = np.full(self.n_envs, 26, dtype=np.int32)
        self.done = np.ones(self.n_envs, dtype=np.int32)
        self.winner = np.zeros(self.n_envs, dtype=np.int32)
        self.tick = np.zeros(self.n_envs, dtype=np.int32)
        self.phi_p1 = np.zeros(self.n_envs, dtype=np.float64)

        # Pre-allocated contiguous batch extraction buffers for 2 * n_envs (both seats simultaneously)
        cap2 = 2 * self.n_envs
        self._buf_tok = np.zeros((cap2, self.max_t, GEN7_TOKEN_DIM), dtype=np.float32)
        self._buf_coords = np.zeros((cap2, self.max_t, 2), dtype=np.float32)
        self._buf_ftgt = np.full((cap2, self.max_t), -1, dtype=np.int32)
        self._buf_sel_mask = np.zeros((cap2, self.max_t), dtype=np.uint8)
        self._buf_tok_mask = np.zeros((cap2, self.max_t), dtype=np.uint8)
        self._buf_planet_mask = np.zeros((cap2, self.max_p), dtype=np.uint8)
        self._buf_legal_tgt = np.zeros((cap2, self.max_p), dtype=np.uint8)
        self._buf_glob = np.zeros((cap2, GEN7_GLOB_DIM), dtype=np.float32)
        self._buf_raw_ships = np.zeros((cap2, self.max_t), dtype=np.float32)
        self._buf_raw_x = np.zeros((cap2, self.max_t), dtype=np.float32)
        self._buf_raw_y = np.zeros((cap2, self.max_t), dtype=np.float32)
        self._buf_raw_p_rad = np.zeros((cap2, self.max_p), dtype=np.float32)
        self._buf_raw_p_ships = np.zeros((cap2, self.max_p), dtype=np.float32)
        self._buf_raw_p_own_sign = np.zeros((cap2, self.max_p), dtype=np.float32)
        self._buf_f_ids = np.zeros((cap2, self.max_f), dtype=np.int32)
        self._buf_p_cnts = np.zeros(cap2, dtype=np.int32)
        self._buf_f_cnts = np.zeros(cap2, dtype=np.int32)

        # C pointer arrays for zero-allocation ctypes dispatch
        self._c_sim_ptrs = (ctypes.c_void_p * self.n_envs)()
        self._c_ext_ptrs = (ctypes.c_void_p * cap2)()
        self._ext_players = np.empty(cap2, dtype=np.int32)
        self._ext_mx = np.empty(cap2, dtype=np.int32)
        self._ext_my = np.empty(cap2, dtype=np.int32)

        # Pre-allocated step outputs
        self._step_sends_p1 = np.zeros(self.n_envs, dtype=np.int32)
        self._step_redirs_p1 = np.zeros(self.n_envs, dtype=np.int32)
        self._step_sends_p2 = np.zeros(self.n_envs, dtype=np.int32)
        self._step_redirs_p2 = np.zeros(self.n_envs, dtype=np.int32)

    def close(self) -> None:
        for i in range(self.n_envs):
            s = self._cpp_sims[i]
            if s is not None:
                s.close()
                self._cpp_sims[i] = None
            self._py_sims[i] = None
            self._c_sim_ptrs[i] = 0
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> "Gen7VecEnv":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset_env(self, idx: int, spec: EnvSpec) -> None:
        """Reset slot ``idx`` to a fresh symmetric Galcon map configured by ``spec``."""
        i = int(idx)
        if spec.num_planets > self.max_p:
            raise ValueError(f"EnvSpec num_planets={spec.num_planets} exceeds max_p={self.max_p}")
        p_raw = generate_galcon_map(
            seed=int(spec.seed),
            num_planets=int(spec.num_planets),
            width=float(spec.width),
            height=float(spec.height),
            symmetric=bool(spec.symmetric),
            neutral_ships_max=int(spec.neutral_ships_max),
        )
        py_sim = GalconSim(
            p_raw,
            [],
            width=float(spec.width),
            height=float(spec.height),
            max_ticks=int(spec.max_ticks),
            allow_redirect=bool(spec.allow_redirect),
            use_cpp=self.use_cpp,
        )
        m1, m2 = _compute_initial_mirrors(py_sim)
        self.mirror_x[i, 0], self.mirror_y[i, 0] = m1
        self.mirror_x[i, 1], self.mirror_y[i, 1] = m2
        self.map_diag[i] = float(spec.map_diag)
        self.fleet_speed[i] = float(py_sim.fleet_speed)
        self.allow_redirect[i] = bool(spec.allow_redirect)
        self.num_planets[i] = int(spec.num_planets)
        self.done[i] = 0
        self.winner[i] = 0
        self.tick[i] = 0
        self._specs[i] = spec

        old_cpp = self._cpp_sims[i]
        if old_cpp is not None:
            old_cpp.close()
            self._cpp_sims[i] = None

        if self.use_cpp:
            csim = FastGalconCppSim.from_sim(py_sim)
            self._cpp_sims[i] = csim
            self._py_sims[i] = None
            h = csim._require_handle()
            self._c_sim_ptrs[i] = h
            self.phi_p1[i] = float(_LIB.sim_potential_cpp(h, 1)) if _LIB is not None else 0.0
        else:
            self._py_sims[i] = py_sim
            self._c_sim_ptrs[i] = 0
            self.phi_p1[i] = gen7_potential(py_sim, 1)

    def reset_all(self, specs: Sequence[EnvSpec]) -> None:
        if len(specs) != self.n_envs:
            raise ValueError(f"Expected {self.n_envs} EnvSpecs, got {len(specs)}")
        for i, sp in enumerate(specs):
            self.reset_env(i, sp)

    def extract_both_seats(
        self,
        *,
        trim_fleets: bool = True,
        active_indices: Optional[Sequence[int] | np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Extract observations for BOTH Seat 1 (rows ``0..K-1``) and Seat 2 (rows ``K..2K-1``).

        When ``active_indices`` is provided (length ``K <= n_envs``), only those active env slots
        are extracted — finished games incur zero C++ or GPU work.
        """
        if active_indices is None:
            act = np.arange(self.n_envs, dtype=np.int64)
        else:
            act = np.asarray(active_indices, dtype=np.int64)
        K = int(len(act))
        N = 2 * K
        if K == 0:
            return {
                "tok": np.zeros((0, self.max_p, GEN7_TOKEN_DIM), dtype=np.float32),
                "coords": np.zeros((0, self.max_p, 2), dtype=np.float32),
                "ftgt": np.full((0, self.max_p), -1, dtype=np.int32),
                "sel_mask": np.zeros((0, self.max_p), dtype=np.bool_),
                "tok_mask": np.zeros((0, self.max_p), dtype=np.bool_),
                "planet_mask": np.zeros((0, self.max_p), dtype=np.bool_),
                "legal_tgt": np.zeros((0, self.max_p), dtype=np.bool_),
                "glob": np.zeros((0, GEN7_GLOB_DIM), dtype=np.float32),
                "raw_ships": np.zeros((0, self.max_p), dtype=np.float32),
                "raw_x": np.zeros((0, self.max_p), dtype=np.float32),
                "raw_y": np.zeros((0, self.max_p), dtype=np.float32),
                "raw_p_rad": np.zeros((0, self.max_p), dtype=np.float32),
                "raw_p_ships": np.zeros((0, self.max_p), dtype=np.float32),
                "raw_p_own_sign": np.zeros((0, self.max_p), dtype=np.float32),
                "f_ids": np.zeros((0, self.max_f), dtype=np.int32),
                "p_cnts": np.zeros(0, dtype=np.int32),
                "f_cnts": np.zeros(0, dtype=np.int32),
                "map_diag": np.zeros(0, dtype=np.float32),
                "fleet_speed": np.zeros(0, dtype=np.float32),
                "cur_t": np.int32(self.max_p),
                "cur_max_f": np.int32(0),
            }

        if self.use_cpp and _LIB is not None:
            for pos, e in enumerate(act):
                h = self._c_sim_ptrs[int(e)]
                self._c_ext_ptrs[pos] = h
                self._c_ext_ptrs[K + pos] = h
            self._ext_players[:K] = 1
            self._ext_players[K:N] = 2
            self._ext_mx[:K] = self.mirror_x[act, 0]
            self._ext_mx[K:N] = self.mirror_x[act, 1]
            self._ext_my[:K] = self.mirror_y[act, 0]
            self._ext_my[K:N] = self.mirror_y[act, 1]

            pool_h = self._pool.handle if self._pool is not None else 0
            _LIB.sim_extract_gen7_batch(
                pool_h,
                N,
                ctypes.addressof(self._c_ext_ptrs),
                self._ext_players.ctypes.data,
                self._ext_mx.ctypes.data,
                self._ext_my.ctypes.data,
                self.max_p,
                self.max_f,
                self._buf_tok.ctypes.data,
                self._buf_coords.ctypes.data,
                self._buf_ftgt.ctypes.data,
                self._buf_sel_mask.ctypes.data,
                self._buf_tok_mask.ctypes.data,
                self._buf_planet_mask.ctypes.data,
                self._buf_legal_tgt.ctypes.data,
                self._buf_glob.ctypes.data,
                self._buf_raw_ships.ctypes.data,
                self._buf_raw_x.ctypes.data,
                self._buf_raw_y.ctypes.data,
                self._buf_raw_p_rad.ctypes.data,
                self._buf_raw_p_ships.ctypes.data,
                self._buf_raw_p_own_sign.ctypes.data,
                self._buf_f_ids.ctypes.data,
                self._buf_p_cnts.ctypes.data,
                self._buf_f_cnts.ctypes.data,
            )
        else:
            self._buf_tok[:N].fill(0.0)
            self._buf_coords[:N].fill(0.0)
            self._buf_ftgt[:N].fill(-1)
            self._buf_sel_mask[:N].fill(0)
            self._buf_tok_mask[:N].fill(0)
            self._buf_planet_mask[:N].fill(0)
            self._buf_legal_tgt[:N].fill(0)
            self._buf_raw_ships[:N].fill(0.0)
            self._buf_raw_x[:N].fill(0.0)
            self._buf_raw_y[:N].fill(0.0)
            self._buf_raw_p_rad[:N].fill(0.0)
            self._buf_raw_p_ships[:N].fill(0.0)
            self._buf_raw_p_own_sign[:N].fill(0.0)
            self._buf_f_ids[:N].fill(0)

            mp = self.max_p
            for seat_idx, pl in ((0, 1), (1, 2)):
                row_off = seat_idx * K
                for pos, e_raw in enumerate(act):
                    e = int(e_raw)
                    sim = self._py_sims[e]
                    assert sim is not None, f"Env slot {e} has not been reset"
                    r = row_off + pos
                    enc = extract_gen7_state(
                        sim,
                        pl,
                        mirror_x=bool(self.mirror_x[e, seat_idx]),
                        mirror_y=bool(self.mirror_y[e, seat_idx]),
                        max_planets=mp,
                        max_fleets=self.max_f,
                    )
                    pc = len(enc.planet_ids)
                    fc = len(enc.fleet_ids)
                    self._buf_p_cnts[r] = pc
                    self._buf_f_cnts[r] = fc
                    self._buf_tok[r, :pc] = enc.tok[:pc]
                    self._buf_coords[r, :pc] = enc.coords[:pc]
                    self._buf_sel_mask[r, :pc] = enc.sel_mask[:pc].astype(np.uint8)
                    self._buf_tok_mask[r, :pc] = 1
                    self._buf_planet_mask[r, :pc] = 1
                    self._buf_legal_tgt[r, :pc] = enc.legal_targets.astype(np.uint8)
                    self._buf_raw_ships[r, :pc] = enc.raw_ships[:pc]
                    self._buf_raw_x[r, :pc] = enc.raw_x[:pc]
                    self._buf_raw_y[r, :pc] = enc.raw_y[:pc]
                    self._buf_raw_p_rad[r, :pc] = enc.raw_p_rad
                    self._buf_raw_p_ships[r, :pc] = enc.raw_p_ships
                    self._buf_raw_p_own_sign[r, :pc] = enc.raw_p_own_sign
                    if fc > 0:
                        self._buf_tok[r, mp : mp + fc] = enc.tok[pc : pc + fc]
                        self._buf_coords[r, mp : mp + fc] = enc.coords[pc : pc + fc]
                        self._buf_ftgt[r, mp : mp + fc] = enc.ftgt[pc : pc + fc]
                        self._buf_sel_mask[r, mp : mp + fc] = enc.sel_mask[pc : pc + fc].astype(np.uint8)
                        self._buf_tok_mask[r, mp : mp + fc] = 1
                        self._buf_raw_ships[r, mp : mp + fc] = enc.raw_ships[pc : pc + fc]
                        self._buf_raw_x[r, mp : mp + fc] = enc.raw_x[pc : pc + fc]
                        self._buf_raw_y[r, mp : mp + fc] = enc.raw_y[pc : pc + fc]
                        self._buf_f_ids[r, :fc] = np.asarray(enc.fleet_ids, dtype=np.int32)
                    self._buf_glob[r] = enc.glob

        cur_max_f = int(self._buf_f_cnts[:N].max()) if trim_fleets else self.max_f
        cur_t = self.max_p + cur_max_f
        diag2 = np.concatenate([self.map_diag[act], self.map_diag[act]], axis=0)
        spd2 = np.concatenate([self.fleet_speed[act], self.fleet_speed[act]], axis=0)

        return {
            "tok": np.ascontiguousarray(self._buf_tok[:N, :cur_t, :]),
            "coords": np.ascontiguousarray(self._buf_coords[:N, :cur_t, :]),
            "ftgt": np.ascontiguousarray(self._buf_ftgt[:N, :cur_t]),
            "sel_mask": np.ascontiguousarray(self._buf_sel_mask[:N, :cur_t]).astype(np.bool_),
            "tok_mask": np.ascontiguousarray(self._buf_tok_mask[:N, :cur_t]).astype(np.bool_),
            "planet_mask": self._buf_planet_mask[:N].astype(np.bool_).copy(),
            "legal_tgt": self._buf_legal_tgt[:N].astype(np.bool_).copy(),
            "glob": self._buf_glob[:N].copy(),
            "raw_ships": np.ascontiguousarray(self._buf_raw_ships[:N, :cur_t]),
            "raw_x": np.ascontiguousarray(self._buf_raw_x[:N, :cur_t]),
            "raw_y": np.ascontiguousarray(self._buf_raw_y[:N, :cur_t]),
            "raw_p_rad": self._buf_raw_p_rad[:N].copy(),
            "raw_p_ships": self._buf_raw_p_ships[:N].copy(),
            "raw_p_own_sign": self._buf_raw_p_own_sign[:N].copy(),
            "f_ids": self._buf_f_ids[:N].copy(),
            "p_cnts": self._buf_p_cnts[:N].copy(),
            "f_cnts": self._buf_f_cnts[:N].copy(),
            "map_diag": diag2,
            "fleet_speed": spd2,
            "cur_t": np.int32(cur_t),
            "cur_max_f": np.int32(cur_max_f),
        }

    def step_both_seats(
        self,
        p1_tgt: np.ndarray,   # (K,) int32, -1 for HOLD, 0..p_cnt-1 for target planet slot
        p1_pct: np.ndarray,   # (K,) int32, 0..19
        p1_sel: np.ndarray,   # (K, cur_t) uint8/bool
        p1_fids: np.ndarray,  # (K, max_f) int32
        p1_fcnt: np.ndarray,  # (K,) int32
        p2_tgt: np.ndarray,   # (K,) int32
        p2_pct: np.ndarray,   # (K,) int32
        p2_sel: np.ndarray,   # (K, cur_t) uint8/bool
        p2_fids: np.ndarray,  # (K, max_f) int32
        p2_fcnt: np.ndarray,  # (K,) int32
        *,
        active_indices: Optional[Sequence[int] | np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Execute both seats' Gen 7 actions and advance the ``K`` active envs by 1 tick in parallel."""
        if active_indices is None:
            act = np.arange(self.n_envs, dtype=np.int64)
        else:
            act = np.asarray(active_indices, dtype=np.int64)
        K = int(len(act))
        if K == 0:
            return {
                "done": np.zeros(0, dtype=np.int32),
                "winner": np.zeros(0, dtype=np.int32),
                "tick": np.zeros(0, dtype=np.int32),
                "phi_p1": np.zeros(0, dtype=np.float64),
                "sends_p1": np.zeros(0, dtype=np.int32),
                "redirs_p1": np.zeros(0, dtype=np.int32),
                "sends_p2": np.zeros(0, dtype=np.int32),
                "redirs_p2": np.zeros(0, dtype=np.int32),
            }

        cur_t = int(p1_sel.shape[1])
        cur_f = cur_t - self.max_p

        p1_tgt_c = np.ascontiguousarray(p1_tgt, dtype=np.int32)
        p1_pct_c = np.ascontiguousarray(p1_pct, dtype=np.int32)
        p1_sel_c = np.ascontiguousarray(p1_sel, dtype=np.uint8)
        p1_fids_c = np.ascontiguousarray(p1_fids, dtype=np.int32)
        p1_fcnt_c = np.ascontiguousarray(p1_fcnt, dtype=np.int32)
        p2_tgt_c = np.ascontiguousarray(p2_tgt, dtype=np.int32)
        p2_pct_c = np.ascontiguousarray(p2_pct, dtype=np.int32)
        p2_sel_c = np.ascontiguousarray(p2_sel, dtype=np.uint8)
        p2_fids_c = np.ascontiguousarray(p2_fids, dtype=np.int32)
        p2_fcnt_c = np.ascontiguousarray(p2_fcnt, dtype=np.int32)

        out_done = np.zeros(K, dtype=np.int32)
        out_winner = np.zeros(K, dtype=np.int32)
        out_tick = np.zeros(K, dtype=np.int32)
        out_phi_p1 = np.zeros(K, dtype=np.float64)
        out_s1 = np.zeros(K, dtype=np.int32)
        out_r1 = np.zeros(K, dtype=np.int32)
        out_s2 = np.zeros(K, dtype=np.int32)
        out_r2 = np.zeros(K, dtype=np.int32)

        if self.use_cpp and _LIB is not None:
            for pos, e in enumerate(act):
                self._c_ext_ptrs[pos] = self._c_sim_ptrs[int(e)]
            if cur_t < self.max_t:
                s1_full = np.zeros((K, self.max_t), dtype=np.uint8)
                s2_full = np.zeros((K, self.max_t), dtype=np.uint8)
                s1_full[:, :cur_t] = p1_sel_c
                s2_full[:, :cur_t] = p2_sel_c
            else:
                s1_full = p1_sel_c
                s2_full = p2_sel_c

            pool_h = self._pool.handle if self._pool is not None else 0
            _LIB.sim_batch_step_gen7(
                pool_h,
                K,
                ctypes.addressof(self._c_ext_ptrs),
                self.max_p,
                self.max_f,
                p1_tgt_c.ctypes.data,
                p1_pct_c.ctypes.data,
                s1_full.ctypes.data,
                p1_fids_c.ctypes.data,
                p1_fcnt_c.ctypes.data,
                p2_tgt_c.ctypes.data,
                p2_pct_c.ctypes.data,
                s2_full.ctypes.data,
                p2_fids_c.ctypes.data,
                p2_fcnt_c.ctypes.data,
                out_done.ctypes.data,
                out_winner.ctypes.data,
                out_tick.ctypes.data,
                out_phi_p1.ctypes.data,
                out_s1.ctypes.data,
                out_r1.ctypes.data,
                out_s2.ctypes.data,
                out_r2.ctypes.data,
            )
            self.done[act] = out_done
            self.winner[act] = out_winner
            self.tick[act] = out_tick
            self.phi_p1[act] = out_phi_p1
        else:
            mp = self.max_p
            for pos, e_raw in enumerate(act):
                e = int(e_raw)
                sim = self._py_sims[e]
                assert sim is not None
                if sim.done:
                    out_done[pos] = 1
                    out_winner[pos] = int(sim.winner())
                    out_tick[pos] = int(sim.tick)
                    out_phi_p1[pos] = gen7_potential(sim, 1)
                    self.done[e] = 1
                    self.winner[e] = out_winner[pos]
                    self.tick[e] = out_tick[pos]
                    self.phi_p1[e] = out_phi_p1[pos]
                    continue

                pids = sorted(sim.planets.keys())[:mp]
                p_cnt = len(pids)
                orders_map: Dict[int, List[Order]] = {}
                counts_s = [0, 0]
                counts_r = [0, 0]
                for pl_idx, (pl, tgt_v, pct_v, sel_row, fids_row, fcnt_v) in enumerate(
                    (
                        (1, int(p1_tgt_c[pos]), int(p1_pct_c[pos]), p1_sel_c[pos], p1_fids_c[pos], int(p1_fcnt_c[pos])),
                        (2, int(p2_tgt_c[pos]), int(p2_pct_c[pos]), p2_sel_c[pos], p2_fids_c[pos], int(p2_fcnt_c[pos])),
                    )
                ):
                    ords: List[Order] = []
                    if 0 <= tgt_v < p_cnt:
                        dst_id = pids[tgt_v]
                        pct = max(5, min(100, (pct_v + 1) * 5))
                        for pi in range(p_cnt):
                            if pi == tgt_v or not sel_row[pi]:
                                continue
                            src_id = pids[pi]
                            p_obj = sim.planets.get(src_id)
                            if p_obj is not None and p_obj.owner == pl and math.floor(p_obj.ships * pct / 100.0 + 0.5) >= 1:
                                ords.append(SendOrder(src_id=src_id, dst_id=dst_id, percent=pct))
                                counts_s[pl_idx] += 1
                        if sim.allow_redirect and fcnt_v > 0 and cur_f > 0:
                            lim = min(fcnt_v, cur_f)
                            for k in range(lim):
                                if not sel_row[mp + k]:
                                    continue
                                fid = int(fids_row[k])
                                fl = sim.fleets.get(fid)
                                if fl is not None and fl.owner == pl and fl.target != dst_id:
                                    ords.append(RedirOrder(fleet_id=fid, dst_id=dst_id))
                                    counts_r[pl_idx] += 1
                    orders_map[pl] = ords

                sim.step(orders_map)
                out_done[pos] = 1 if sim.done else 0
                out_winner[pos] = int(sim.winner())
                out_tick[pos] = int(sim.tick)
                out_phi_p1[pos] = gen7_potential(sim, 1)
                out_s1[pos] = counts_s[0]
                out_r1[pos] = counts_r[0]
                out_s2[pos] = counts_s[1]
                out_r2[pos] = counts_r[1]
                self.done[e] = out_done[pos]
                self.winner[e] = out_winner[pos]
                self.tick[e] = out_tick[pos]
                self.phi_p1[e] = out_phi_p1[pos]

        return {
            "done": out_done,
            "winner": out_winner,
            "tick": out_tick,
            "phi_p1": out_phi_p1,
            "sends_p1": out_s1,
            "redirs_p1": out_r1,
            "sends_p2": out_s2,
            "redirs_p2": out_r2,
        }


__all__ = [
    "EnvSpec",
    "Gen7VecEnv",
    "gen7_potential",
    "make_env_spec",
]
