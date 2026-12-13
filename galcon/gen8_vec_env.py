"""High-throughput lockstep vectorized environment pool for Gen 8 AR multi-order RL & online ExIt.

Extends :class:`galcon.gen7_vec_env.Gen7VecEnv` with:
1. ``step_both_seats_multi``: Executes up to ``K_max`` sequential sub-orders per player per tick
   (matching ``GalconSim.apply_orders`` sequential ship deduction) via native C++17
   ``sim_batch_step_gen8`` with a bit-exact Python fallback.
2. ``batch_lookahead``: Evaluates batched candidate multi-order plans across ``M`` (env, candidate)
   pairs in parallel via C++17 ``sim_batch_lookahead_gen8`` (clone -> apply P1 & P2 sub-orders ->
   step ``H`` ticks -> evaluate heuristic -> extract contiguous leaf tensors directly for GPU value
   scoring), with a bit-exact Python fallback.
"""

from __future__ import annotations

import ctypes
import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from galcon.fast_sim_cpp import _LIB
from galcon.gen6_model import _py_heuristic_fallback
from galcon.gen7_model import (
    GEN7_GLOB_DIM,
    GEN7_MAX_FLEETS,
    GEN7_TOKEN_DIM,
    extract_gen7_state,
)
from galcon.gen7_vec_env import EnvSpec, Gen7VecEnv, gen7_potential, make_env_spec
from galcon.sim import GalconSim, Order, RedirOrder, SendOrder, TIE_EPS


def _build_py_multi_orders(
    sim: GalconSim,
    player: int,
    pids: Sequence[int],
    p_cnt: int,
    max_p: int,
    cur_f: int,
    tgt_row: np.ndarray,   # (k_max,) int32
    pct_row: np.ndarray,   # (k_max,) int32
    sel_row: np.ndarray,   # (k_max, cur_t) uint8
    fids_row: np.ndarray,  # (max_f,) int32
    fcnt_v: int,
) -> tuple[List[Order], int, int]:
    """Decode ``k_max`` sequential sub-orders into ``Order`` list with exact send/redir counts."""
    ords: List[Order] = []
    sends = 0
    redirs = 0
    k_max = int(tgt_row.shape[0])

    # Track remaining planet ships & fleet targets sequentially across sub-orders k=0..k_max-1
    # so counts and legality guards match C++ ``apply_gen7_action_one`` and ``sim.apply_orders``.
    rem_ships: Dict[int, float] = {
        pid: float(sim.planets[pid].ships)
        for pid in pids
        if pid in sim.planets and sim.planets[pid].owner == player
    }
    fl_tgts: Dict[int, int] = {}
    if sim.allow_redirect and fcnt_v > 0 and cur_f > 0:
        lim = min(int(fcnt_v), int(cur_f), int(fids_row.shape[0]))
        for j in range(lim):
            fid = int(fids_row[j])
            fl = sim.fleets.get(fid)
            if fl is not None and fl.owner == player:
                fl_tgts[fid] = int(fl.target)
    else:
        lim = 0

    for k in range(k_max):
        tgt_v = int(tgt_row[k])
        if tgt_v < 0 or tgt_v >= p_cnt:
            continue
        dst_id = pids[tgt_v]
        pct = max(5, min(100, (int(pct_row[k]) + 1) * 5))
        s_k = sel_row[k]
        for pi in range(p_cnt):
            if pi == tgt_v or not s_k[pi]:
                continue
            src_id = pids[pi]
            avail = rem_ships.get(src_id, 0.0)
            if avail < 1.0 - TIE_EPS:
                continue
            send_ships = min(avail, float(int(math.floor(avail * (pct / 100.0) + 0.5))))
            if send_ships >= 1.0 - TIE_EPS:
                ords.append(SendOrder(src_id=src_id, dst_id=dst_id, percent=pct))
                rem_ships[src_id] = max(0.0, avail - send_ships)
                sends += 1
        if sim.allow_redirect and lim > 0:
            for j in range(lim):
                if not s_k[max_p + j]:
                    continue
                fid = int(fids_row[j])
                cur_t_id = fl_tgts.get(fid)
                if cur_t_id is not None and cur_t_id != dst_id:
                    ords.append(RedirOrder(fleet_id=fid, dst_id=dst_id))
                    fl_tgts[fid] = dst_id
                    redirs += 1
    return ords, sends, redirs


class Gen8VecEnv(Gen7VecEnv):
    """Lockstep vectorized environment pool supporting Gen 8 multi-order stepping & batch lookahead."""

    def __init__(
        self,
        n_envs: int,
        *,
        max_p: int = 26,
        max_f: int = GEN7_MAX_FLEETS,
        n_threads: int = 8,
        use_cpp: Optional[bool] = None,
    ) -> None:
        super().__init__(
            n_envs=n_envs,
            max_p=max_p,
            max_f=max_f,
            n_threads=n_threads,
            use_cpp=use_cpp,
        )
        # Lazily allocated lookahead output buffers (resized only when M grows).
        self._la_cap: int = 0
        self._la_ptrs = None
        self._la_done = np.zeros(0, dtype=np.int32)
        self._la_winner = np.zeros(0, dtype=np.int32)
        self._la_heur = np.zeros(0, dtype=np.float32)
        self._la_tok = np.zeros((0, self.max_t, GEN7_TOKEN_DIM), dtype=np.float32)
        self._la_coords = np.zeros((0, self.max_t, 2), dtype=np.float32)
        self._la_ftgt = np.full((0, self.max_t), -1, dtype=np.int32)
        self._la_sel_mask = np.zeros((0, self.max_t), dtype=np.uint8)
        self._la_tok_mask = np.zeros((0, self.max_t), dtype=np.uint8)
        self._la_planet_mask = np.zeros((0, self.max_p), dtype=np.uint8)
        self._la_legal_tgt = np.zeros((0, self.max_p), dtype=np.uint8)
        self._la_glob = np.zeros((0, GEN7_GLOB_DIM), dtype=np.float32)
        self._la_raw_ships = np.zeros((0, self.max_t), dtype=np.float32)
        self._la_raw_x = np.zeros((0, self.max_t), dtype=np.float32)
        self._la_raw_y = np.zeros((0, self.max_t), dtype=np.float32)
        self._la_raw_p_rad = np.zeros((0, self.max_p), dtype=np.float32)
        self._la_raw_p_ships = np.zeros((0, self.max_p), dtype=np.float32)
        self._la_raw_p_own_sign = np.zeros((0, self.max_p), dtype=np.float32)
        self._la_p_cnts = np.zeros(0, dtype=np.int32)
        self._la_f_cnts = np.zeros(0, dtype=np.int32)

    def extract_both_seats(
        self,
        *,
        trim_fleets: bool = True,
        active_indices: Optional[Sequence[int] | np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        obs = super().extract_both_seats(trim_fleets=trim_fleets, active_indices=active_indices)
        # Gen 7 normalizes by the buffer width. Gen 8 always uses the training capacity.
        if self.max_f != GEN7_MAX_FLEETS:
            obs["glob"][:, 11] = obs["f_cnts"] / GEN7_MAX_FLEETS
        return obs

    def _ensure_lookahead_buffers(self, m: int) -> None:
        if m <= self._la_cap:
            return
        cap = max(int(m), 64)
        self._la_cap = cap
        self._la_ptrs = (ctypes.c_void_p * cap)()
        self._la_done = np.zeros(cap, dtype=np.int32)
        self._la_winner = np.zeros(cap, dtype=np.int32)
        self._la_heur = np.zeros(cap, dtype=np.float32)
        self._la_tok = np.zeros((cap, self.max_t, GEN7_TOKEN_DIM), dtype=np.float32)
        self._la_coords = np.zeros((cap, self.max_t, 2), dtype=np.float32)
        self._la_ftgt = np.full((cap, self.max_t), -1, dtype=np.int32)
        self._la_sel_mask = np.zeros((cap, self.max_t), dtype=np.uint8)
        self._la_tok_mask = np.zeros((cap, self.max_t), dtype=np.uint8)
        self._la_planet_mask = np.zeros((cap, self.max_p), dtype=np.uint8)
        self._la_legal_tgt = np.zeros((cap, self.max_p), dtype=np.uint8)
        self._la_glob = np.zeros((cap, GEN7_GLOB_DIM), dtype=np.float32)
        self._la_raw_ships = np.zeros((cap, self.max_t), dtype=np.float32)
        self._la_raw_x = np.zeros((cap, self.max_t), dtype=np.float32)
        self._la_raw_y = np.zeros((cap, self.max_t), dtype=np.float32)
        self._la_raw_p_rad = np.zeros((cap, self.max_p), dtype=np.float32)
        self._la_raw_p_ships = np.zeros((cap, self.max_p), dtype=np.float32)
        self._la_raw_p_own_sign = np.zeros((cap, self.max_p), dtype=np.float32)
        self._la_p_cnts = np.zeros(cap, dtype=np.int32)
        self._la_f_cnts = np.zeros(cap, dtype=np.int32)

    def step_both_seats_multi(
        self,
        p1_tgt: np.ndarray,   # (K, k_max) int32 (-1 = no-op/STOP)
        p1_pct: np.ndarray,   # (K, k_max) int32 (0..19)
        p1_sel: np.ndarray,   # (K, k_max, cur_t) uint8/bool
        p1_fids: np.ndarray,  # (K, max_f) int32
        p1_fcnt: np.ndarray,  # (K,) int32
        p2_tgt: np.ndarray,   # (K, k_max) int32
        p2_pct: np.ndarray,   # (K, k_max) int32
        p2_sel: np.ndarray,   # (K, k_max, cur_t) uint8/bool
        p2_fids: np.ndarray,  # (K, max_f) int32
        p2_fcnt: np.ndarray,  # (K,) int32
        *,
        active_indices: Optional[Sequence[int] | np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Execute up to ``k_max`` sequential sub-orders per seat and advance active envs by 1 tick."""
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

        k_max = int(p1_tgt_c.shape[1])
        cur_t = int(p1_sel_c.shape[2])
        cur_f = max(0, cur_t - self.max_p)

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
                s1_full = np.zeros((K, k_max, self.max_t), dtype=np.uint8)
                s2_full = np.zeros((K, k_max, self.max_t), dtype=np.uint8)
                s1_full[:, :, :cur_t] = p1_sel_c
                s2_full[:, :, :cur_t] = p2_sel_c
            else:
                s1_full = p1_sel_c
                s2_full = p2_sel_c

            pool_h = self._pool.handle if self._pool is not None else 0
            _LIB.sim_batch_step_gen8(
                pool_h,
                K,
                ctypes.addressof(self._c_ext_ptrs),
                self.max_p,
                self.max_f,
                k_max,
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
                assert sim is not None, f"Env slot {e} has not been reset"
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
                o1, s1, r1 = _build_py_multi_orders(
                    sim, 1, pids, p_cnt, mp, cur_f,
                    p1_tgt_c[pos], p1_pct_c[pos], p1_sel_c[pos],
                    p1_fids_c[pos], int(p1_fcnt_c[pos]),
                )
                o2, s2, r2 = _build_py_multi_orders(
                    sim, 2, pids, p_cnt, mp, cur_f,
                    p2_tgt_c[pos], p2_pct_c[pos], p2_sel_c[pos],
                    p2_fids_c[pos], int(p2_fcnt_c[pos]),
                )
                sim.step({1: o1, 2: o2})
                out_done[pos] = 1 if sim.done else 0
                out_winner[pos] = int(sim.winner())
                out_tick[pos] = int(sim.tick)
                out_phi_p1[pos] = gen7_potential(sim, 1)
                out_s1[pos] = s1
                out_r1[pos] = r1
                out_s2[pos] = s2
                out_r2[pos] = r2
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

    def batch_lookahead(
        self,
        env_indices: Sequence[int] | np.ndarray,
        players: Sequence[int] | np.ndarray,
        cand_tgt: np.ndarray,    # (M, k_max) int32
        cand_pct: np.ndarray,    # (M, k_max) int32
        cand_sel: np.ndarray,    # (M, k_max, cur_t) uint8/bool
        cand_fids: np.ndarray,   # (M, max_f) int32
        cand_fcnt: np.ndarray,   # (M,) int32
        opp_tgt: np.ndarray,     # (M, k_max) int32
        opp_pct: np.ndarray,     # (M, k_max) int32
        opp_sel: np.ndarray,     # (M, k_max, cur_t) uint8/bool
        opp_fids: np.ndarray,    # (M, max_f) int32
        opp_fcnt: np.ndarray,    # (M,) int32
        horizons: Sequence[int] | np.ndarray,
        *,
        heur_horizon: int = 24,
        trim_fleets: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Clone & simulate ``M`` candidate multi-order branches ``H`` ticks ahead without mutating live envs.

        Returns contiguous leaf observation arrays directly consumable by ``augment_gen8_batch`` +
        ``model.encode`` + ``model.decode_value_only``, alongside ``done``, ``winner``, and ``heur``.
        """
        e_idx = np.asarray(env_indices, dtype=np.int64)
        pl_arr = np.ascontiguousarray(players, dtype=np.int32)
        h_arr = np.ascontiguousarray(horizons, dtype=np.int32)
        M = int(len(e_idx))
        if M == 0:
            return {
                "done": np.zeros(0, dtype=np.int32),
                "winner": np.zeros(0, dtype=np.int32),
                "heur": np.zeros(0, dtype=np.float32),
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
                "p_cnts": np.zeros(0, dtype=np.int32),
                "f_cnts": np.zeros(0, dtype=np.int32),
                "map_diag": np.zeros(0, dtype=np.float32),
                "fleet_speed": np.zeros(0, dtype=np.float32),
                "cur_t": np.int32(self.max_p),
                "cur_max_f": np.int32(0),
            }

        self._ensure_lookahead_buffers(M)

        c_tgt = np.ascontiguousarray(cand_tgt, dtype=np.int32)
        c_pct = np.ascontiguousarray(cand_pct, dtype=np.int32)
        c_sel = np.ascontiguousarray(cand_sel, dtype=np.uint8)
        c_fids = np.ascontiguousarray(cand_fids, dtype=np.int32)
        c_fcnt = np.ascontiguousarray(cand_fcnt, dtype=np.int32)

        o_tgt = np.ascontiguousarray(opp_tgt, dtype=np.int32)
        o_pct = np.ascontiguousarray(opp_pct, dtype=np.int32)
        o_sel = np.ascontiguousarray(opp_sel, dtype=np.uint8)
        o_fids = np.ascontiguousarray(opp_fids, dtype=np.int32)
        o_fcnt = np.ascontiguousarray(opp_fcnt, dtype=np.int32)

        k_max = int(c_tgt.shape[1])
        cur_t_in = int(c_sel.shape[2])
        cur_f_in = max(0, cur_t_in - self.max_p)

        seat_cols = (pl_arr - 1).clip(0, 1)
        mx_arr = np.ascontiguousarray(self.mirror_x[e_idx, seat_cols], dtype=np.int32)
        my_arr = np.ascontiguousarray(self.mirror_y[e_idx, seat_cols], dtype=np.int32)

        if self.use_cpp and _LIB is not None:
            for i in range(M):
                self._la_ptrs[i] = self._c_sim_ptrs[int(e_idx[i])]
            if cur_t_in < self.max_t:
                cs_full = np.zeros((M, k_max, self.max_t), dtype=np.uint8)
                os_full = np.zeros((M, k_max, self.max_t), dtype=np.uint8)
                cs_full[:, :, :cur_t_in] = c_sel
                os_full[:, :, :cur_t_in] = o_sel
            else:
                cs_full = c_sel
                os_full = o_sel

            # Clear done/counts and padded fields defensively before worker write
            self._la_p_cnts[:M].fill(0)
            self._la_f_cnts[:M].fill(0)
            self._la_tok_mask[:M].fill(0)
            self._la_planet_mask[:M].fill(0)

            pool_h = self._pool.handle if self._pool is not None else 0
            _LIB.sim_batch_lookahead_gen8(
                pool_h,
                M,
                ctypes.addressof(self._la_ptrs),
                pl_arr.ctypes.data,
                mx_arr.ctypes.data,
                my_arr.ctypes.data,
                h_arr.ctypes.data,
                int(heur_horizon),
                self.max_p,
                self.max_f,
                k_max,
                c_tgt.ctypes.data,
                c_pct.ctypes.data,
                cs_full.ctypes.data,
                c_fids.ctypes.data,
                c_fcnt.ctypes.data,
                o_tgt.ctypes.data,
                o_pct.ctypes.data,
                os_full.ctypes.data,
                o_fids.ctypes.data,
                o_fcnt.ctypes.data,
                self._la_done.ctypes.data,
                self._la_winner.ctypes.data,
                self._la_heur.ctypes.data,
                self._la_tok.ctypes.data,
                self._la_coords.ctypes.data,
                self._la_ftgt.ctypes.data,
                self._la_sel_mask.ctypes.data,
                self._la_tok_mask.ctypes.data,
                self._la_planet_mask.ctypes.data,
                self._la_legal_tgt.ctypes.data,
                self._la_glob.ctypes.data,
                self._la_raw_ships.ctypes.data,
                self._la_raw_x.ctypes.data,
                self._la_raw_y.ctypes.data,
                self._la_raw_p_rad.ctypes.data,
                self._la_raw_p_ships.ctypes.data,
                self._la_raw_p_own_sign.ctypes.data,
                self._la_p_cnts.ctypes.data,
                self._la_f_cnts.ctypes.data,
            )
        else:
            self._la_tok[:M].fill(0.0)
            self._la_coords[:M].fill(0.0)
            self._la_ftgt[:M].fill(-1)
            self._la_sel_mask[:M].fill(0)
            self._la_tok_mask[:M].fill(0)
            self._la_planet_mask[:M].fill(0)
            self._la_legal_tgt[:M].fill(0)
            self._la_glob[:M].fill(0.0)
            self._la_raw_ships[:M].fill(0.0)
            self._la_raw_x[:M].fill(0.0)
            self._la_raw_y[:M].fill(0.0)
            self._la_raw_p_rad[:M].fill(0.0)
            self._la_raw_p_ships[:M].fill(0.0)
            self._la_raw_p_own_sign[:M].fill(0.0)
            self._la_p_cnts[:M].fill(0)
            self._la_f_cnts[:M].fill(0)

            mp = self.max_p
            for i in range(M):
                e = int(e_idx[i])
                pl = int(pl_arr[i])
                opp_pl = 2 if pl == 1 else 1
                root = self._py_sims[e]
                if root is None:
                    self._la_done[i] = 1
                    self._la_winner[i] = 0
                    self._la_heur[i] = 0.0
                    continue
                wsim = root.clone(use_cpp=False)
                if not wsim.done:
                    pids = sorted(wsim.planets.keys())[:mp]
                    p_cnt = len(pids)
                    cand_ords, _, _ = _build_py_multi_orders(
                        wsim, pl, pids, p_cnt, mp, cur_f_in,
                        c_tgt[i], c_pct[i], c_sel[i], c_fids[i], int(c_fcnt[i]),
                    )
                    opp_ords, _, _ = _build_py_multi_orders(
                        wsim, opp_pl, pids, p_cnt, mp, cur_f_in,
                        o_tgt[i], o_pct[i], o_sel[i], o_fids[i], int(o_fcnt[i]),
                    )
                    wsim.step({pl: cand_ords, opp_pl: opp_ords})
                    h_rem = max(0, int(h_arr[i]) - 1)
                    for _ in range(h_rem):
                        if wsim.done or wsim.tick >= wsim.max_ticks:
                            break
                        wsim.step({})

                self._la_done[i] = 1 if wsim.done else 0
                self._la_winner[i] = int(wsim.winner())
                self._la_heur[i] = float(_py_heuristic_fallback(wsim, pl))
                if not wsim.done:
                    enc = extract_gen7_state(
                        wsim,
                        pl,
                        mirror_x=bool(mx_arr[i]),
                        mirror_y=bool(my_arr[i]),
                        max_planets=mp,
                        max_fleets=self.max_f,
                    )
                    pc = len(enc.planet_ids)
                    fc = len(enc.fleet_ids)
                    self._la_p_cnts[i] = pc
                    self._la_f_cnts[i] = fc
                    self._la_tok[i, :pc] = enc.tok[:pc]
                    self._la_coords[i, :pc] = enc.coords[:pc]
                    self._la_sel_mask[i, :pc] = enc.sel_mask[:pc].astype(np.uint8)
                    self._la_tok_mask[i, :pc] = 1
                    self._la_planet_mask[i, :pc] = 1
                    self._la_legal_tgt[i, :pc] = enc.legal_targets.astype(np.uint8)
                    self._la_raw_ships[i, :pc] = enc.raw_ships[:pc]
                    self._la_raw_x[i, :pc] = enc.raw_x[:pc]
                    self._la_raw_y[i, :pc] = enc.raw_y[:pc]
                    self._la_raw_p_rad[i, :pc] = enc.raw_p_rad
                    self._la_raw_p_ships[i, :pc] = enc.raw_p_ships
                    self._la_raw_p_own_sign[i, :pc] = enc.raw_p_own_sign
                    if fc > 0:
                        self._la_tok[i, mp : mp + fc] = enc.tok[pc : pc + fc]
                        self._la_coords[i, mp : mp + fc] = enc.coords[pc : pc + fc]
                        self._la_ftgt[i, mp : mp + fc] = enc.ftgt[pc : pc + fc]
                        self._la_sel_mask[i, mp : mp + fc] = enc.sel_mask[pc : pc + fc].astype(np.uint8)
                        self._la_tok_mask[i, mp : mp + fc] = 1
                        self._la_raw_ships[i, mp : mp + fc] = enc.raw_ships[pc : pc + fc]
                        self._la_raw_x[i, mp : mp + fc] = enc.raw_x[pc : pc + fc]
                        self._la_raw_y[i, mp : mp + fc] = enc.raw_y[pc : pc + fc]
                    self._la_glob[i] = enc.glob

        if self.max_f != GEN7_MAX_FLEETS:
            self._la_glob[:M, 11] = self._la_f_cnts[:M] / GEN7_MAX_FLEETS
        cur_max_f = int(self._la_f_cnts[:M].max()) if trim_fleets else self.max_f
        cur_t = self.max_p + cur_max_f

        return {
            "done": self._la_done[:M].copy(),
            "winner": self._la_winner[:M].copy(),
            "heur": self._la_heur[:M].copy(),
            "tok": np.ascontiguousarray(self._la_tok[:M, :cur_t, :]),
            "coords": np.ascontiguousarray(self._la_coords[:M, :cur_t, :]),
            "ftgt": np.ascontiguousarray(self._la_ftgt[:M, :cur_t]),
            "sel_mask": np.ascontiguousarray(self._la_sel_mask[:M, :cur_t]).astype(np.bool_),
            "tok_mask": np.ascontiguousarray(self._la_tok_mask[:M, :cur_t]).astype(np.bool_),
            "planet_mask": self._la_planet_mask[:M].astype(np.bool_).copy(),
            "legal_tgt": self._la_legal_tgt[:M].astype(np.bool_).copy(),
            "glob": self._la_glob[:M].copy(),
            "raw_ships": np.ascontiguousarray(self._la_raw_ships[:M, :cur_t]),
            "raw_x": np.ascontiguousarray(self._la_raw_x[:M, :cur_t]),
            "raw_y": np.ascontiguousarray(self._la_raw_y[:M, :cur_t]),
            "raw_p_rad": self._la_raw_p_rad[:M].copy(),
            "raw_p_ships": self._la_raw_p_ships[:M].copy(),
            "raw_p_own_sign": self._la_raw_p_own_sign[:M].copy(),
            "p_cnts": self._la_p_cnts[:M].copy(),
            "f_cnts": self._la_f_cnts[:M].copy(),
            "map_diag": self.map_diag[e_idx].copy(),
            "fleet_speed": self.fleet_speed[e_idx].copy(),
            "cur_t": np.int32(cur_t),
            "cur_max_f": np.int32(cur_max_f),
        }


__all__ = [
    "EnvSpec",
    "Gen8VecEnv",
    "gen7_potential",
    "make_env_spec",
]
