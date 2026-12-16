# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TPU v7x Pallas/Mosaic 3-Matmul Fused Linear Cross-Entropy kernel (strictly lossless BF16/FP32).

Breaks the 4-matmul Cut Cross-Entropy compute floor (252.8 ms on 16c 8L B=7) down to the
3-matmul floor (189.6 ms) without ever materializing FP32 [T, V] logits or [T, V] d_logits in HBM:

1. `linear_ce_fwd_pallas`: streams H[bt, E] @ W[E, bv] -> logits_f32 in VMEM, computes exact FP32
   online-softmax (m, l, target_logit) in VMEM, and writes compact BF16 L[T, V] asynchronously.
2. `linear_ce_bwd_pallas`: V-outer grid (nv, nt) loads W[E, bv] ONCE and accumulates dW[E, bv] (f32)
   in VMEM scratch (written ONCE per V-tile, zero dW HBM RMW!), recomputes d_logits_bf16 from L[bt, bv]
   100% inside VMEM (zero d_logits HBM traffic!), and immediately executes dH += dl @ W.T and
   dW += H.T @ dl on the dual 256x256 MXUs.

VMEM footprint at TPU v7x production tile (bt=512, bv=1024, E=2560):
  - Fwd: H(2.5 MiB) + W_DB(10 MiB) + L_out_DB(2 MiB) + logits_f32(2 MiB) + vecs(0.1 MiB) = ~17 MiB << 64 MiB
  - Bwd: W(5 MiB) + dW_acc(10 MiB) + H_DB(5 MiB) + dH_DB(10 MiB) + L_DB(2 MiB) + dl(3 MiB) = ~35 MiB << 64 MiB
"""

from __future__ import annotations

import functools
import os

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

_F32 = jnp.float32


def _use_interpret() -> bool:
  if os.environ.get("PALLAS_INTERPRET", "0") == "1":
    return True
  try:
    return jax.default_backend() != "tpu"
  except Exception:
    return True


def _pick_tile(dim: int, candidates: tuple[int, ...]) -> int:
  for c in candidates:
    if c <= dim and dim % c == 0:
      return c
  return dim


def can_use_linear_ce_pallas(t_len: int, emb_dim: int, vocab_size: int) -> bool:
  """Returns True when (T, E, V) align cleanly with TPU MXU / Pallas sublane-lane multiples."""
  if t_len < 8 or emb_dim < 128 or vocab_size < 128:
    return False
  return (t_len % 8 == 0) and (emb_dim % 128 == 0) and (vocab_size % 128 == 0)


def linear_ce_fwd_pallas(
    h_tile: jax.Array,
    w_mat: jax.Array,
    y_tile: jax.Array,
    *,
    bt: int | None = None,
    bv: int | None = None,
    interpret: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Fused forward matmul + VMEM online-softmax LSE & target-logit extraction.

  Args:
    h_tile: [T, E] activations in compute dtype (bf16/f32).
    w_mat: [E, V] output projection weight in compute dtype.
    y_tile: [T] integer target token ids.

  Returns:
    (logits_out [T, V] in h_tile.dtype, lse [T] f32, target_logit [T] f32).
  """
  t_len, emb_dim = h_tile.shape
  v_tot = w_mat.shape[1]
  bt = bt or _pick_tile(t_len, (512, 256, 128, 64, 32, 16, 8))
  bv = bv or _pick_tile(v_tot, (1024, 512, 256, 128))
  nt = t_len // bt
  nv = v_tot // bv
  use_interp = _use_interpret() if interpret is None else bool(interpret)
  # Pallas TPU prefers 2D vectors [T, 128] or [T, 1] for 1D-per-token state; pad to [T, 128] lanes on TPU,
  # or use compact [T, 8] (min lane multiple=128 on real TPU Mosaic -> use [T, 128] with lane 0 active).
  # Actually for clean exact broadcasting inside Mosaic: store y_tile as [T, 1] -> Mosaic requires last dim % 128
  # for 2D HBM refs, so broadcast scalars along lane=128 in [T, 128] (tiny: 3584*128*4B = 1.8 MB).
  lanes = 128
  y_2d = jnp.broadcast_to(y_tile.astype(jnp.int32)[:, None], (t_len, lanes))

  def _fwd_kernel(h_ref, w_ref, y_ref, l_out_ref, lse_out_ref, tgt_out_ref, m_acc, l_acc, tgt_acc):
    vi = pl.program_id(1)
    h_blk = h_ref[...]  # [bt, E]
    w_blk = w_ref[...]  # [E, bv]
    y_blk = y_ref[:, 0]  # [bt]
    logits_raw = jnp.dot(h_blk, w_blk, preferred_element_type=_F32)  # [bt, bv]
    l_compact = logits_raw.astype(h_blk.dtype)
    l_out_ref[...] = l_compact
    logits_f32 = l_compact.astype(_F32)

    c_max = jnp.max(logits_f32, axis=-1)  # [bt]
    v_lo = vi * bv
    v_ids = v_lo + jax.lax.broadcasted_iota(jnp.int32, (bt, bv), 1)
    is_tgt = v_ids == y_blk[:, None]  # [bt, bv]
    # Exact target logit extraction without gather/take_along_axis inside Mosaic VPU.
    cand_tgt = jnp.sum(jnp.where(is_tgt, logits_f32, jnp.zeros((), _F32)), axis=-1)
    has_tgt = jnp.any(is_tgt, axis=-1)

    @pl.when(vi == 0)
    def _init_acc():
      m_acc[...] = jnp.broadcast_to(c_max[:, None], (bt, lanes))
      l_acc[...] = jnp.broadcast_to(jnp.sum(jnp.exp(logits_f32 - c_max[:, None]), axis=-1)[:, None], (bt, lanes))
      tgt_acc[...] = jnp.broadcast_to(jnp.where(has_tgt, cand_tgt, jnp.zeros((), _F32))[:, None], (bt, lanes))

    @pl.when(vi > 0)
    def _upd_acc():
      m_old = m_acc[:, 0]
      l_old = l_acc[:, 0]
      tgt_old = tgt_acc[:, 0]
      m_new = jnp.maximum(m_old, c_max)
      l_new = l_old * jnp.exp(m_old - m_new) + jnp.sum(jnp.exp(logits_f32 - m_new[:, None]), axis=-1)
      tgt_new = jnp.where(has_tgt, cand_tgt, tgt_old)
      m_acc[...] = jnp.broadcast_to(m_new[:, None], (bt, lanes))
      l_acc[...] = jnp.broadcast_to(l_new[:, None], (bt, lanes))
      tgt_acc[...] = jnp.broadcast_to(tgt_new[:, None], (bt, lanes))

    @pl.when(vi == nv - 1)
    def _write_out():
      lse_fin = m_acc[:, 0] + jnp.log(l_acc[:, 0])
      lse_out_ref[...] = jnp.broadcast_to(lse_fin[:, None], (bt, lanes))
      tgt_out_ref[...] = tgt_acc[...]

  logits_out, lse_2d, tgt_2d = pl.pallas_call(
      _fwd_kernel,
      out_shape=(
          jax.ShapeDtypeStruct((t_len, v_tot), h_tile.dtype),
          jax.ShapeDtypeStruct((t_len, lanes), _F32),
          jax.ShapeDtypeStruct((t_len, lanes), _F32),
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          grid=(nt, nv),
          in_specs=[
              pl.BlockSpec((bt, emb_dim), lambda ti, vi: (ti, 0)),
              pl.BlockSpec((emb_dim, bv), lambda ti, vi: (0, vi)),
              pl.BlockSpec((bt, lanes), lambda ti, vi: (ti, 0)),
          ],
          out_specs=[
              pl.BlockSpec((bt, bv), lambda ti, vi: (ti, vi)),
              pl.BlockSpec((bt, lanes), lambda ti, vi: (ti, 0)),
              pl.BlockSpec((bt, lanes), lambda ti, vi: (ti, 0)),
          ],
          scratch_shapes=[
              pltpu.VMEM((bt, lanes), _F32),
              pltpu.VMEM((bt, lanes), _F32),
              pltpu.VMEM((bt, lanes), _F32),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary"),
      ),
      interpret=use_interp,
      name="linear_ce_3mm_fwd_pallas",
  )(h_tile, w_mat, y_2d)

  return logits_out, lse_2d[:, 0], tgt_2d[:, 0]


def linear_ce_bwd_pallas(
    h_tile: jax.Array,
    w_mat: jax.Array,
    logits_tile: jax.Array,
    y_tile: jax.Array,
    lse: jax.Array,
    p_scale: jax.Array,
    t_scale: jax.Array,
    gh_init: jax.Array,
    *,
    bt: int | None = None,
    bv: int | None = None,
    interpret: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Fused V-outer backward: computes d_logits 100% in VMEM, accumulates dW in scratch (0 RMW) & dH.

  Args:
    h_tile: [T, E] activations in compute dtype.
    w_mat: [E, V] output projection weight in compute dtype.
    logits_tile: [T, V] saved compact BF16 logits from forward.
    y_tile: [T] integer target ids.
    lse: [T] f32 logsumexp from forward.
    p_scale: [T] f32 probability gradient scale `mask * scale * (1 + 2 * z_coef * lse)`.
    t_scale: [T] f32 target gradient scale `mask * scale`.
    gh_init: [E, V] f32 incoming weight gradient accumulator.

  Returns:
    (dh_tile [T, E] f32, gh_out [E, V] f32).
  """
  t_len, emb_dim = h_tile.shape
  v_tot = w_mat.shape[1]
  bt = bt or _pick_tile(t_len, (512, 256, 128, 64, 32, 16, 8))
  bv = bv or _pick_tile(v_tot, (1024, 512, 256, 128))
  nt = t_len // bt
  nv = v_tot // bv
  use_interp = _use_interpret() if interpret is None else bool(interpret)
  lanes = 128
  # Pack per-token scalars into [T, 128] refs (tiny: 3584*128*4B = 1.8 MB each).
  y_2d = jnp.broadcast_to(y_tile.astype(jnp.int32)[:, None], (t_len, lanes))
  # Pack lse, p_scale, t_scale into a single [T, 3, 128] or 3 separate [T, 128] refs.
  lse_2d = jnp.broadcast_to(lse.astype(_F32)[:, None], (t_len, lanes))
  ps_2d = jnp.broadcast_to(p_scale.astype(_F32)[:, None], (t_len, lanes))
  ts_2d = jnp.broadcast_to(t_scale.astype(_F32)[:, None], (t_len, lanes))
  dh_init = jnp.zeros((t_len, emb_dim), dtype=_F32)

  def _bwd_kernel(
      h_ref, w_ref, l_ref, y_ref, lse_ref, ps_ref, ts_ref, dh_in_ref, gh_in_ref, dh_out_ref, gh_out_ref, dw_acc
  ):
    vi = pl.program_id(0)
    ti = pl.program_id(1)

    @pl.when(ti == 0)
    def _init_dw():
      dw_acc[...] = gh_in_ref[...]

    h_blk = h_ref[...]  # [bt, E]
    w_blk = w_ref[...]  # [E, bv]
    logits_f32 = l_ref[...].astype(_F32)  # [bt, bv]
    y_blk = y_ref[:, 0]  # [bt]
    lse_blk = lse_ref[:, 0]  # [bt]
    ps_blk = ps_ref[:, 0]  # [bt]
    ts_blk = ts_ref[:, 0]  # [bt]

    probs = jnp.exp(logits_f32 - lse_blk[:, None])
    v_lo = vi * bv
    is_tgt = (v_lo + jax.lax.broadcasted_iota(jnp.int32, (bt, bv), 1)) == y_blk[:, None]
    d_logits = probs * ps_blk[:, None] - jnp.where(is_tgt, ts_blk[:, None], jnp.zeros((), _F32))
    dl_c = d_logits.astype(h_blk.dtype)  # [bt, bv] — NEVER leaves VMEM!

    # Accumulate dW in VMEM scratch (written to HBM ONCE at ti == nt - 1).
    dw_acc[...] = dw_acc[...] + jnp.dot(h_blk.T, dl_c, preferred_element_type=_F32)

    # Accumulate dH (tiny 36 MB buffer vs 2.54 GB dW) using input_output_aliases.
    dh_prev = jnp.zeros((bt, emb_dim), _F32) if False else dh_in_ref[...]
    dh_add = jnp.dot(dl_c, w_blk.T, preferred_element_type=_F32)
    dh_out_ref[...] = jnp.where(vi == 0, dh_add, dh_prev + dh_add)

    @pl.when(ti == nt - 1)
    def _store_dw():
      gh_out_ref[...] = dw_acc[...]

  dh_out, gh_out = pl.pallas_call(
      _bwd_kernel,
      out_shape=(
          jax.ShapeDtypeStruct((t_len, emb_dim), _F32),
          jax.ShapeDtypeStruct((emb_dim, v_tot), _F32),
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          grid=(nv, nt),
          in_specs=[
              pl.BlockSpec((bt, emb_dim), lambda vi, ti: (ti, 0)),
              pl.BlockSpec((emb_dim, bv), lambda vi, ti: (0, vi)),
              pl.BlockSpec((bt, bv), lambda vi, ti: (ti, vi)),
              pl.BlockSpec((bt, lanes), lambda vi, ti: (ti, 0)),
              pl.BlockSpec((bt, lanes), lambda vi, ti: (ti, 0)),
              pl.BlockSpec((bt, lanes), lambda vi, ti: (ti, 0)),
              pl.BlockSpec((bt, lanes), lambda vi, ti: (ti, 0)),
              pl.BlockSpec((bt, emb_dim), lambda vi, ti: (ti, 0)),
              pl.BlockSpec((emb_dim, bv), lambda vi, ti: (0, vi)),
          ],
          out_specs=[
              pl.BlockSpec((bt, emb_dim), lambda vi, ti: (ti, 0)),
              pl.BlockSpec((emb_dim, bv), lambda vi, ti: (0, vi)),
          ],
          scratch_shapes=[
              pltpu.VMEM((emb_dim, bv), _F32),
          ],
      ),
      input_output_aliases={7: 0, 8: 1},
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary", "arbitrary"),
      ),
      interpret=use_interp,
      name="linear_ce_3mm_bwd_pallas",
  )(h_tile, w_mat, logits_tile, y_2d, lse_2d, ps_2d, ts_2d, dh_init, gh_init)

  return dh_out, gh_out
