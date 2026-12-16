# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit, numerical-exactness, Pallas-interpret, and HLO tests for Round 4 Comm & CE optimizations.

Covers:
  1. 3-Matmul Unified Main+MTP Linear-CE (pure JAX & Pallas Mosaic interpret=True) + SC1 lm_head RS.
  2. 4-Matmul preferred_element_type=f32 fix (no premature BF16 logit truncation).
  3. PLE routed lookup overhaul: inv_order gather + strided dummy + configurable capacity_factor (1.25x
     with multi-round overflow) + single-pass zero-loop `ple_use_ragged_a2a=True`.
  4. RS-safe kernel hoisting (`_hoist_bf16_rs_safe`):
     - Excludes HC Pallas weights (`w_down/w_up/w_inject`) to eliminate mixed-dtype `(bf16) all-reduce(f32)`.
     - Hoists MTP `fc_embedding` & `fc_hidden` cleanly with exact gradient parity.
  5. MoE SC0 (AG) / SC1 (RS) split pinning & upgraded 4-stage `EP > 1` `moe_ring_ep=True` (packed uint32 sort,
     staged `w_gu`/`w_dn` gathers, `moe_mlpwi_0`/`moe_mlpwo` checkpoint tags, overflow NaN guard).
  6. All 6 new CLI flags default-OFF / backward compatible in `MaxTextConfig`.
"""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import dataclasses
import functools
from types import SimpleNamespace
from typing import Any

from absl.testing import absltest, parameterized
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
from jax import checkpoint_policies as cp
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.common.common_types import ShardMode
from maxtext.configs import types as mt_types
from maxtext.kernels import linear_ce_pallas
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core import remat as m3_core_remat
from maxtext.m3.core.sharding import DefaultSharding
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as q38
from maxtext.m3.train import pre_train_tiled_ce
from maxtext.utils import sharding as mt_sharding
from maxtext.utils import vocabulary_tiling as vt


def _mesh_fsdp8() -> Mesh:
  devs = np.array(jax.devices()[:8]).reshape(1, 8, 1, 1)
  return Mesh(devs, ("data", "fsdp", "tensor", "expert"))


def _mesh_fsdp2_ep4() -> Mesh:
  devs = np.array(jax.devices()[:8]).reshape(1, 2, 1, 4)
  return Mesh(devs, ("data", "fsdp", "tensor", "expert"))


_RULES = (
    ("batch", ("data", "fsdp", "expert")),
    ("activation_batch", ("data", "fsdp", "expert")),
    ("activation_embed_and_logits_batch", ("data", "fsdp", "expert")),
    ("activation_embed_and_logits_batch_sequence", ("data", "fsdp", "expert")),
    ("activation_embed", None),
    ("activation_vocab", "tensor"),
    ("activation_length", None),
    ("num_tile", None),
    ("embed", ("fsdp", "expert")),
    ("experts", "expert"),
    ("expert_embed", "fsdp"),
    ("expert_mlp", "tensor"),
    ("mlp", "tensor"),
    ("vocab", "tensor"),
    ("length", None),
)


def _rel_l2(a: Any, b: Any) -> float:
  a32 = np.asarray(a, dtype=np.float32)
  b32 = np.asarray(b, dtype=np.float32)
  denom = max(float(np.linalg.norm(b32)), 1e-12)
  return float(np.linalg.norm(a32 - b32) / denom)


def _tree_rel_l2(t1: Any, t2: Any) -> float:
  l1, l2 = jax.tree.leaves(t1), jax.tree.leaves(t2)
  assert len(l1) == len(l2)
  num = sum(float(np.sum((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2)) for a, b in zip(l1, l2))
  den = sum(float(np.sum(np.asarray(b, np.float32) ** 2)) for b in l2)
  return (num ** 0.5) / max(den ** 0.5, 1e-12)


class _DummyOutputHeadModel(nnx.Module):
  """Minimal NNX model with `nnx.Linear` `lm_head` matching Qwen3.8 for isolated CE testing."""

  def __init__(self, mesh: Mesh, kernel: jax.Array):
    self.mesh = mesh
    e_dim, v_dim = kernel.shape
    self.lm_head = nnx.Linear(e_dim, v_dim, use_bias=False, rngs=nnx.Rngs(0))
    self.lm_head.kernel[...] = kernel

  def logits_from_hidden_states_for_vocab_tiling(
      self, hidden_states: jax.Array, deterministic: bool = True, model_mode: str = "train"
  ):
    del deterministic, model_mode
    w = self.lm_head.kernel[...].astype(hidden_states.dtype)
    return jnp.einsum("...e,ev->...v", hidden_states, w, preferred_element_type=jnp.float32)


def _ce_cfg(**overrides: Any) -> SimpleNamespace:
  cfg: dict[str, Any] = dict(
      num_vocab_tiling=2,
      vocab_tiling_ag_once=True,
      vocab_tiling_vocab_chunk_size=64,
      vocab_tiling_3mm_chunked=False,
      vocab_tiling_linear_ce_kernel="jax",
      vocab_tiling_rs_sparse_core_id=-1,
      z_loss_multiplier=0.0,
      dtype="float32",
      weight_dtype="float32",
      enable_dropout=False,
      shard_mode=ShardMode.AUTO,
      debug_sharding=False,
      logical_axis_rules=_RULES,
  )
  cfg.update(overrides)
  return SimpleNamespace(**cfg)


def _q38_small_cfg(**overrides: Any) -> SimpleNamespace:
  cfg: dict[str, Any] = dict(
      model_name="qwen3.8-flash-next",
      emb_dim=64,
      vocab_size=256,
      num_decoder_layers=4,
      num_query_heads=4,
      num_kv_heads=2,
      head_dim=16,
      normalization_layer_epsilon=1e-6,
      hc_count=4,
      hc_lowrank=16,
      mlp_dim=32,
      moe_mlp_dim=32,
      num_experts=16,
      num_experts_per_tok=2,
      routed_scaling_factor=1.0,
      norm_topk_prob=True,
      load_balance_loss_weight=0.001,
      inhomogeneous_layer_cycle_interval=4,
      gdn_conv_kernel_dim=4,
      gdn_key_head_dim=8,
      gdn_value_head_dim=8,
      gdn_num_key_heads=2,
      gdn_num_value_heads=4,
      gdn_chunk_size=8,
      gdn_output_gate_activation="sigmoid",
      gdn_chunk_inverse="solve",
      gdn_tokamax_fused_conv_gate=False,
      gdn_two_phase=False,
      rope_max_timescale=10000.0,
      partial_rotary_factor=0.5,
      mrope_section=(2, 1, 1),
      index_n_heads=2,
      index_kv_heads=1,
      index_head_dim=8,
      index_select_block_size=4,
      index_select_budget=8,
      qsa_indexer_mask="gather",
      qsa_indexer_local_idx="gather",
      qsa_attention_kernel="dense",
      qsa_block_sparse_kernel="jax",
      use_ple_layer=True,
      ple_layer_id=1,
      ple_embed_dim=64,
      ple_conv_kernel_size=4,
      ngram_size=3,
      heads_per_ngram=2,
      ngram_vocab_size_base=128,
      make_ngram_vocab_size_divisible_by=8,
      ple_seed=1234,
      ple_eos_token_id=0,
      ple_freeze_table=True,
      ple_routed_lookup=False,
      ple_table_gather_layout=False,
      ple_routed_capacity_factor=2.0,
      ple_use_ragged_a2a=False,
      ple_peel_first_cycle=False,
      mtp_num_layers=1,
      mtp_loss_scaling_factor=0.1,
      mtp_vocab_tiling=True,
      num_vocab_tiling=2,
      vocab_tiling_ag_once=True,
      vocab_tiling_vocab_chunk_size=64,
      vocab_tiling_3mm_chunked=False,
      vocab_tiling_linear_ce_kernel="jax",
      vocab_tiling_rs_sparse_core_id=-1,
      z_loss_multiplier=0.0,
      mtp_z_loss_multiplier=0.0,
      tie_word_embeddings=False,
      logits_via_embedding=False,
      dtype="float32",
      weight_dtype="float32",
      scan_layers=True,
      scan_cycle_unroll=1,
      qwen38_scan_remat_prevent_cse=False,
      qwen38_peeled_remat_prevent_cse=True,
      qwen38_unroll_single_scan_cycle=False,
      mtp_reuse_input_embedding=True,
      mtp_unified_vocab_tiling=True,
      moe_per_layer_lb_stats=True,
      qwen38_fuse_shared_projections=False,
      gather_scanned_kernels_once=False,
      moe_pin_sparse_core_fsdp_all_gathers=False,
      moe_fsdp_all_gather_sparse_core_id=0,
      moe_fsdp_reduce_scatter_sparse_core_id=-1,
      hc_fused=True,
      hc_kernel="jax",
      megablox=False,
      use_tokamax_gmm=True,
      use_gmm_v2=True,
      moe_gate_up_3d=True,
      moe_fsdp_on_experts=True,
      moe_lean_dispatch=True,
      moe_lean_bf16_expert_out=False,
      moe_gather_weights_in_shard_map=True,
      moe_ring_ep=False,
      moe_ring_buffer_factor=2.0,
      moe_ring_combine_f32=True,
      moe_ring_return_a2a=False,
      remat_policy="full",
      shard_mode=ShardMode.AUTO,
      debug_sharding=False,
      enable_dropout=False,
      logical_axis_rules=_RULES,
      ici_fsdp_parallelism=8,
      ici_expert_parallelism=1,
      ici_tensor_parallelism=1,
  )
  cfg.update(overrides)
  return SimpleNamespace(**cfg)


class LinearCE3MatmulTest(parameterized.TestCase):
  """Tests 3-matmul unified linear CE (pure JAX & Pallas interpret) + 4-matmul f32 dot fix."""

  @parameterized.named_parameters(
      ("fp32_z0_div", "float32", 0.0, 256, 64),
      ("fp32_z1e4_div", "float32", 1e-4, 256, 64),
      ("fp32_z1e4_nondiv", "float32", 1e-4, 300, 128),
      ("bf16_z0_div", "bfloat16", 0.0, 256, 64),
      ("bf16_z1e4_nondiv", "bfloat16", 1e-4, 300, 128),
  )
  def test_3mm_jax_unified_matches_reference(self, dtype_str: str, z_loss: float, vocab: int, v_chunk: int):
    mesh = _mesh_fsdp8()
    dt = jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32
    b, s, e = 8, 16, 64
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)

    h_m = (jax.random.normal(k1, (b, s, e), dtype=jnp.float32) * 0.2).astype(dt)
    h_p = (jax.random.normal(k2, (b, s, e), dtype=jnp.float32) * 0.2).astype(dt)
    lm_head = jax.random.normal(k3, (e, vocab), dtype=jnp.float32) * 0.05
    t_m = jax.random.randint(k4, (b, s), 0, vocab, dtype=jnp.int32)
    t_p = jax.random.randint(k5, (b, s), 0, vocab, dtype=jnp.int32)
    seg_m = (jax.random.uniform(k6, (b, s)) > 0.1).astype(jnp.int32)
    seg_p = (jax.random.uniform(k7, (b, s)) > 0.15).astype(jnp.int32)

    shd_bse = NamedSharding(mesh, P("fsdp", None, None))
    shd_bs = NamedSharding(mesh, P("fsdp", None))
    shd_ev = NamedSharding(mesh, P("fsdp", None))
    h_m = jax.device_put(h_m, shd_bse)
    h_p = jax.device_put(h_p, shd_bse)
    lm_head = jax.device_put(lm_head, shd_ev)
    t_m = jax.device_put(t_m, shd_bs)
    t_p = jax.device_put(t_p, shd_bs)
    seg_m = jax.device_put(seg_m, shd_bs)
    seg_p = jax.device_put(seg_p, shd_bs)

    data_m = {"targets": t_m, "targets_segmentation": seg_m}
    data_p = {"targets": t_p, "targets_segmentation": seg_p}
    w_main = jnp.float32(1.0) / jnp.maximum(jnp.sum(seg_m != 0), 1.0)
    w_mtp = jnp.float32(0.3) / jnp.maximum(jnp.sum(seg_p != 0), 1.0)

    def _run(cfg):
      model = _DummyOutputHeadModel(mesh, lm_head)
      gdef, params = nnx.split(model)

      def loss_fn(hm, hp, p):
        m = nnx.merge(gdef, p)
        tot, mx, mz, px, pz = vt.vocab_tiling_nnx_dual_loss(
            m,
            hm,
            data_m,
            hp,
            data_p,
            w_main,
            w_mtp,
            cfg,
            is_train=True,
            head_path_keys=("lm_head",),
            logits_dtype=jnp.float32,
            z_loss_multiplier=cfg.z_loss_multiplier,
            mtp_z_loss_multiplier=cfg.z_loss_multiplier,
        )
        return tot, (mx, mz, px, pz)

      return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True))(h_m, h_p, params)

    cfg_ref = _ce_cfg(dtype=dtype_str, z_loss_multiplier=z_loss, vocab_tiling_vocab_chunk_size=0)
    cfg_4mm = _ce_cfg(dtype=dtype_str, z_loss_multiplier=z_loss, vocab_tiling_vocab_chunk_size=v_chunk)
    cfg_3mm = _ce_cfg(
        dtype=dtype_str,
        z_loss_multiplier=z_loss,
        vocab_tiling_vocab_chunk_size=v_chunk,
        vocab_tiling_3mm_chunked=True,
        vocab_tiling_linear_ce_kernel="jax",
        vocab_tiling_rs_sparse_core_id=1,
    )

    with jax.set_mesh(mesh), logical_axis_rules(_RULES):
      (loss_ref, aux_ref), grads_ref = _run(cfg_ref)
      (loss_4mm, aux_4mm), grads_4mm = _run(cfg_4mm)
      (loss_3mm, aux_3mm), grads_3mm = _run(cfg_3mm)

    tol_loss = 1e-5 if dtype_str == "float32" else 3e-3
    tol_grad = 1e-5 if dtype_str == "float32" else 5e-3

    # 4-matmul with preferred_element_type=f32 must match full-V ref tightly.
    self.assertLess(_rel_l2(loss_4mm, loss_ref), tol_loss)
    self.assertLess(_tree_rel_l2(grads_4mm, grads_ref), tol_grad)

    # 3-matmul JAX must match full-V ref tightly.
    self.assertLess(_rel_l2(loss_3mm, loss_ref), tol_loss)
    for a3, ar in zip(aux_3mm, aux_ref):
      if float(jnp.abs(ar)) > 1e-9:
        self.assertLess(_rel_l2(a3, ar), tol_loss)
    self.assertLess(_tree_rel_l2(grads_3mm, grads_ref), tol_grad)

  @parameterized.named_parameters(
      ("fp32_z0", "float32", 0.0),
      ("fp32_z1e4", "float32", 1e-4),
      ("bf16_z0", "bfloat16", 0.0),
      ("bf16_z1e4", "bfloat16", 1e-4),
  )
  def test_3mm_pallas_interpret_matches_reference(self, dtype_str: str, z_loss: float):
    """Verifies Pallas Mosaic 3-matmul linear CE kernel (fwd + bwd) in interpret=True mode."""
    dt = jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32
    t, e, v = 128, 128, 256
    key = jax.random.PRNGKey(7)
    k1, k2, k3, k4 = jax.random.split(key, 4)

    h = (jax.random.normal(k1, (t, e), dtype=jnp.float32) * 0.2).astype(dt)
    w = (jax.random.normal(k2, (e, v), dtype=jnp.float32) * 0.05).astype(dt)
    tgt = jax.random.randint(k3, (t,), 0, v, dtype=jnp.int32)
    sw = (jax.random.uniform(k4, (t,)) > 0.1).astype(jnp.float32)

    self.assertTrue(linear_ce_pallas.can_use_linear_ce_pallas(t, e, v))
    self.assertFalse(linear_ce_pallas.can_use_linear_ce_pallas(t, 64, v))

    def ref_loss(h_in, w_in):
      logits = jax.lax.dot_general(
          h_in, w_in, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
      )
      if dt == jnp.bfloat16:
        logits = logits.astype(jnp.bfloat16).astype(jnp.float32)
      lse = jax.nn.logsumexp(logits, axis=-1)
      tgt_l = jnp.take_along_axis(logits, tgt[:, None], axis=-1)[:, 0]
      xe = jnp.sum((lse - tgt_l) * sw)
      zl = jnp.sum((z_loss * lse * lse) * sw)
      return xe + zl, (xe, zl, lse)

    (_, (ref_xe, ref_zl, ref_lse)), (ref_dh, ref_dw) = jax.value_and_grad(
        ref_loss, argnums=(0, 1), has_aux=True
    )(h, w)

    p_logits, p_lse, p_tgt = linear_ce_pallas.linear_ce_fwd_pallas(
        h, w, tgt, bt=64, bv=128, interpret=True
    )
    p_xe = jnp.sum((p_lse - p_tgt) * sw)
    p_zl = jnp.sum((z_loss * p_lse * p_lse) * sw)
    p_scale = sw * (1.0 + 2.0 * z_loss * p_lse)
    t_scale = sw
    p_dh, p_dw = linear_ce_pallas.linear_ce_bwd_pallas(
        h,
        w,
        p_logits,
        tgt,
        p_lse,
        p_scale,
        t_scale,
        jnp.zeros((e, v), jnp.float32),
        bt=64,
        bv=128,
        interpret=True,
    )

    tol = 1e-5 if dtype_str == "float32" else 3e-3
    self.assertLess(_rel_l2(p_xe, ref_xe), tol)
    if z_loss > 0.0:
      self.assertLess(_rel_l2(p_zl, ref_zl), tol)
    self.assertLess(_rel_l2(p_lse, ref_lse), tol)
    self.assertLess(_rel_l2(p_dh, ref_dh), tol)
    self.assertLess(_rel_l2(p_dw, ref_dw), tol)

  def test_3mm_dual_loss_pallas_backend_end_to_end(self):
    """Verifies `vocab_tiling_nnx_dual_loss(..., vocab_tiling_linear_ce_kernel='pallas')` end-to-end."""
    mesh = _mesh_fsdp8()
    b, s, e, v = 8, 32, 128, 256
    key = jax.random.PRNGKey(99)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    shd_bse = NamedSharding(mesh, P("fsdp", None, None))
    shd_bs = NamedSharding(mesh, P("fsdp", None))
    shd_ev = NamedSharding(mesh, P("fsdp", None))
    h_m = jax.device_put((jax.random.normal(k1, (b, s, e)) * 0.2).astype(jnp.bfloat16), shd_bse)
    h_p = jax.device_put((jax.random.normal(k2, (b, s, e)) * 0.2).astype(jnp.bfloat16), shd_bse)
    lm_head = jax.device_put(jax.random.normal(k3, (e, v), jnp.float32) * 0.05, shd_ev)
    t_m = jax.device_put(jax.random.randint(k4, (b, s), 0, v, jnp.int32), shd_bs)
    t_p = jax.device_put(jax.random.randint(k5, (b, s), 0, v, jnp.int32), shd_bs)
    seg = jax.device_put(jnp.ones((b, s), jnp.int32), shd_bs)
    data_m = {"targets": t_m, "targets_segmentation": seg}
    data_p = {"targets": t_p, "targets_segmentation": seg}

    def _run(cfg):
      model = _DummyOutputHeadModel(mesh, lm_head)
      gdef, params = nnx.split(model)

      def loss_fn(hm, hp, p):
        m = nnx.merge(gdef, p)
        tot, *_ = vt.vocab_tiling_nnx_dual_loss(
            m,
            hm,
            data_m,
            hp,
            data_p,
            jnp.float32(1.0 / (b * s)),
            jnp.float32(0.1 / (b * s)),
            cfg,
            is_train=True,
            head_path_keys=("lm_head",),
            logits_dtype=jnp.float32,
            z_loss_multiplier=cfg.z_loss_multiplier,
            mtp_z_loss_multiplier=cfg.z_loss_multiplier,
        )
        return tot

      return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2)))(h_m, h_p, params)

    cfg_jax = _ce_cfg(
        dtype="bfloat16",
        z_loss_multiplier=1e-4,
        vocab_tiling_vocab_chunk_size=128,
        vocab_tiling_3mm_chunked=True,
        vocab_tiling_linear_ce_kernel="jax",
    )
    cfg_pl = _ce_cfg(
        dtype="bfloat16",
        z_loss_multiplier=1e-4,
        vocab_tiling_vocab_chunk_size=128,
        vocab_tiling_3mm_chunked=True,
        vocab_tiling_linear_ce_kernel="pallas",
    )
    with jax.set_mesh(mesh), logical_axis_rules(_RULES):
      loss_j, grads_j = _run(cfg_jax)
      loss_p, grads_p = _run(cfg_pl)

    self.assertLess(_rel_l2(loss_p, loss_j), 1e-4)
    self.assertLess(_tree_rel_l2(grads_p, grads_j), 5e-4)

  def test_3mm_hlo_eliminates_dynamic_update_slice(self):
    """Confirms 3-matmul JAX path eliminates FP32 V-chunk dynamic-update-slice vs 4-matmul path."""
    mesh = _mesh_fsdp8()
    b, s, e, v = 8, 16, 64, 256
    h_m = jax.device_put(jnp.ones((b, s, e), jnp.bfloat16), NamedSharding(mesh, P("fsdp", None, None)))
    h_p = jax.device_put(jnp.ones((b, s, e), jnp.bfloat16), NamedSharding(mesh, P("fsdp", None, None)))
    head = jax.device_put(jnp.ones((e, v), jnp.float32), NamedSharding(mesh, P("fsdp", None)))
    t_m = jax.device_put(jnp.zeros((b, s), jnp.int32), NamedSharding(mesh, P("fsdp", None)))
    t_p = jax.device_put(jnp.zeros((b, s), jnp.int32), NamedSharding(mesh, P("fsdp", None)))
    seg = jax.device_put(jnp.ones((b, s), jnp.int32), NamedSharding(mesh, P("fsdp", None)))
    data_m = {"targets": t_m, "targets_segmentation": seg}
    data_p = {"targets": t_p, "targets_segmentation": seg}

    def _compile_hlo(cfg):
      model = _DummyOutputHeadModel(mesh, head)
      gdef, params = nnx.split(model)

      def fn(hm, hp, p):
        def loss(a, c, pp):
          m = nnx.merge(gdef, pp)
          tot, *_ = vt.vocab_tiling_nnx_dual_loss(
              m,
              a,
              data_m,
              c,
              data_p,
              jnp.float32(1.0),
              jnp.float32(0.1),
              cfg,
              is_train=True,
              head_path_keys=("lm_head",),
              logits_dtype=jnp.float32,
              z_loss_multiplier=cfg.z_loss_multiplier,
              mtp_z_loss_multiplier=cfg.z_loss_multiplier,
          )
          return tot

        return jax.value_and_grad(loss, argnums=(0, 1, 2))(hm, hp, p)

      return jax.jit(fn).lower(h_m, h_p, params).as_text("hlo")

    with jax.set_mesh(mesh), logical_axis_rules(_RULES):
      hlo_3mm = _compile_hlo(
          _ce_cfg(dtype="bfloat16", vocab_tiling_vocab_chunk_size=64, vocab_tiling_3mm_chunked=True)
      )
      hlo_4mm = _compile_hlo(
          _ce_cfg(dtype="bfloat16", vocab_tiling_vocab_chunk_size=64, vocab_tiling_3mm_chunked=False)
      )

    # 3-matmul unified scan has 3 dots TOTAL (single unified Main+MTP scan: 1 fwd + 2 bwd = 3)
    # vs 4-matmul's 8 dots (4 per stream x 2 streams), and eliminates f32[4,64,64] DUS on grad_head!
    dots_3mm = hlo_3mm.count("dot(")
    dots_4mm = hlo_4mm.count("dot(")
    self.assertEqual(dots_3mm, 3)
    self.assertEqual(dots_4mm, 8)
    self.assertIn("f32[4,64,64]", hlo_4mm)
    self.assertNotIn("f32[4,64,64]", hlo_3mm)


class PleLookupOverhaulTest(parameterized.TestCase):
  """Tests PLE inv_order + strided dummy + capacity_factor + single-pass ragged_a2a."""

  @parameterized.named_parameters(
      ("cap_2_0_uniform", 2.0, False, False),
      ("cap_1_25_uniform", 1.25, False, False),
      ("cap_1_25_skewed_multiround", 1.25, False, True),
      ("ragged_a2a_uniform", 2.0, True, False),
      ("ragged_a2a_skewed", 2.0, True, True),
  )
  def test_ple_routed_lookup_bit_exact(self, cap_factor: float, use_ragged_a2a: bool, skewed: bool):
    mesh = _mesh_fsdp8()
    b, s, n_heads, emb_dim = 8, 32, 4, 32
    num_rows = 256  # 32 rows per FSDP shard
    key = jax.random.PRNGKey(123)
    k1, k2 = jax.random.split(key)

    table = jax.random.normal(k1, (num_rows, emb_dim), dtype=jnp.float32).astype(jnp.bfloat16)
    if skewed:
      # Force 80% of tokens to hit shard 0 (rows 0..31) so capacity_factor=1.25 triggers multi-round overflow!
      raw = jax.random.randint(k2, (b, s, n_heads), 0, num_rows, dtype=jnp.int32)
      mask = jax.random.uniform(jax.random.PRNGKey(999), (b, s, n_heads)) < 0.80
      ids = jnp.where(mask, raw % 32, raw)
    else:
      ids = jax.random.randint(k2, (b, s, n_heads), 0, num_rows, dtype=jnp.int32)

    table_sh = jax.device_put(table, NamedSharding(mesh, P("fsdp", None)))
    ids_sh = jax.device_put(ids, NamedSharding(mesh, P("fsdp", None, None)))

    with jax.set_mesh(mesh), logical_axis_rules(_RULES):
      ref = jax.jit(lambda t, i: t[i])(table_sh, ids_sh)
      out = jax.jit(
          lambda t, i: q38.routed_frozen_lookup(
              t, i, ("fsdp",), mesh, capacity_factor=cap_factor, use_ragged_a2a=use_ragged_a2a
          )
      )(table_sh, ids_sh)

    np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))

  def test_ple_ragged_a2a_has_no_while_loop(self):
    mesh = _mesh_fsdp8()
    table_sh = jax.device_put(jnp.ones((256, 32), jnp.bfloat16), NamedSharding(mesh, P("fsdp", None)))
    ids_sh = jax.device_put(jnp.zeros((8, 32, 4), jnp.int32), NamedSharding(mesh, P("fsdp", None, None)))

    with jax.set_mesh(mesh), logical_axis_rules(_RULES):
      hlo_loop = (
          jax.jit(
              lambda t, i: q38.routed_frozen_lookup(t, i, ("fsdp",), mesh, capacity_factor=1.25, use_ragged_a2a=False)
          )
          .lower(table_sh, ids_sh)
          .compile()
          .as_text()
      )
      hlo_r2a = (
          jax.jit(
              lambda t, i: q38.routed_frozen_lookup(t, i, ("fsdp",), mesh, capacity_factor=1.25, use_ragged_a2a=True)
          )
          .lower(table_sh, ids_sh)
          .compile()
          .as_text()
      )

    self.assertGreater(hlo_loop.count("while("), 0)
    self.assertEqual(hlo_r2a.count("while("), 0)


class HoistRsSafeAndHcUniformArTest(absltest.TestCase):
  """Verifies HC mixed-dtype AR elimination and MTP fc_hidden/fc_embedding hoisting."""

  def test_hc_excluded_from_bf16_hoist_and_mtp_hoist_grad_parity(self):
    mesh = _mesh_fsdp8()
    tok_sh = NamedSharding(mesh, P("fsdp", None))
    k0, k1 = jax.random.split(jax.random.key(42))
    inp = jax.device_put(jax.random.randint(k0, (8, 16), 1, 256, dtype=jnp.int32), tok_sh)
    tgt = jax.device_put(jax.random.randint(k1, (8, 16), 1, 256, dtype=jnp.int32), tok_sh)
    seg = jax.device_put(jnp.ones((8, 16), dtype=jnp.int32), tok_sh)
    pos = jax.device_put(jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :], (8, 16)), tok_sh)

    def _run_step(gather_once: bool, dtype: str, hc_kernel: str):
      cfg = _q38_small_cfg(
          dtype=dtype,
          weight_dtype="float32",
          gather_scanned_kernels_once=gather_once,
          hc_kernel=hc_kernel,
          mtp_num_layers=1,
      )
      with jax.set_mesh(mesh), logical_axis_rules(_RULES):
        model = q38.Qwen3_8FlashNextModel(cfg, mesh=mesh, sharding=DefaultSharding(), rngs=nnx.Rngs(0))
        model.decoder.set_remat(m3_core_remat.Remat(policy=cp.nothing_saveable))
        gdef, params, rest = nnx.split(model, nnx.Param, ...)
        abs_p = jax.eval_shape(lambda: params)
        ns_p = jax.tree.map(
            lambda v: NamedSharding(
                mesh, v.get_metadata().get("out_sharding", P()) if hasattr(v, "get_metadata") else P()
            ),
            abs_p,
            is_leaf=lambda n: isinstance(n, nnx.Variable),
        )
        ns_p = mt_sharding.apply_m3_default_named_sharding(abs_p, ns_p, mesh)
        sh_p = jax.tree.map(
            lambda v, s: v.replace(jax.device_put(v.get_value(), s.get_value() if hasattr(s, "get_value") else s)),
            params,
            ns_p,
            is_leaf=lambda n: isinstance(n, nnx.Variable),
        )

        def _loss(p, r):
          out = pre_train_tiled_ce.tiled_cross_entropy(
              nnx.merge(gdef, p, r),
              inp,
              tgt,
              config=cfg,
              loss_module=q38,
              is_train=True,
              positions=pos,
              segment_ids=seg,
              use_mtp=True,
              z_loss_multiplier=cfg.z_loss_multiplier,
          )
          return out.total_loss, out.metrics

        fn = jax.jit(jax.value_and_grad(_loss, has_aux=True))
        compiled = fn.lower(sh_p, rest).compile()
        (loss, _), grads = compiled(sh_p, rest)
        return float(loss), grads, compiled.as_text()

    # 1. FP32 exact gradient parity between gather_scanned_kernels_once=False and True (including MTP hoist).
    val_off, grads_off, _ = _run_step(False, "float32", "jax")
    val_on, grads_on, _ = _run_step(True, "float32", "jax")
    self.assertAlmostEqual(val_on, val_off, places=5)
    self.assertLess(_tree_rel_l2(grads_on, grads_off), 1e-5)

    # 2. BF16 compute + FP32 weights + hc_kernel='pallas' (interpret=True on CPU):
    #    Verify ZERO mixed-dtype `(bf16[...], f32[...]) all-reduce(...)` in compiled HLO!
    val_bf16, _, hlo_bf16 = _run_step(True, "bfloat16", "pallas")
    self.assertTrue(np.isfinite(val_bf16))
    for line in hlo_bf16.splitlines():
      if "all-reduce(" in line and "bf16[" in line and "f32[" in line:
        self.fail(f"Found mixed-dtype (bf16, f32) all-reduce in HLO: {line.strip()}")


class MoeScSplitAndRingEp4StageTest(parameterized.TestCase):
  """Tests SC0/SC1 split config wiring, CLI defaults, and 4-stage EP>1 moe_ring_ep=True."""

  def test_all_new_round4_cli_flags_default_backward_compatible(self):
    fields = mt_types.MaxTextConfig.model_fields
    for flag, expected in (
        ("vocab_tiling_3mm_chunked", False),
        ("vocab_tiling_linear_ce_kernel", "jax"),
        ("vocab_tiling_rs_sparse_core_id", -1),
        ("ple_routed_capacity_factor", 2.0),
        ("ple_use_ragged_a2a", False),
        ("moe_fsdp_reduce_scatter_sparse_core_id", -1),
    ):
      self.assertIn(flag, fields)
      self.assertEqual(fields[flag].default, expected)

  def test_sc0_sc1_config_wiring_and_validation(self):
    mesh_ep1 = _mesh_fsdp8()
    cfg_ep1 = _q38_small_cfg(
        moe_gather_weights_in_shard_map=True,
        moe_pin_sparse_core_fsdp_all_gathers=True,
        moe_fsdp_all_gather_sparse_core_id=0,
        moe_fsdp_reduce_scatter_sparse_core_id=1,
    )
    with jax.set_mesh(mesh_ep1), logical_axis_rules(_RULES):
      ex1 = m3_moe.moe_from_config(cfg_ep1, DefaultSharding())
    self.assertEqual(ex1.sparse_core_fsdp_core_id, 0)
    self.assertEqual(ex1.sparse_core_fsdp_rs_core_id, 1)

    # Non-zero AG SC id must NOT fail validate_moe_config.
    cfg_alt = _q38_small_cfg(
        moe_gather_weights_in_shard_map=True,
        moe_pin_sparse_core_fsdp_all_gathers=True,
        moe_fsdp_all_gather_sparse_core_id=1,
        moe_fsdp_reduce_scatter_sparse_core_id=0,
    )
    with jax.set_mesh(mesh_ep1), logical_axis_rules(_RULES):
      ex_alt = m3_moe.moe_from_config(cfg_alt, DefaultSharding())
    self.assertEqual(ex_alt.sparse_core_fsdp_core_id, 1)
    self.assertEqual(ex_alt.sparse_core_fsdp_rs_core_id, 0)

    # Ring EP (EP=4, FSDP=2) also wires SC0/SC1 pinning even when gather_in_shard_map=False.
    mesh_ep4 = _mesh_fsdp2_ep4()
    cfg_ring = _q38_small_cfg(
        ici_fsdp_parallelism=2,
        ici_expert_parallelism=4,
        moe_ring_ep=True,
        moe_gather_weights_in_shard_map=False,
        moe_pin_sparse_core_fsdp_all_gathers=True,
        moe_fsdp_all_gather_sparse_core_id=0,
        moe_fsdp_reduce_scatter_sparse_core_id=1,
    )
    with jax.set_mesh(mesh_ep4), logical_axis_rules(_RULES):
      ex_ring = m3_moe.moe_from_config(cfg_ring, DefaultSharding())
    self.assertEqual(ex_ring.sparse_core_fsdp_core_id, 0)
    self.assertEqual(ex_ring.sparse_core_fsdp_rs_core_id, 1)

  @parameterized.named_parameters(
      ("fp32_4stage_f32comb", "float32", True, False, False),
      ("bf16_4stage_f32comb", "bfloat16", True, True, False),
      ("bf16_4stage_bf16comb", "bfloat16", False, True, False),
      ("fp32_return_a2a", "float32", True, False, True),
  )
  def test_ring_ep_4stage_matches_ep1_lean_dispatch(
      self, dtype_str: str, combine_f32: bool, bf16_out: bool, return_a2a: bool
  ):
    dt = jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32
    b, s, d, m, e, k = 8, 16, 32, 32, 16, 2
    key = jax.random.PRNGKey(314)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)

    x_host = (jax.random.normal(k1, (b, s, d), dtype=jnp.float32) * 0.2).astype(dt)
    logits = jax.random.normal(k2, (b, s, e), dtype=jnp.float32)
    top_vals, indices_host = jax.lax.top_k(logits, k)
    weights_host = jax.nn.softmax(top_vals, axis=-1).astype(dt)
    w_gu_host = (jax.random.normal(k3, (e, d, 2 * m), dtype=jnp.float32) * 0.1).astype(dt)
    w_dn_host = (jax.random.normal(k4, (e, m, d), dtype=jnp.float32) * 0.1).astype(dt)
    upstream = jax.random.normal(k5, (b, s, d), dtype=jnp.float32)

    mesh_ep1 = _mesh_fsdp8()
    ex_ep1 = m3_moe.MoEExecutor(
        kind="gmm_v2",
        batch=("data", "fsdp", "expert"),
        experts="expert",
        mlp="tensor",
        weight_fsdp="fsdp",
        weight_fsdp_on_experts=True,
        lean_dispatch=True,
        lean_bf16_expert_out=bf16_out,
    )
    with jax.set_mesh(mesh_ep1), logical_axis_rules(_RULES):
      x1 = jax.device_put(x_host, NamedSharding(mesh_ep1, P("fsdp", None, None)))
      w1 = jax.device_put(weights_host, NamedSharding(mesh_ep1, P("fsdp", None, None)))
      i1 = jax.device_put(indices_host, NamedSharding(mesh_ep1, P("fsdp", None, None)))
      gu1 = jax.device_put(w_gu_host, NamedSharding(mesh_ep1, P("fsdp", None, None)))
      dn1 = jax.device_put(w_dn_host, NamedSharding(mesh_ep1, P("fsdp", None, None)))
      up1 = jax.device_put(upstream, NamedSharding(mesh_ep1, P("fsdp", None, None)))

      def fn_ep1(xx, ww, ggu, ddn):
        y = ex_ep1.fused(xx, ww, i1, ggu, ddn)
        return jnp.sum(y.astype(jnp.float32) * up1), y

      (_, y_ref), grads_ref = jax.jit(jax.value_and_grad(fn_ep1, argnums=(0, 1, 2, 3), has_aux=True))(
          x1, w1, gu1, dn1
      )

    mesh_ep4 = _mesh_fsdp2_ep4()
    ex_ep4 = m3_moe.MoEExecutor(
        kind="gmm_v2",
        batch=("data", "fsdp", "expert"),
        experts="expert",
        mlp="tensor",
        weight_fsdp=("fsdp", "expert"),
        weight_fsdp_on_experts=True,
        ring_ep=True,
        ring_buffer_factor=3.0,
        ring_combine_f32=combine_f32,
        ring_return_a2a=return_a2a,
        lean_bf16_expert_out=bf16_out,
        sparse_core_fsdp_core_id=0,
        sparse_core_fsdp_rs_core_id=1,
    )
    with jax.set_mesh(mesh_ep4), logical_axis_rules(_RULES):
      shd_tok = NamedSharding(mesh_ep4, P(("fsdp", "expert"), None, None))
      shd_w = NamedSharding(mesh_ep4, P(("fsdp", "expert"), None, None))
      x4 = jax.device_put(x_host, shd_tok)
      w4 = jax.device_put(weights_host, shd_tok)
      i4 = jax.device_put(indices_host, shd_tok)
      gu4 = jax.device_put(w_gu_host, shd_w)
      dn4 = jax.device_put(w_dn_host, shd_w)
      up4 = jax.device_put(upstream, shd_tok)

      def fn_ep4(xx, ww, ggu, ddn):
        y = ex_ep4.fused(xx, ww, i4, ggu, ddn)
        return jnp.sum(y.astype(jnp.float32) * up4), y

      (_, y_ring), grads_ring = jax.jit(jax.value_and_grad(fn_ep4, argnums=(0, 1, 2, 3), has_aux=True))(
          x4, w4, gu4, dn4
      )

    tol = 1e-5 if dtype_str == "float32" else (1.5e-2 if not combine_f32 else 5e-3)
    self.assertLess(_rel_l2(y_ring, y_ref), tol)
    for gr, ge in zip(grads_ring, grads_ref, strict=True):
      self.assertLess(_rel_l2(gr, ge), tol)

  def test_ring_ep_4stage_remat_cuts_ragged_dot_and_overflow_guards_nan(self):
    """Confirms `moe_mlpwi_0`/`moe_mlpwo` checkpoint tags cut bwd recompute GMMs & overflow yields NaN."""
    mesh_ep4 = _mesh_fsdp2_ep4()
    b, s, d, m, e, k = 8, 16, 32, 32, 16, 2
    key = jax.random.PRNGKey(9)
    k1, k2, k3, k4 = jax.random.split(key, 4)

    x_host = jax.random.normal(k1, (b, s, d), dtype=jnp.bfloat16) * 0.2
    top_vals, indices_host = jax.lax.top_k(jax.random.normal(k2, (b, s, e), dtype=jnp.float32), k)
    weights_host = jax.nn.softmax(top_vals, axis=-1).astype(jnp.bfloat16)
    w_gu_host = jax.random.normal(k3, (e, d, 2 * m), dtype=jnp.bfloat16) * 0.1
    w_dn_host = jax.random.normal(k4, (e, m, d), dtype=jnp.bfloat16) * 0.1

    ex_ep4 = m3_moe.MoEExecutor(
        kind="gmm_v2",
        batch=("data", "fsdp", "expert"),
        experts="expert",
        mlp="tensor",
        weight_fsdp=("fsdp", "expert"),
        weight_fsdp_on_experts=True,
        ring_ep=True,
        ring_buffer_factor=3.0,
        ring_combine_f32=False,
        lean_bf16_expert_out=True,
    )

    with jax.set_mesh(mesh_ep4), logical_axis_rules(_RULES):
      shd = NamedSharding(mesh_ep4, P(("fsdp", "expert"), None, None))
      x4 = jax.device_put(x_host, shd)
      w4 = jax.device_put(weights_host, shd)
      i4 = jax.device_put(indices_host, shd)
      gu4 = jax.device_put(w_gu_host, shd)
      dn4 = jax.device_put(w_dn_host, shd)

      def _count_ragged_dots(policy):
        @functools.partial(jax.checkpoint, policy=policy)
        def layer(xx, ww, ggu, ddn):
          return ex_ep4.fused(xx, ww, i4, ggu, ddn)

        def loss(xx, ww, ggu, ddn):
          return jnp.sum(layer(xx, ww, ggu, ddn).astype(jnp.float32) ** 2)

        jaxpr = jax.make_jaxpr(jax.value_and_grad(loss, argnums=(0, 1, 2, 3)))(x4, w4, gu4, dn4)
        return str(jaxpr).count("ragged_dot")

      n_full = _count_ragged_dots(cp.nothing_saveable)
      n_wi = _count_ragged_dots(cp.save_only_these_names("moe_mlpwi_0"))
      n_wi_wo = _count_ragged_dots(cp.save_only_these_names("moe_mlpwi_0", "moe_mlpwo"))
      self.assertLess(n_wi, n_full)
      self.assertLess(n_wi_wo, n_wi)

      # Overflow NaN guard: route all tokens to expert 0 with enough tokens so total (512) > cap (128).
      ex_ovf = dataclasses.replace(ex_ep4, ring_buffer_factor=0.5)
      x_ovf = jax.device_put(jnp.ones((b, 64, d), jnp.bfloat16), shd)
      w_ovf = jax.device_put(jnp.full((b, 64, k), 0.5, jnp.bfloat16), shd)
      all_zero_idx = jax.device_put(jnp.zeros((b, 64, k), jnp.int32), shd)
      y_ovf = jax.jit(lambda: ex_ovf.fused(x_ovf, w_ovf, all_zero_idx, gu4, dn4))()
      self.assertTrue(bool(jnp.all(jnp.isnan(y_ovf))))


if __name__ == "__main__":
  absltest.main()
