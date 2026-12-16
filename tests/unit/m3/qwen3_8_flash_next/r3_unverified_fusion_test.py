# Copyright 2023-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit & HLO tests for unverified Round 3 Qwen3.8 fusion leaves:

1. `qwen38_fuse_gdn_z`: fuses `in_proj_z` into `w_qkv_ba_z` when `qwen38_fuse_shared_projections=True`.
2. `qwen38_gather_embed_table`: all-gathers `token_embedder` in compute dtype before local lookup.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

from absl.testing import absltest
from flax import nnx
from flax.linen import logical_axis_rules
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.configs import pyconfig
from maxtext.m3.core.sharding import DefaultSharding
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as q38
from maxtext.utils import sharding as mt_sharding

_RULES = (
    ("batch", "fsdp"),
    ("embed", "fsdp"),
    ("experts", "expert"),
    ("expert_embed", "fsdp"),
    ("expert_mlp", "tensor"),
    ("mlp", "tensor"),
    ("vocab", "tensor"),
    ("length", None),
)


def _mesh_fsdp8() -> Mesh:
  devs = jax.devices()
  if len(devs) < 8:
    raise unittest.SkipTest(f"Requires >= 8 devices, got {len(devs)}")
  return Mesh(np.array(devs[:8]).reshape(8, 1, 1), ("fsdp", "expert", "tensor"))


def _rel_l2(a, b) -> float:
  a32 = np.asarray(a, dtype=np.float32)
  b32 = np.asarray(b, dtype=np.float32)
  return float(np.linalg.norm(a32 - b32) / max(float(np.linalg.norm(b32)), 1e-12))


def _tree_rel_l2(t1, t2) -> float:
  l1, l2 = jax.tree.leaves(t1), jax.tree.leaves(t2)
  assert len(l1) == len(l2)
  num = sum(float(np.sum((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2)) for a, b in zip(l1, l2))
  den = sum(float(np.sum(np.asarray(b, np.float32) ** 2)) for b in l2)
  return (num**0.5) / max(den**0.5, 1e-12)


def _small_q38_cfg(**overrides) -> SimpleNamespace:
  cfg = dict(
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
      use_ple_layer=False,
      ple_layer_id=1,
      ple_embed_dim=64,
      ple_conv_kernel_size=4,
      ngram_size=3,
      heads_per_ngram=2,
      ngram_vocab_size_base=128,
      make_ngram_vocab_size_divisible_by=8,
      ple_seed=1234,
      ple_eos_token_id=0,
      ple_routed_lookup=False,
      ple_table_gather_layout=False,
      ple_peel_first_cycle=False,
      mtp_num_layers=0,
      tie_word_embeddings=False,
      logits_via_embedding=False,
      dtype="float32",
      weight_dtype="float32",
      scan_layers=True,
      scan_cycle_unroll=1,
      qwen38_scan_remat_prevent_cse=False,
      qwen38_peeled_remat_prevent_cse=True,
      qwen38_unroll_single_scan_cycle=False,
      qwen38_fuse_shared_projections=True,
      qwen38_fuse_gdn_z=False,
      qwen38_gather_embed_table=False,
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
      logical_axis_rules=_RULES,
      ici_fsdp_parallelism=8,
      ici_expert_parallelism=1,
      ici_tensor_parallelism=1,
  )
  cfg.update(overrides)
  return SimpleNamespace(**cfg)


class R3UnverifiedFusionTest(absltest.TestCase):

  def test_gdn_fuse_z_fwd_bwd_parity_and_hlo_dot_reduction(self):
    """`qwen38_fuse_gdn_z=True` matches unfused fwd/bwd and removes `in_proj_z` GEMM from HLO."""
    mesh = _mesh_fsdp8()
    x_sh = NamedSharding(mesh, P("fsdp", None, None))
    k0, k1 = jax.random.split(jax.random.key(7))
    x_f32 = jax.device_put(jax.random.normal(k0, (8, 16, 64), jnp.float32) * 0.2, x_sh)
    w_loss = jax.device_put(jax.random.normal(k1, (8, 16, 64), jnp.float32), x_sh)

    def _run(fuse_z: bool, dt: jnp.dtype):
      with jax.set_mesh(mesh), logical_axis_rules(_RULES):
        gdn = q38.Qwen3_8GatedDeltaNet(
            emb_dim=64,
            num_k_heads=2,
            num_v_heads=4,
            head_k_dim=8,
            head_v_dim=8,
            chunk_size=8,
            conv_kernel_size=4,
            output_gate_activation="sigmoid",
            chunk_inverse="solve",
            dtype=dt,
            weight_dtype=jnp.float32,
            sharding=DefaultSharding(),
            fuse_shared_projections=True,
            fuse_gdn_z=fuse_z,
            rngs=nnx.Rngs(0),
        )
        gdef, params, rest = nnx.split(gdn, nnx.Param, ...)
        x_in = x_f32.astype(dt)

        def loss_fn(p, x):
          y = nnx.merge(gdef, p, rest)(x)
          return jnp.sum(y.astype(jnp.float32) * w_loss)

        vg = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))
        hlo = vg.lower(params, x_in).as_text("hlo")
        val, (gp, gx) = vg(params, x_in)
        return float(val), gp, gx, hlo

    # FP32 exact parity + HLO check
    v_off, gp_off, gx_off, hlo_off = _run(False, jnp.float32)
    v_on, gp_on, gx_on, hlo_on = _run(True, jnp.float32)
    self.assertLess(abs(v_on - v_off) / max(abs(v_off), 1e-12), 1e-5)
    self.assertLess(_rel_l2(gx_on, gx_off), 1e-5)
    self.assertLess(_tree_rel_l2(gp_on, gp_off), 1e-5)
    self.assertLess(hlo_on.count("dot("), hlo_off.count("dot("))

    # BF16 parity
    vb_off, gpb_off, gxb_off, _ = _run(False, jnp.bfloat16)
    vb_on, gpb_on, gxb_on, _ = _run(True, jnp.bfloat16)
    self.assertLess(abs(vb_on - vb_off) / max(abs(vb_off), 1e-12), 5e-3)
    self.assertLess(_rel_l2(gxb_on, gxb_off), 5e-3)
    self.assertLess(_tree_rel_l2(gpb_on, gpb_off), 5e-3)

  def test_gather_embed_table_fwd_bwd_parity_and_hlo_ag(self):
    """`qwen38_gather_embed_table=True` matches default lookup fwd/bwd and all-gathers in compute dtype."""
    mesh = _mesh_fsdp8()
    tok_sh = NamedSharding(mesh, P("fsdp", None))
    k0, k1 = jax.random.split(jax.random.key(19))
    inp = jax.device_put(jax.random.randint(k0, (8, 16), 1, 256, jnp.int32), tok_sh)
    w_loss = jax.device_put(
        jax.random.normal(k1, (8, 16, 64), jnp.float32), NamedSharding(mesh, P("fsdp", None, None))
    )

    def _run(gather_emb: bool, dtype_str: str):
      cfg = _small_q38_cfg(dtype=dtype_str, weight_dtype="float32", qwen38_gather_embed_table=gather_emb)
      with jax.set_mesh(mesh), logical_axis_rules(_RULES):
        dec = q38.Qwen3_8Decoder(cfg, sharding=DefaultSharding(), rngs=nnx.Rngs(0))
        gdef, params, rest = nnx.split(dec, nnx.Param, ...)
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

        def loss_fn(p, r):
          out = nnx.merge(gdef, p, r)(inp)
          return jnp.sum(out.astype(jnp.float32) * w_loss)

        fn = jax.jit(jax.value_and_grad(loss_fn))
        compiled = fn.lower(sh_p, rest).compile()
        val, grads = compiled(sh_p, rest)
        return float(val), grads, compiled.as_text()

    # FP32 exact parity
    v_off, g_off, _ = _run(False, "float32")
    v_on, g_on, _ = _run(True, "float32")
    self.assertLess(abs(v_on - v_off) / max(abs(v_off), 1e-12), 1e-5)
    self.assertLess(_tree_rel_l2(g_on, g_off), 1e-5)

    # BF16 parity + verify compute-dtype all-gather of token_embedder [256, 64] appears in HLO
    vb_off, gb_off, _ = _run(False, "bfloat16")
    vb_on, gb_on, hlo_on = _run(True, "bfloat16")
    self.assertLess(abs(vb_on - vb_off) / max(abs(vb_off), 1e-12), 5e-3)
    self.assertLess(_tree_rel_l2(gb_on, gb_off), 5e-3)
    self.assertIn("bf16[256,64]", hlo_on)

  def test_pyconfig_flags_default_off_and_parse(self):
    """Both PR #2 flags default OFF and parse cleanly via `pyconfig.initialize`."""
    base_yml = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))),
        "src",
        "maxtext",
        "configs",
        "base.yml",
    )
    cfg_def = pyconfig.initialize(
        ["test", base_yml, "model_name=qwen3.8-flash-next", "skip_jax_distributed_system=true"]
    )
    self.assertFalse(cfg_def.qwen38_fuse_gdn_z)
    self.assertFalse(cfg_def.qwen38_gather_embed_table)

    cfg_on = pyconfig.initialize(
        [
            "test",
            base_yml,
            "model_name=qwen3.8-flash-next",
            "qwen38_fuse_shared_projections=true",
            "qwen38_fuse_gdn_z=true",
            "qwen38_gather_embed_table=true",
            "skip_jax_distributed_system=true",
        ]
    )
    self.assertTrue(cfg_on.qwen38_fuse_gdn_z)
    self.assertTrue(cfg_on.qwen38_gather_embed_table)


if __name__ == "__main__":
  absltest.main()
