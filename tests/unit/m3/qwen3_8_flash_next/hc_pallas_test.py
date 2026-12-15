# Copyright 2026 Google LLC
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

"""CPU-interpret parity tests for hc_kernel='pallas' against the JAX fused pre-block mix."""

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.m3.models.qwen3_8_flash_next import hc_pallas
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as modeling

EMB_DIM, HC_COUNT, HC_LOWRANK, B, S = 128, 4, 64, 2, 128


def _module(kernel, dtype):
  return modeling.Qwen3_8GatedResidual(
      emb_dim=EMB_DIM,
      hc_count=HC_COUNT,
      hc_lowrank=HC_LOWRANK,
      use_combine=True,
      fused=(kernel == "jax"),
      kernel=kernel,
      dtype=dtype,
      weight_dtype=dtype,
      rngs=nnx.Rngs(0),
  )


def _params(mod):
  return (
      mod.hc_norm.scale[...],
      mod.input_mix_weight_down.kernel[...],
      mod.input_mix_weight_up.kernel[...],
      mod.block_inject_weight.kernel[...],
  )


def _forward(x, p, mod, kernel):
  if kernel == "pallas":
    return hc_pallas.hc_pre_pallas(
        x,
        p[0],
        p[1],
        p[2],
        p[3],
        hc_count=mod.hc_count,
        eps=float(mod.eps),
        dtype=jnp.dtype(p[1].dtype),
        interpret=True,
    )
  cfg = (mod.hc_count, mod.emb_dim, float(mod.eps), jnp.dtype(p[1].dtype), mod.input_mix_weight_down.precision, True)
  return modeling._hc_pre(cfg, x, p[0], p[1], p[2], p[3])  # pylint: disable=protected-access


def _loss(x, p, mod, *, kernel, cot_mixed, cot_inject):
  mixed, inject = _forward(x, p, mod, kernel)
  return jnp.sum(mixed.astype(jnp.float32) * cot_mixed) + jnp.sum(inject.astype(jnp.float32) * cot_inject)


def _rel_l2(new, ref):
  a, b = np.asarray(new, np.float32), np.asarray(ref, np.float32)
  return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype,tol", [(jnp.float32, 1e-5), (jnp.bfloat16, 1e-2)])
def test_hc_pre_pallas_matches_fused_jax(dtype, tol):
  """Forward, inject gate and all parameter/input gradients match (bf16 differs by rounding only)."""
  mod = _module("jax", dtype)
  p = _params(mod)
  key = jax.random.key(7)
  x = (jax.random.normal(key, (B, S, HC_COUNT * EMB_DIM), jnp.float32) * 0.1).astype(dtype)
  cot_mixed = jax.random.normal(jax.random.fold_in(key, 1), (B, S, EMB_DIM), jnp.float32)
  cot_inject = jax.random.normal(jax.random.fold_in(key, 2), (B, S, HC_COUNT), jnp.float32)
  ref_out, new_out = _forward(x, p, mod, "jax"), _forward(x, p, mod, "pallas")
  assert _rel_l2(new_out[0], ref_out[0]) < tol
  assert _rel_l2(new_out[1], ref_out[1]) < tol
  ref_grad = jax.grad(_loss, argnums=(0, 1))(x, p, mod, kernel="jax", cot_mixed=cot_mixed, cot_inject=cot_inject)
  new_grad = jax.grad(_loss, argnums=(0, 1))(x, p, mod, kernel="pallas", cot_mixed=cot_mixed, cot_inject=cot_inject)
  assert _rel_l2(new_grad[0], ref_grad[0]) < tol
  for new, ref in zip(new_grad[1], ref_grad[1]):
    assert _rel_l2(new, ref) < tol


@pytest.mark.cpu_only
def test_default_hc_kernel_does_not_use_pallas():
  """hc_kernel='jax' is the default and its jaxpr contains no Pallas call."""
  mod = _module("jax", jnp.float32)
  p = _params(mod)
  x = jnp.ones((B, S, HC_COUNT * EMB_DIM), jnp.float32)
  cfg = (mod.hc_count, mod.emb_dim, float(mod.eps), jnp.dtype(p[1].dtype), mod.input_mix_weight_down.precision, True)
  jaxpr = jax.make_jaxpr(lambda x_: modeling._hc_pre(cfg, x_, p[0], p[1], p[2], p[3]))(x)  # pylint: disable=protected-access
  assert "pallas_call" not in str(jaxpr)
