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

"""CPU parity for `moe_lean_bf16_expert_out` on the `moe_lean_dispatch` path.

Requires the `moe_lean_dispatch` patch (C1 `03-moe-lean-dispatch.diff`) to be integrated first.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core.sharding import create_mesh


def _inputs(dtype):
  """Deterministic small bf16 routed-expert inputs."""
  k0, k1, k2 = jax.random.split(jax.random.key(0), 3)
  b, s, d, e, top_k, mlp = 2, 8, 16, 4, 2, 12
  x = jax.random.normal(k0, (b, s, d), dtype=jnp.float32).astype(dtype)
  logits = jax.random.normal(k1, (b, s, e), dtype=jnp.float32)
  indices = jax.lax.top_k(logits, top_k)[1].astype(jnp.int32)
  weights = jax.random.uniform(k2, (b, s, top_k), minval=0.1, maxval=1.0).astype(jnp.float32)
  keys = jax.random.split(jax.random.fold_in(k0, 1), 3)
  wi_0 = (jax.random.normal(keys[0], (e, d, mlp), dtype=jnp.float32) / np.sqrt(d)).astype(dtype)
  wi_1 = (jax.random.normal(keys[1], (e, d, mlp), dtype=jnp.float32) / np.sqrt(d)).astype(dtype)
  wo = (jax.random.normal(keys[2], (e, mlp, d), dtype=jnp.float32) / np.sqrt(mlp)).astype(dtype)
  return x, weights, indices, wi_0, wi_1, wo


def _value_and_grads(executor, args, cotangent):
  x, weights, indices, wi_0, wi_1, wo = args

  def loss(x_, weights_, wi_0_, wi_1_, wo_):
    out = m3_moe.routed_experts(x_, weights_, indices, wi_0_, wi_1_, wo_, executor=executor)
    return jnp.sum(out.astype(jnp.float32) * cotangent)

  with jax.set_mesh(create_mesh(devices=jax.devices()[:1])):
    return jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 4))(x, weights, wi_0, wi_1, wo)


def _rel_l2(new, ref):
  a, b = np.asarray(new, np.float32), np.asarray(ref, np.float32)
  return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


@pytest.mark.cpu_only
def test_bf16_expert_out_changes_rounding_only():
  """bf16 expert-output rows keep the weighted combine in float32; loss/grads stay close."""
  args = _inputs(jnp.bfloat16)
  cotangent = jax.random.normal(jax.random.key(5), args[0].shape, jnp.float32)
  base = m3_moe.MoEExecutor("gmm_v2", lean_dispatch=True)
  bf16 = m3_moe.MoEExecutor("gmm_v2", lean_dispatch=True, lean_bf16_expert_out=True)
  ref_loss, ref_grads = _value_and_grads(base, args, cotangent)
  new_loss, new_grads = _value_and_grads(bf16, args, cotangent)
  assert _rel_l2(new_loss, ref_loss) < 2e-2
  for new, ref in zip(new_grads, ref_grads):
    assert _rel_l2(new, ref) < 2e-2


@pytest.mark.cpu_only
def test_bf16_expert_out_adds_bf16_buffers_to_the_program():
  """Static evidence that the switch changes the expert-output buffer dtype in the jaxpr."""
  args = _inputs(jnp.bfloat16)
  counts = {}
  for ex, label in (
      (m3_moe.MoEExecutor("gmm_v2", lean_dispatch=True), "f32"),
      (m3_moe.MoEExecutor("gmm_v2", lean_dispatch=True, lean_bf16_expert_out=True), "bf16"),
  ):
    with jax.set_mesh(create_mesh(devices=jax.devices()[:1])):
      jaxpr = str(jax.make_jaxpr(lambda a, ex_=ex: m3_moe.routed_experts(*a, executor=ex_))(args))
    counts[label] = jaxpr.count("bf16")
  assert counts["bf16"] > counts["f32"]
