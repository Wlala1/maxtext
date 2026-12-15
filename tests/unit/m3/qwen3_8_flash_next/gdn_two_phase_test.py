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

"""Parity tests for the two-phase chunked GDN recurrence (`gdn_two_phase`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.m3.models.qwen3_8_flash_next.modeling_qwen3_8_flash_next import jax_chunk_gated_delta_rule


def _rel_l2(new, ref):
  a, b = np.asarray(new, np.float32), np.asarray(ref, np.float32)
  return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _inner_padding_segment_ids(b, s):
  """Two segments with segment-0 padding blocks inside a document (12-12 layout lesson)."""
  seg = np.ones((b, s), dtype=np.int32)
  for row in range(b):
    seg[row, 11:15] = 0
    seg[row, 33:37] = 0
    seg[row, 47:51] = 0
    seg[row, 15:33] = 2
    seg[row, 37:] = 3
  return jnp.asarray(seg)


def _loss(args, *, segment_ids, chunk_size, two_phase, cotangent):
  out, state = jax_chunk_gated_delta_rule(
      *args,
      chunk_size=chunk_size,
      output_final_state=True,
      segment_ids=segment_ids,
      two_phase=two_phase,
  )
  return jnp.sum(out.astype(jnp.float32) * cotangent) + 1e-4 * jnp.sum(state.astype(jnp.float32) ** 2)


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["unpacked", "packed", "packed_inner_padding"])
@pytest.mark.parametrize("num_v_heads", [2, 6])
def test_two_phase_matches_scan_with_packed_padding(layout, num_v_heads):
  """Forward, final state and gradients match the default scan, including inner padding blocks."""
  b, s, h_k, d_k, d_v, chunk_size = 2, 256, 2, 16, 16, 64
  keys = jax.random.split(jax.random.key(20261213), 6)
  args = (
      jax.random.normal(keys[0], (b, s, h_k, d_k), jnp.float32),
      jax.random.normal(keys[1], (b, s, h_k, d_k), jnp.float32),
      jax.random.normal(keys[2], (b, s, num_v_heads, d_v), jnp.float32),
      -jax.random.uniform(keys[3], (b, s, num_v_heads), jnp.float32) * 0.1,
      jax.random.uniform(keys[4], (b, s, num_v_heads), jnp.float32),
  )
  cotangent = jax.random.normal(keys[5], (b, s, num_v_heads, d_v), jnp.float32)
  segment_ids = _inner_padding_segment_ids(b, s) if layout == "packed_inner_padding" else None
  if layout == "packed":
    segment_ids = jnp.asarray(
        np.tile(np.concatenate([np.ones(20), 2 * np.ones(24), 3 * np.ones(28), np.zeros(s - 72)]), (b, 1))
    ).astype(jnp.int32)
  kw = {"chunk_size": chunk_size, "output_final_state": True, "segment_ids": segment_ids}
  ref_out, ref_state = jax_chunk_gated_delta_rule(*args, two_phase=False, **kw)
  new_out, new_state = jax_chunk_gated_delta_rule(*args, two_phase=True, **kw)
  np.testing.assert_array_equal(np.asarray(new_out), np.asarray(ref_out))
  np.testing.assert_array_equal(np.asarray(new_state), np.asarray(ref_state))
  loss_kw = {"segment_ids": segment_ids, "chunk_size": chunk_size, "cotangent": cotangent}
  ref_grads = jax.grad(_loss, argnums=0)(args, two_phase=False, **loss_kw)
  new_grads = jax.grad(_loss, argnums=0)(args, two_phase=True, **loss_kw)
  for new, ref in zip(new_grads, ref_grads):
    assert _rel_l2(new, ref) < 1e-5
