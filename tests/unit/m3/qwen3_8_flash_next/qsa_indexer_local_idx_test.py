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

"""QSA indexer local-index switch tests, including document-internal padding blocks.

Layouts A/B are the 12-12 `idx4_probe.py` layouts: b=2, s=80, c=4, token_budget=16, 160
(token, row) positions per case. A padding run *inside* a document drops a block start, which is
exactly the case where the prefix-sum rewrite (`da15d78e0` / `dcbed4fe`) disagrees with the
block-sparse consumer's `(pos - doc_start) // c` interpretation.
"""

from flax import nnx
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.configs.types import Qwen3_8FlashNext
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as modeling

B, S, C = 2, 80, 4
ONES = lambda: jnp.ones((B, S), dtype=jnp.int32)  # pylint: disable=unnecessary-lambda-assignment
SEG_A = ONES().at[0, 18:38].set(2).at[0, 38:44].set(0).at[0, 44:].set(3).at[1, :5].set(0).at[1, 31:].set(2)
MASK_A = ONES().at[0, 72:].set(0).at[1, 27:31].set(0)
SEG_B = ONES().at[0, 30:52].set(2).at[0, 52:].set(3).at[1, 22:48].set(2).at[1, 48:60].set(3).at[1, 60:].set(4)
MASK_B = ONES().at[0, 11:15].set(0).at[0, 47:51].set(0).at[1, 7:11].set(0).at[1, 33:37].set(0).at[1, 62:66].set(0)
SEG_B_ONLY = SEG_B.at[0, 11:15].set(0).at[0, 47:51].set(0).at[1, 7:11].set(0).at[1, 33:37].set(0).at[1, 62:66].set(0)
# Two padding runs inside document 1 of layout A; layout B has 2/3 runs per row inside documents.
LAYOUTS = (
    ("A test layout", MASK_A, SEG_A, SEG_A),
    ("B multi-doc + inner padding", MASK_B, SEG_B_ONLY, SEG_B),
)
MODES = (("mask only", "mask", None), ("segment ids only", None, "seg1"), ("mask + segment ids", "mask", "seg2"))


def _build(mode):
  """Builds the indexer and the deterministic inputs used by every layout."""
  rope = modeling.Qwen3_8RotaryEmbedding(
      head_dim=64, partial_rotary_factor=0.5, rope_theta=10000.0, mrope_section=(6, 5, 5)
  )
  ix = modeling.Qwen3_8QSAIndexer(
      emb_dim=64,
      index_n_heads=4,
      index_kv_heads=1,
      index_head_dim=32,
      token_budget=16,
      compress_ratio=C,
      dtype=jnp.float32,
      weight_dtype=jnp.float32,
      local_idx_mode=mode,
      rngs=nnx.Rngs(17),
  )
  x = jnp.array(np.random.default_rng(1411).standard_normal((B, S, 64)), dtype=jnp.float32)
  cos, sin = rope(x, np.tile(np.arange(S, dtype=np.int32), (B, 1)))
  return ix, x, cos, sin


def _inputs(m_kind, s_kind, mask, seg1, seg2):
  return (mask if m_kind else None), ((seg1 if s_kind == "seg1" else seg2) if s_kind else None)


def _call(ix, x, cos, sin, *, mask, seg, token_mask):
  return np.asarray(
      ix(x, (cos, sin), attention_mask=mask, segment_ids=seg, return_token_mask=token_mask, block_chunk_size=3)[1]
  )


def _differing(ref, new):
  return int(((ref != new).any(axis=-1)).sum())


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", LAYOUTS, ids=["A", "B"])
@pytest.mark.parametrize("mode", MODES, ids=["mask", "seg", "mask+seg"])
def test_default_gather_paths_agree_with_inner_padding(layout, mode):
  """Default 'gather' mode: training path == token-mask path on all padding layouts (G5 invariant)."""
  ix, x, cos, sin = _build("gather")
  mask, seg = _inputs(mode[1], mode[2], layout[1], layout[2], layout[3])
  ref = _call(ix, x, cos, sin, mask=mask, seg=seg, token_mask=True)
  new = _call(ix, x, cos, sin, mask=mask, seg=seg, token_mask=False)
  assert _differing(ref, new) == 0


# Differing (token, row) positions for the prefix rewrite against the gather formula, from the 12-12
# `idx4_probe.py` audit of the efficiency-port branch (which had this rewrite always on). Layout A's
# segment-id modes have no document-internal padding, so they agree; every other cell has some.
EXPECTED_PREFIX_DIFFS = {
    ("A", "mask"): 39,
    ("A", "seg"): 0,
    ("A", "mask+seg"): 0,
    ("B", "mask"): 114,
    ("B", "seg"): 34,
    ("B", "mask+seg"): 34,
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", LAYOUTS, ids=["A", "B"])
@pytest.mark.parametrize("mode", MODES, ids=["mask", "seg", "mask+seg"])
def test_prefix_mismatch_is_confined_to_inner_padding(layout, mode):
  """Prefix mode reproduces exactly the known 12-12 mismatch pattern on inner-padding layouts."""
  gix, x, cos, sin = _build("gather")
  pix, _, _, _ = _build("prefix")
  mask, seg = _inputs(mode[1], mode[2], layout[1], layout[2], layout[3])
  ref = _call(gix, x, cos, sin, mask=mask, seg=seg, token_mask=True)
  prefix = _call(pix, x, cos, sin, mask=mask, seg=seg, token_mask=False)
  mode_id = {"mask only": "mask", "segment ids only": "seg", "mask + segment ids": "mask+seg"}[mode[0]]
  assert _differing(ref, prefix) == EXPECTED_PREFIX_DIFFS[(layout[0][0], mode_id)]


@pytest.mark.cpu_only
def test_prefix_matches_gather_without_inner_padding():
  """On a layout with only document-boundary/end padding, the rewrite is exactly equivalent."""
  mask = ONES().at[0, 72:].set(0)
  seg = ONES().at[0, 18:38].set(2).at[0, 38:44].set(0).at[0, 44:].set(3).at[1, 31:].set(2)
  gix, x, cos, sin = _build("gather")
  pix, _, _, _ = _build("prefix")
  ref = _call(gix, x, cos, sin, mask=mask, seg=seg, token_mask=True)
  prefix = _call(pix, x, cos, sin, mask=mask, seg=seg, token_mask=False)
  assert _differing(ref, prefix) == 0


@pytest.mark.cpu_only
def test_config_requires_layout_assertion_for_prefix():
  """Fail-fast: prefix mode cannot be enabled without the no-inner-padding assertion."""
  with pytest.raises(ValueError, match="qsa_indexer_prefix_no_inner_padding=true"):
    Qwen3_8FlashNext(qsa_indexer_local_idx="prefix")
  cfg = Qwen3_8FlashNext(qsa_indexer_local_idx="prefix", qsa_indexer_prefix_no_inner_padding=True)
  assert cfg.qsa_indexer_local_idx == "prefix"
  assert Qwen3_8FlashNext().qsa_indexer_local_idx == "gather"
