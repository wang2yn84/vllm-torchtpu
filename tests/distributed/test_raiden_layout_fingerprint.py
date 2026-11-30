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
"""Deviceless goldens for the Stage-3 physical-layout identity."""

import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

from .raiden_test_utils import FakeTensor, dsv4_materialization, glm_named_kv_caches


def _manifest(*, page_tokens=4096):
    storage = object()
    return rpm.PoolManifest(
        binding=rpm.BINDING_PRIVATE_TYPED,
        storages=[storage],
        pools=[
            rpm.PoolEntry(
                tag=rpm.TAG_FA,
                layer_name="model.layers.3.self_attn.attn",
                storage_index=0,
                base_offset_bytes=0,
                block_stride_bytes=page_tokens * 1024,
                num_blocks=16,
                regions=(
                    rpm.RegionSpec(
                        name="fa_payload",
                        offset_bytes=0,
                        stride_bytes=1024,
                        unit_bytes=512,
                        num_units=page_tokens,
                        units_per_stride=2,
                    ),
                ),
                dtype_tag="float8_e4m3fn",
            )
        ],
    )


def test_measured_fa_layout_fingerprint_golden(monkeypatch):
    monkeypatch.delenv("TPU_GDN_CONV_QK_PAIR_LAYOUT", raising=False)
    manifest = _manifest()
    fingerprint, payload = rlf.measured_fa_layout_fingerprint(
        manifest,
        layout_getter=lambda tensor: ([4, 3, 2, 1, 0], [[4, 128], [4, 1]], 0),
        package_version=lambda package: {
            "torch_tpu": "0.1.1.dev20260630090312",
            "libtpu": "0.0.42.1",
        }[package],
    )

    assert payload == {
        "schema": "qwen35-fa-raw-layout-fingerprint-v1",
        "torch_tpu": "0.1.1.dev20260630090312",
        "libtpu": "0.0.42.1",
        "minor_to_major": [4, 3, 2, 1, 0],
        "tiles": [[4, 128], [4, 1]],
        "element_size_in_bits": 8,
        "kv_layout": "layer-major",
        "gdn_conv_layout": "legacy-split-qk",
    }
    assert fingerprint == (
        "491e9b375a38f65d175e6e38919d29af59bf5149a2c617d0bea69872e3431b77"
    )
    assert (
        rlf.canonical_layout_fingerprint(dict(reversed(list(payload.items()))))
        == fingerprint
    )
    assert rlf.fa_page_tokens(manifest) == 4096


def test_block_major_fingerprint_names_the_layout(monkeypatch):
    monkeypatch.delenv("TPU_GDN_CONV_QK_PAIR_LAYOUT", raising=False)
    manifest = _manifest()
    versions = {"torch_tpu": "0.1.1.dev20260630090312", "libtpu": "0.0.42.1"}
    row_layout = ([5, 4, 3, 2, 1, 0], [[4, 128], [4, 1]], 8)
    page_layout = ([4, 3, 2, 1, 0], [[4, 128], [4, 1]], 8)
    bm_fingerprint, bm_payload = rlf.measured_fa_layout_fingerprint(
        manifest,
        block_major=True,
        layout_getter=lambda tensor: row_layout,
        package_version=versions.__getitem__,
    )
    lm_fingerprint, lm_payload = rlf.measured_fa_layout_fingerprint(
        manifest,
        layout_getter=lambda tensor: page_layout,
        package_version=versions.__getitem__,
    )
    assert bm_payload["kv_layout"] == "block-major"
    assert bm_payload["minor_to_major"] == [5, 4, 3, 2, 1, 0]
    assert lm_payload["kv_layout"] == "layer-major"
    assert bm_fingerprint != lm_fingerprint
    # Each layout accepts only its own rank.
    with pytest.raises(RuntimeError, match="minor-to-major"):
        rlf.measured_fa_layout_fingerprint(
            manifest,
            block_major=True,
            layout_getter=lambda tensor: page_layout,
            package_version=versions.__getitem__,
        )
    with pytest.raises(RuntimeError, match="minor-to-major"):
        rlf.measured_fa_layout_fingerprint(
            manifest,
            layout_getter=lambda tensor: row_layout,
            package_version=versions.__getitem__,
        )


def test_fingerprint_diverges_across_gdn_conv_layouts(monkeypatch):
    """A mixed-layout disagg pair must not share a fingerprint: the conv
    geometries are size-identical, so the layout version in the payload is
    the only thing that fails such a pair closed."""

    def measure():
        return rlf.measured_fa_layout_fingerprint(
            _manifest(),
            layout_getter=lambda tensor: ([4, 3, 2, 1, 0], [[4, 128], [4, 1]], 0),
            package_version=lambda package: "unused",
        )

    monkeypatch.setenv("TPU_GDN_CONV_QK_PAIR_LAYOUT", "1")
    pair_fingerprint, pair_payload = measure()
    monkeypatch.setenv("TPU_GDN_CONV_QK_PAIR_LAYOUT", "0")
    legacy_fingerprint, legacy_payload = measure()

    assert pair_payload["gdn_conv_layout"] == "qk-pair-v1"
    assert legacy_payload["gdn_conv_layout"] == "legacy-split-qk"
    assert pair_fingerprint != legacy_fingerprint


def _gdn_manifest(*, key_heads=2, value_heads=8, conv_itemsize=4, ssm_itemsize=4):
    """`_manifest` plus one GDN conv and one GDN SSM pool."""
    manifest = _manifest()
    head_dim = 128
    key_bytes = value_bytes = head_dim * conv_itemsize
    row = (2 * key_heads + value_heads) * head_dim * conv_itemsize
    conv = (
        rpm.RegionSpec("gdn_conv_q", 0, row, key_bytes, 3, key_heads),
        rpm.RegionSpec(
            "gdn_conv_k", key_heads * key_bytes, row, key_bytes, 3, key_heads
        ),
        rpm.RegionSpec(
            "gdn_conv_v", 2 * key_heads * key_bytes, row, value_bytes, 3, value_heads
        ),
    )
    head_bytes = head_dim * head_dim * ssm_itemsize
    ssm = (rpm.RegionSpec("gdn_ssm", 0, head_bytes, head_bytes, value_heads),)
    for tag, regions in (("gdn.conv.g0", conv), ("gdn.ssm.g0", ssm)):
        manifest.pools.append(
            rpm.PoolEntry(
                tag=tag,
                layer_name="model.layers.0.linear_attn",
                storage_index=0,
                base_offset_bytes=0,
                block_stride_bytes=4096 * 1024,
                num_blocks=16,
                regions=regions,
                dtype_tag="float8_e4m3fn",
            )
        )
    return manifest


def _measure_gdn(**kwargs):
    return rlf.measured_fa_layout_fingerprint(
        _gdn_manifest(**kwargs),
        layout_getter=lambda tensor: ([4, 3, 2, 1, 0], [[4, 128], [4, 1]], 0),
        package_version=lambda package: "unused",
    )


def test_fingerprint_pins_gdn_state_dtypes(monkeypatch):
    """Peers on different conv or SSM state dtypes must not pair: neither the
    layout version nor the FA geometry shows the state dtypes."""
    monkeypatch.delenv("TPU_GDN_CONV_QK_PAIR_LAYOUT", raising=False)
    fp32, payload = _measure_gdn()
    assert payload["gdn_state_unit_bytes"] == {
        "gdn_conv_k": 512,
        "gdn_conv_q": 512,
        "gdn_conv_v": 512,
        "gdn_ssm": 65536,
    }
    bf16_conv, _ = _measure_gdn(conv_itemsize=2)
    bf16_ssm, _ = _measure_gdn(ssm_itemsize=2)
    assert len({fp32, bf16_conv, bf16_ssm}) == 3


def test_gdn_state_fingerprint_ignores_head_sharding(monkeypatch):
    """A producer and a consumer sharding the GDN heads differently pair."""
    monkeypatch.delenv("TPU_GDN_CONV_QK_PAIR_LAYOUT", raising=False)
    full, _ = _measure_gdn(key_heads=2, value_heads=8)
    shard, _ = _measure_gdn(key_heads=1, value_heads=4)
    assert full == shard


@pytest.mark.parametrize(
    ("layout", "message"),
    [
        (([3, 4, 2, 1, 0], [[4, 128], [4, 1]], 8), "minor-to-major"),
        (([4, 3, 2, 1, 0], [[8, 128], [4, 1]], 8), "tile gate"),
        (([4, 3, 2, 1, 0], [[4, 128], [4, 1]], 16), "element-size"),
    ],
)
def test_measured_fa_layout_fingerprint_fails_closed(layout, message):
    with pytest.raises(RuntimeError, match=message):
        rlf.measured_fa_layout_fingerprint(
            _manifest(),
            layout_getter=lambda tensor: layout,
            package_version=lambda package: "unused",
        )


def test_fa_page_tokens_rejects_divergent_pool_geometry():
    manifest = _manifest()
    second = _manifest(page_tokens=1024).pools[0]
    manifest.pools.append(second)
    with pytest.raises(ValueError, match="differs across pools"):
        rlf.fa_page_tokens(manifest)


def _bf16_manifest(*, page_tokens=128, shape=(16, 128, 2, 2, 256), dtype_tag="bfloat16"):
    storage = FakeTensor(shape=shape, element_size=2, dtype=f"torch.{dtype_tag}")
    token_bytes = 2 * 2 * shape[-1] * 2
    return rpm.PoolManifest(
        binding=rpm.BINDING_PRIVATE_TYPED,
        storages=[storage],
        pools=[
            rpm.PoolEntry(
                tag=rpm.TAG_FA,
                layer_name="model.layers.3.self_attn.attn",
                storage_index=0,
                base_offset_bytes=0,
                block_stride_bytes=page_tokens * token_bytes,
                num_blocks=shape[0],
                regions=(
                    rpm.RegionSpec(
                        name="fa_payload",
                        offset_bytes=0,
                        stride_bytes=token_bytes,
                        unit_bytes=2 * shape[-1] * 2,
                        num_units=page_tokens,
                        units_per_stride=2,
                    ),
                ),
                dtype_tag=dtype_tag,
            )
        ],
    )


def test_measured_fa_layout_fingerprint_bf16_5d_and_zero_raw_bits(monkeypatch):
    monkeypatch.delenv("TPU_GDN_CONV_QK_PAIR_LAYOUT", raising=False)
    versions = {"torch_tpu": "0.1.1.dev20260630090312", "libtpu": "0.0.42.1"}
    manifest = _bf16_manifest()
    # raw_element_bits == 0 (common on TPU) must resolve from tensor.element_size() == 2
    fp_zero, payload_zero = rlf.measured_fa_layout_fingerprint(
        manifest,
        layout_getter=lambda tensor: ([4, 3, 2, 1, 0], [[2, 128], [2, 1]], 0),
        package_version=versions.__getitem__,
    )
    fp_explicit, payload_explicit = rlf.measured_fa_layout_fingerprint(
        manifest,
        layout_getter=lambda tensor: ([4, 3, 2, 1, 0], [[2, 128], [2, 1]], 16),
        package_version=versions.__getitem__,
    )
    assert fp_zero == fp_explicit
    assert payload_zero == payload_explicit
    assert payload_zero["element_size_in_bits"] == 16
    assert payload_zero["tiles"] == [[2, 128], [2, 1]]
    assert payload_zero["minor_to_major"] == [4, 3, 2, 1, 0]

    # Mixed FP8 <-> BF16 peers must produce distinct fingerprints (fail closed).
    fp_fp8, _ = rlf.measured_fa_layout_fingerprint(
        _manifest(page_tokens=128),
        layout_getter=lambda tensor: ([4, 3, 2, 1, 0], [[4, 128], [4, 1]], 8),
        package_version=versions.__getitem__,
    )
    assert fp_zero != fp_fp8


def test_measured_fa_layout_fingerprint_bf16_block_major(monkeypatch):
    monkeypatch.delenv("TPU_GDN_CONV_QK_PAIR_LAYOUT", raising=False)
    versions = {"torch_tpu": "0.1.1.dev20260630090312", "libtpu": "0.0.42.1"}
    bm_manifest = _bf16_manifest(shape=(16, 4, 128, 2, 2, 256))
    fp_bm, payload_bm = rlf.measured_fa_layout_fingerprint(
        bm_manifest,
        block_major=True,
        layout_getter=lambda tensor: ([5, 4, 3, 2, 1, 0], [[2, 128], [2, 1]], 16),
        package_version=versions.__getitem__,
    )
    assert payload_bm["kv_layout"] == "block-major"
    assert payload_bm["element_size_in_bits"] == 16
    assert payload_bm["tiles"] == [[2, 128], [2, 1]]
    assert fp_bm


@pytest.mark.parametrize(
    ("manifest_kwargs", "layout", "message"),
    [
        # BF16 storage with FP8 tiles must fail closed on tile gate.
        ({}, ([4, 3, 2, 1, 0], [[4, 128], [4, 1]], 16), "tile gate"),
        # TPU_ZERO_TIM_PRESLICED_KV=1 shape (N, n_slots, 1, 128, 128) fails packing-axis gate.
        (
            {"shape": (16, 26, 1, 128, 128)},
            ([4, 3, 2, 1, 0], [[2, 128], [2, 1]], 16),
            "packing-axis gate",
        ),
        # raw_element_bits disagrees with tensor.element_size() (2 bytes = 16 bits).
        ({}, ([4, 3, 2, 1, 0], [[4, 128], [4, 1]], 8), "element-size"),
        # dtype_tag disagrees with tensor.element_size().
        (
            {"dtype_tag": "float8_e4m3fn"},
            ([4, 3, 2, 1, 0], [[2, 128], [2, 1]], 0),
            "element-size",
        ),
        # Unsupported 32-bit element width fails closed.
        (
            {"dtype_tag": "float32"},
            ([4, 3, 2, 1, 0], [[1, 128], [1, 1]], 32),
            "element-size",
        ),
    ],
)
def test_measured_fa_layout_fingerprint_bf16_fails_closed(
    manifest_kwargs, layout, message
):
    manifest = _bf16_manifest(**manifest_kwargs)
    if manifest_kwargs.get("dtype_tag") == "float32":
        manifest.storages[0] = FakeTensor(
            shape=(16, 128, 4, 1, 256), element_size=4, dtype="torch.float32"
        )
    with pytest.raises(RuntimeError, match=message):
        rlf.measured_fa_layout_fingerprint(
            manifest,
            layout_getter=lambda tensor: layout,
            package_version=lambda package: "unused",
        )


def test_measured_fa_layout_fingerprint_private_typed_gdn_block_major_gate(monkeypatch):
    monkeypatch.delenv("TPU_GDN_CONV_QK_PAIR_LAYOUT", raising=False)
    manifest = _bf16_manifest()
    conv_storage = FakeTensor(shape=(16, 8, 1, 8192), element_size=4, dtype="torch.float32")
    manifest.storages.append(conv_storage)
    manifest.pools.append(
        rpm.PoolEntry(
            tag="gdn.conv.g0",
            layer_name="model.layers.0.linear_attn",
            storage_index=1,
            base_offset_bytes=0,
            block_stride_bytes=8 * 8192 * 4,
            num_blocks=16,
            regions=(
                rpm.RegionSpec("gdn_conv_q", 0, 8192 * 4, 512, 8, 16),
                rpm.RegionSpec("gdn_conv_k", 16 * 512, 8192 * 4, 512, 8, 16),
                rpm.RegionSpec("gdn_conv_v", 32 * 512, 8192 * 4, 512, 8, 32),
            ),
            dtype_tag="float32",
        )
    )

    def _bad_getter(tensor):
        if tensor is conv_storage:
            # Unpadded taps=3 layout where dim 0 (num_blocks) is NOT major.
            return ([3, 0, 2, 1], [[8, 128]], 32)
        return ([4, 3, 2, 1, 0], [[2, 128], [2, 1]], 16)

    with pytest.raises(RuntimeError, match="block-major gate"):
        rlf.measured_fa_layout_fingerprint(
            manifest,
            layout_getter=_bad_getter,
            package_version=lambda package: "unused",
        )

    def _good_getter(tensor):
        if tensor is conv_storage:
            return ([3, 1, 2, 0], [[8, 128]], 32)
        return ([4, 3, 2, 1, 0], [[2, 128], [2, 1]], 16)

    fp, payload = rlf.measured_fa_layout_fingerprint(
        manifest,
        layout_getter=_good_getter,
        package_version=lambda package: "unused",
    )
    assert fp
    assert payload["element_size_in_bits"] == 16


# ---------------------------------------------------------------------------
# GLM-5.2 MLA fingerprint (row-granular transfers).
# ---------------------------------------------------------------------------


def _glm_layout_getter(tensor):
    if len(tensor.shape) == 3:
        # DSv4's int32 word rows, as measured on TPU7x: one (8, 128) tile,
        # shrunk to the row count on pages under 8 rows.
        return ([2, 1, 0], [[min(8, tensor.shape[1]), 128]], 0)
    packing = tensor.shape[2]
    return ([3, 2, 1, 0], [[packing, 128], [packing, 1]], 0)


def _glm_versions(package):
    return {
        "torch_tpu": "torch-tpu-test-version",
        "libtpu": "libtpu-test-version",
    }[package]


@pytest.mark.parametrize(
    ("layout", "page_tokens", "message"),
    [
        (([2, 3, 1, 0], [[4, 128], [4, 1]], 0), 1024, "physical order"),
        (([3, 2, 1, 0], [[8, 128], [4, 1]], 0), 1024, "tile shape"),
        (None, 1024, "no materialized"),
        (([3, 2, 1, 0], [[4, 128], [4, 1]], 0), 512, "page geometry"),
    ],
)
def test_measured_glm_layout_fingerprint_fails_closed(layout, page_tokens, message):
    with pytest.raises(RuntimeError, match=message):
        rlf.measured_glm_layout_fingerprint(
            _glm_manifest(),
            page_tokens=page_tokens,
            layout_getter=lambda tensor: layout,
            package_version=lambda package: "unused",
        )


def _glm_manifest(**kwargs):
    return rpm.build_glm_mla_pool_manifest(
        named_kv_caches=glm_named_kv_caches(**kwargs),
        raw_tensors=(),
        block_size_tokens=1024,
    )


def test_measured_glm_layout_fingerprint_golden():
    fingerprint, payload = rlf.measured_glm_layout_fingerprint(
        _glm_manifest(),
        page_tokens=1024,
        layout_getter=_glm_layout_getter,
        package_version=_glm_versions,
    )

    # Per-page geometry only: prefill and decode admit different pool
    # capacities, so num_blocks must not enter the identity.
    assert payload == {
        "schema": "glm-mla-raw-layout-fingerprint-v1",
        "torch_tpu": "torch-tpu-test-version",
        "libtpu": "libtpu-test-version",
        "page_tokens": 1024,
        "layouts": {
            "mla.nope": {
                "page_shape": [1024, 4, 128],
                "row_bytes": 512,
                "minor_to_major": [3, 2, 1, 0],
                "tiles": [[4, 128], [4, 1]],
                "element_size_in_bits": 8,
            },
            "mla.rope": {
                "page_shape": [256, 4, 128],
                "row_bytes": 512,
                "minor_to_major": [3, 2, 1, 0],
                "tiles": [[4, 128], [4, 1]],
                "element_size_in_bits": 8,
            },
            "dsa.idx": {
                "page_shape": [256, 4, 256],
                "row_bytes": 1024,
                "minor_to_major": [3, 2, 1, 0],
                "tiles": [[4, 128], [4, 1]],
                "element_size_in_bits": 8,
            },
        },
    }
    assert fingerprint == (
        "bfea2b664510bfb11f87b5092431492fddaf535f0f321f01d59a79e139c3bc2b"
    )


def test_glm_fingerprint_rejects_shape_divergence_within_tag():
    manifest = _glm_manifest()
    divergent = _glm_manifest(rope_shape=(16, 256, 4, 256))
    rope_pool = next(p for p in divergent.pools if p.tag == rpm.TAG_MLA_ROPE)
    manifest.pools.append(rope_pool)
    manifest.storages.append(FakeTensor((16, 256, 4, 256), 1, dtype="torch.uint8"))
    manifest.pools[-1].storage_index = len(manifest.storages) - 1
    with pytest.raises(RuntimeError, match="disagree on shape"):
        rlf.measured_glm_layout_fingerprint(
            manifest,
            page_tokens=1024,
            layout_getter=_glm_layout_getter,
            package_version=lambda package: "unused",
        )


def _glm_sparsecore_manifest():
    # TPU_SPARSE_MLA_{NOPE,ROPE}_LAYOUT=sparsecore: uint32 word rows.
    named = glm_named_kv_caches()
    for idx in range(2):
        named[f"model.layers.{idx}.self_attn.mla_attn"] = (
            FakeTensor((16, 1024, 128), 4, dtype="torch.uint32"),
            FakeTensor((16, 256, 128), 4, dtype="torch.uint32"),
        )
    return rpm.build_glm_mla_pool_manifest(
        named_kv_caches=named, raw_tensors=(), block_size_tokens=1024
    )


def test_measured_glm_layout_fingerprint_accepts_sparsecore_rows():
    fingerprint, payload = rlf.measured_glm_layout_fingerprint(
        _glm_sparsecore_manifest(),
        page_tokens=1024,
        layout_getter=_glm_layout_getter,
        package_version=_glm_versions,
    )

    word_rows = {
        "row_bytes": 512,
        "minor_to_major": [2, 1, 0],
        "tiles": [[8, 128]],
        "element_size_in_bits": 32,
    }
    assert payload["layouts"]["mla.nope"] == word_rows | {"page_shape": [1024, 1, 128]}
    assert payload["layouts"]["mla.rope"] == word_rows | {"page_shape": [256, 1, 128]}
    # Same bytes per row, but a tensorcore peer must not pair with it.
    tensorcore, _ = rlf.measured_glm_layout_fingerprint(
        _glm_manifest(),
        page_tokens=1024,
        layout_getter=_glm_layout_getter,
        package_version=_glm_versions,
    )
    assert fingerprint != tensorcore


@pytest.mark.parametrize(
    ("layout", "page_tokens", "message"),
    [
        (([1, 2, 0], [[8, 128]], 0), 1024, "physical order"),
        (([2, 1, 0], [[8, 256]], 0), 1024, "tile shape"),
        (([2, 1, 0], [[3, 128]], 0), 1024, "tile shape"),
        (([2, 1, 0], [[8, 128]], 0), 512, "page geometry"),
    ],
)
def test_measured_glm_sparsecore_fingerprint_fails_closed(layout, page_tokens, message):
    def getter(tensor):
        return layout if len(tensor.shape) == 3 else _glm_layout_getter(tensor)

    with pytest.raises(RuntimeError, match=message):
        rlf.measured_glm_layout_fingerprint(
            _glm_sparsecore_manifest(),
            page_tokens=page_tokens,
            layout_getter=getter,
            package_version=lambda package: "unused",
        )


# ---------------------------------------------------------------------------
# DeepSeek-V4 fingerprint (per-role page geometry).
# ---------------------------------------------------------------------------


def _dsv4_manifest(**kwargs):
    named_kv_caches, kv_cache_groups = dsv4_materialization(**kwargs)
    return rpm.build_dsv4_pool_manifest(
        named_kv_caches=named_kv_caches, kv_cache_groups=kv_cache_groups, raw_tensors=()
    )


def test_measured_dsv4_layout_fingerprint_records_every_role():
    _, payload = rlf.measured_dsv4_layout_fingerprint(
        _dsv4_manifest(),
        layout_getter=_glm_layout_getter,
        package_version=_glm_versions,
    )

    assert payload["schema"] == "dsv4-raw-layout-fingerprint-v1"
    # No page_tokens key: the roles disagree on how many logical tokens sit on
    # a page, so the identity is per-tag page geometry instead.
    assert "page_tokens" not in payload
    assert set(payload["layouts"]) == {
        "dsv4.csa.nope.g0",
        "dsv4.csa.rope.g0",
        "dsv4.idx.g1",
        "dsv4.hca.g2",
        "dsv4.swa.g3",
        "dsv4.state.csa.g4",
        "dsv4.state.idx.g5",
        "dsv4.state.hca.g6",
    }
    # CSA is int32 word rows: packing-1 rows of the same 512 bytes.
    assert payload["layouts"]["dsv4.csa.nope.g0"] == {
        "page_shape": [256, 1, 128],
        "row_bytes": 512,
        "minor_to_major": [2, 1, 0],
        "tiles": [[8, 128]],
        "element_size_in_bits": 32,
    }
    assert payload["layouts"]["dsv4.hca.g2"]["page_shape"] == [512, 4, 128]
    assert payload["layouts"]["dsv4.idx.g1"]["row_bytes"] == 1024


def test_dsv4_fingerprint_matches_its_host_array_for_aliased_pools():
    _, payload = rlf.measured_dsv4_layout_fingerprint(
        _dsv4_manifest(),
        layout_getter=_glm_layout_getter,
        package_version=_glm_versions,
    )
    host = payload["layouts"]["dsv4.csa.nope.g0"]
    for aliased in ("dsv4.swa.g3", "dsv4.state.csa.g4", "dsv4.state.hca.g6"):
        assert payload["layouts"][aliased] == host


@pytest.mark.parametrize(
    ("layout", "message"),
    [
        (([2, 3, 1, 0], [[4, 128], [4, 1]], 0), "physical order"),
        (([2, 1, 0], [[8, 128], [4, 1]], 0), "tile shape"),
        # Taller than the 64-row RoPE page, so it would pad the page.
        (([2, 1, 0], [[128, 128]], 0), "tile shape"),
        (None, "no materialized"),
    ],
)
def test_measured_dsv4_layout_fingerprint_fails_closed(layout, message):
    with pytest.raises(RuntimeError, match=message):
        rlf.measured_dsv4_layout_fingerprint(
            _dsv4_manifest(),
            layout_getter=lambda tensor: layout,
            package_version=lambda package: "unused",
        )


def test_dsv4_fingerprint_admits_the_shrunk_tile_of_a_small_page():
    """At 16 tokens per page RoPE has 4 rows, which XLA tiles (4, 128)."""
    _, payload = rlf.measured_dsv4_layout_fingerprint(
        _dsv4_manifest(tokens_per_page=16),
        layout_getter=_glm_layout_getter,
        package_version=_glm_versions,
    )
    assert payload["layouts"]["dsv4.csa.rope.g0"]["tiles"] == [[4, 128]]


def test_dsv4_fingerprint_is_stable_across_pool_capacity():
    """Prefill and decode admit different block counts on the same layout."""
    small, _ = rlf.measured_dsv4_layout_fingerprint(
        _dsv4_manifest(num_blocks=16),
        layout_getter=_glm_layout_getter,
        package_version=_glm_versions,
    )
    large, _ = rlf.measured_dsv4_layout_fingerprint(
        _dsv4_manifest(num_blocks=64),
        layout_getter=_glm_layout_getter,
        package_version=_glm_versions,
    )
    assert small == large


def test_glm_stage_without_indexer_fingerprints_like_every_layer():
    # A pipeline stage holding only layer 1 has no indexer cache; with the
    # indexer class left out of the hash it matches a peer holding all.
    full = glm_named_kv_caches()
    layer = "model.layers.1.self_attn.mla_attn"
    stage = {layer: full[layer]}

    def fingerprint(named, **kwargs):
        manifest = rpm.build_glm_mla_pool_manifest(
            named_kv_caches=named,
            raw_tensors=(),
            block_size_tokens=1024,
            per_layer_tags=True,
        )
        return rlf.measured_glm_layout_fingerprint(
            manifest,
            page_tokens=1024,
            layout_getter=_glm_layout_getter,
            package_version=_glm_versions,
            **kwargs,
        )

    stage_fp, stage_payload = fingerprint(stage, hash_indexer=False)
    full_fp, full_payload = fingerprint(full, hash_indexer=False)
    assert stage_fp == full_fp
    assert set(full_payload["layouts"]) == {"mla.nope", "mla.rope"}
    assert fingerprint(full)[0] != full_fp
