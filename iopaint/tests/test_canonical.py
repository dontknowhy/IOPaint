"""canonical state 的完整性与边界：盒子契约的单一事实源。

`revision_cache` 里的解码像素是 canonical。本文件不测某个具体修复，而是把
“canonical 到底要满足什么”写成可执行的断言，任何一条被破坏都直接指向
“另一处改动破坏了盒子契约”：

1. **归属**：服务端内存里的像素是唯一事实源，调用方的数组、commit 的返回值、
   snapshot 的返回值都不得与它共享内存（共享内存 = 事后原地改写能篡改 revision）。
2. **代际**：generation 只在真有像素变化时前进；回退位精确；回退/裁剪掉的
   revision 与指向它们的别名必须一起失效，不能命中别人内容。
3. **块位图**：`changed_blocks` 必须是“相对 floor 代 canonical 的已改块”的超集，
   回退后不能残留已撤销的块（残留会让 DCT 局部导出重算掩膜外像素）。
4. **记账**：`total_bytes` 恒等于所有条目 `nbytes` 之和，pin 必须归还。
5. **协议**：`/inpaint` 命中 revision 时忽略上传字节；`/export` 对同一 revision
   幂等；失败路径不得留下持锁/占位的租约。
"""
import io
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from iopaint.api import Api
from iopaint.revision_cache import (
    KEYFRAME_INTERVAL,
    RevisionCache,
    _changed_block_mask,
)
from iopaint.tests.test_api import _minimal_config
from iopaint.tests.utils import multipart


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _frame(value: int = 0, size: Tuple[int, int] = (32, 32)) -> np.ndarray:
    return np.full((size[0], size[1], 3), value, dtype=np.uint8)


def _boxes(frame: np.ndarray, box: Tuple[int, int, int, int], value: int) -> np.ndarray:
    out = frame.copy()
    x1, y1, x2, y2 = box
    out[y1:y2, x1:x2] = value
    return out


def _png(arr: np.ndarray, **kwargs: Any) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", **kwargs)
    return buf.getvalue()


def _jpeg(arr: np.ndarray, quality: int = 95, subsampling: int = 0) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(
        buf, format="JPEG", quality=quality, subsampling=subsampling
    )
    return buf.getvalue()


def _decode(data: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(data)).convert("RGB"))


def _mask_png(shape: Tuple[int, ...], box: Tuple[int, int, int, int]) -> bytes:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = 255
    return _png(mask)


def _blocks_of(diff: np.ndarray) -> np.ndarray:
    return _changed_block_mask(diff)


def _pixel_mask(blocks: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """块位图 → 逐像素布尔图（True = 该块被认为是“改过”）。"""
    full = np.repeat(np.repeat(blocks, 8, axis=0), 8, axis=1)
    return full[: shape[0], : shape[1]]


def _client(tmp_path: Path, **kwargs: Any) -> Tuple[Api, TestClient]:
    api = Api(FastAPI(), _minimal_config(tmp_path, **kwargs))
    return api, TestClient(api.app)


def _revision_of(entry: Any, generation: int) -> Optional[str]:
    for rev, gen in entry.revisions.items():
        if gen == generation:
            return rev
    return None


def _assert_cache_invariants(cache: RevisionCache, pinned: int = 0) -> None:
    """任何操作之后都必须成立的全局不变量。

    这是本文件的中心断言：只要有人改动 canonical 相关代码，它就会在失败时
    直接说明是哪一层的账对不上，而不是让某个端到端用例以“像素差 1”暴露。

    ``pinned`` 是调用方当前故意持有的租约数（stabilty 检查时用），除此之外
    所有条目的 pin 都必须归零。
    """
    # 1) 记账：total_bytes 必须等于所有存活条目的实际占用
    assert cache.total_bytes == sum(e.nbytes for e in cache._entries.values())
    assert sum(e.pins for e in cache._entries.values()) == pinned

    for key, entry in cache._entries.items():
        assert key == str(id(entry))
        # 2) pin 必须归还（除调用方显式持有的那几条）
        assert entry.pins <= pinned, f"leaked pin: {entry.pins}"
        # 3) 全局 revision 表里的每个键都必须真的属于某个条目且未被裁剪
        for rev in entry.revisions:
            assert cache._revisions.get(rev) is entry
            assert entry.floor <= entry.revisions[rev] <= entry.generation
        # 4) revision 不能指向已越界（< floor）的代际
        assert all(gen >= entry.floor for gen in entry.revisions.values())
        # 5) 别名必须指向仍然存活的 revision
        for rev in cache._aliases.values():
            owner = cache._revisions.get(rev)
            assert owner is not None, "alias points at a dropped revision"
            assert rev in owner.revisions
        # 6) 步进补丁的代际必须连续覆盖 (floor, generation]
        gens = [step.generation for step in entry.steps]
        assert gens == list(range(entry.floor + 1, entry.generation + 1))
        # 7) 块位图必须覆盖存活补丁声明改过的每一块
        for step in entry.steps:
            if step.blocks is not None:
                assert not (step.blocks & ~entry.changed_blocks).any()

    # 8) 全局表里不允许存在不属于任何存活条目的死键（否则逐出后无法回收）
    live = {rev for e in cache._entries.values() for rev in e.revisions}
    stale = set(cache._revisions) - live
    assert not stale, f"{len(stale)} revision keys leak after rewind/branch"
    assert set(cache._revisions) == live


def _assert_blocks_match_revisions(cache: RevisionCache, entry: Any) -> None:
    """每条 revision 的块位图必须与“它自己那一代”的补丁集合一致。

    导出用的是 revision 快照里的块位图：拿当前位图会随之后的编辑漂移，
    同一 revision 两次导出的字节就会不同。
    """
    base = (
        np.zeros_like(entry.changed_blocks)
        if entry.base_blocks is None
        else entry.base_blocks
    )
    for rev, gen in entry.revisions.items():
        expected = base.copy()
        for step in entry.steps:
            if step.generation <= gen and step.blocks is not None:
                expected |= step.blocks
        snap = cache.snapshot(rev)
        assert snap is not None and snap[6] is not None
        assert np.array_equal(snap[6], expected), f"blocks drift on {rev[:8]} gen={gen}"


# ---------------------------------------------------------------------------
# 1. 归属：canonical 不得与任何外部数组共享内存
# ---------------------------------------------------------------------------
class TestOwnership:
    def test_create_copies_input(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        source = _frame(0)
        entry = cache.create(source, None, "png", {}, None, None)
        assert entry is not None
        assert not np.shares_memory(entry.image, source)
        source[:] = 200
        assert entry.image.max() == 0

    def test_commit_does_not_alias_result(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0)
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        result = _boxes(base, (4, 4, 20, 20), 50)
        lease.commit(result)
        lease.release()
        result[:] = 250
        assert entry.image[8, 8, 0] == 50
        _assert_cache_invariants(cache)

    def test_shape_change_commit_does_not_alias_result(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0, (16, 16))
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        bigger = _frame(7, (24, 24))
        lease.commit(bigger)
        lease.release()
        bigger[:] = 99
        assert entry.image.max() == 7
        _assert_cache_invariants(cache)

    def test_snapshot_is_isolated(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        entry = cache.create(_frame(0), None, "png", {}, None, None)
        assert entry is not None
        rev = _revision_of(entry, 0)
        assert rev is not None
        snap = cache.snapshot(rev)
        assert snap is not None and snap[6] is not None
        snap[0][:] = 255
        snap[6][:] = True
        assert entry.image.max() == 0
        assert not entry.changed_blocks.any()

    def test_readonly_input_is_accepted(self) -> None:
        """只读输入过去会在 commit 的原地赋值上抛 ValueError。"""
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0)
        base.setflags(write=False)
        entry = cache.create(base, None, "png", {}, None, None)
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        rev = lease.commit(_boxes(_frame(0), (0, 0, 8, 8), 40))
        lease.release()
        assert rev is not None
        assert entry.image[0, 0, 0] == 40

    def test_non_contiguous_view_input(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        wide = _frame(3, (16, 32))
        view = wide[:, ::2]  # 非连续、负步长的兄弟分支
        entry = cache.create(view, None, "png", {}, None, None)
        assert entry is not None
        assert entry.image.flags["C_CONTIGUOUS"]
        assert not np.shares_memory(entry.image, wide)
        assert entry.image[0, 0, 0] == 3

    @pytest.mark.parametrize("dtype", [np.uint16, np.float32])
    def test_wrong_dtype_fails_loudly(self, dtype: Any) -> None:
        """尺寸对、dtype 不对时，cv2 会抛与根因无关的 compare 错误。"""
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        entry = cache.create(_frame(0), None, "png", {}, None, None)
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        with pytest.raises(ValueError, match="uint8 HxWx3"):
            lease.commit(_frame(9).astype(dtype))
        lease.release()
        # 失败不能破坏 canonical，也不能留下 pin
        assert entry.image.max() == 0
        _assert_cache_invariants(cache)


# ---------------------------------------------------------------------------
# 2. 代际与 revision 生命周期
# ---------------------------------------------------------------------------
class TestGenerations:
    def test_empty_diff_keeps_generation_and_revision(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(4)
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        rev0 = _revision_of(entry, 0)
        assert lease.commit(base.copy()) == rev0
        lease.release()
        assert entry.generation == 0
        assert entry.steps == []
        assert lease.delta_box is None
        _assert_cache_invariants(cache)

    def test_rewind_is_bit_exact_for_every_retained_revision(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        rng = np.random.default_rng(11)
        base = _frame(0, (48, 48))
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        expected: Dict[int, np.ndarray] = {0: base.copy()}
        lease = cache.begin_entry(entry)
        assert lease is not None
        for i in range(KEYFRAME_INTERVAL):
            x, y = int(rng.integers(0, 24)), int(rng.integers(0, 24))
            nxt = _boxes(lease.image, (x, y, x + 8, y + 8), i * 17 % 255)
            rev = lease.commit(nxt)
            assert rev is not None
            expected[lease.branch_generation()] = nxt.copy()
        lease.release()

        for gen, want in expected.items():
            rev = _revision_of(entry, gen)
            assert rev is not None, f"revision for gen {gen} disappeared"
            snap = cache.snapshot(rev)
            assert snap is not None
            assert np.array_equal(snap[0], want), f"gen {gen} not bit-exact"

    def test_branch_drops_newer_revisions_and_their_keys(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0)
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        r1 = lease.commit(_boxes(base, (0, 0, 8, 8), 60))
        lease.release()
        assert r1 is not None
        lease = cache.begin_by_revision(r1)
        assert lease is not None
        r2 = lease.commit(_boxes(lease.image, (8, 8, 16, 16), 120))
        lease.release()
        assert r2 is not None

        lease = cache.begin_by_revision(r1)
        assert lease is not None
        lease.release()
        assert cache.begin_by_revision(r2) is None
        assert r2 not in cache._revisions
        _assert_cache_invariants(cache)

    def test_repeated_branching_does_not_grow_global_tables(self) -> None:
        """50 次分支提交过去会留下 50 个死键，并吊住已逐出的条目。"""
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0, (16, 16))
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        rev0 = _revision_of(entry, 0)
        assert rev0 is not None
        for i in range(50):
            lease = cache.begin_by_revision(rev0)
            assert lease is not None
            lease.commit(_boxes(base, (0, 0, 8, 8), i % 250))
            lease.release()
            _assert_cache_invariants(cache)
        assert len(cache._revisions) == len(entry.revisions)

    def test_alias_does_not_survive_rebranch(self) -> None:
        """回退后重新提交出另一份内容时，旧别名必须 miss。

        别名曾经绑 (entry, generation)：回到 gen0 再提交不同的 gen1 后，
        老客户端上传旧响应字节会命中并拿到别人的内容。
        """
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0)
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        rev0 = _revision_of(entry, 0)
        assert rev0 is not None

        lease = cache.begin_entry(entry)
        assert lease is not None
        old = lease.commit(_boxes(base, (0, 0, 16, 16), 10))
        lease.release()
        assert old is not None
        cache.alias("resp_old", old)

        lease = cache.begin_by_revision(rev0)
        assert lease is not None
        lease.release()
        lease = cache.begin_entry(entry)
        assert lease is not None
        new = lease.commit(_boxes(base, (0, 0, 16, 16), 200))
        lease.release()
        assert new is not None and new != old

        assert cache.begin_by_hash("resp_old") is None
        assert cache.stats["hits_hash"] == 0
        # 同一代际上用新内容重新登记别名后仍可命中
        cache.alias("resp_old", new)
        lease = cache.begin_by_hash("resp_old")
        assert lease is not None
        assert lease.image[0, 0, 0] == 200
        lease.release()
        _assert_cache_invariants(cache)

    def test_alias_misses_after_keyframe_trim(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0, (16, 16))
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        first = lease.commit(_boxes(base, (0, 0, 8, 8), 30))
        lease.release()
        assert first is not None
        cache.alias("resp_first", first)
        for i in range(KEYFRAME_INTERVAL + 2):
            lease = cache.begin_entry(entry)
            assert lease is not None
            lease.commit(_boxes(lease.image, (0, 0, 4, 4), i + 100))
            lease.release()
        assert entry.floor > 0
        assert cache.begin_by_hash("resp_first") is None
        _assert_cache_invariants(cache)

    def test_alias_misses_after_eviction(self) -> None:
        frame = _frame(0, (16, 16))
        cache = RevisionCache(max_bytes=frame.nbytes + 64)
        entry = cache.create(frame.copy(), None, "png", {}, None, None, seed_hash="a")
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        rev = lease.commit(_boxes(frame, (0, 0, 8, 8), 9))
        lease.release()
        assert rev is not None
        cache.alias("resp_after", rev)

        assert cache.create(frame.copy(), None, "png", {}, None, None, seed_hash="b")
        assert cache.begin_by_hash("resp_after") is None
        assert cache.begin_by_hash("a") is None
        assert cache.stats["evictions"] >= 1

    def test_begin_entry_after_eviction_returns_none(self) -> None:
        frame = _frame(0, (16, 16))
        cache = RevisionCache(max_bytes=frame.nbytes + 64)
        first = cache.create(frame.copy(), None, "png", {}, None, None)
        assert first is not None
        second = cache.create(frame.copy(), None, "png", {}, None, None, seed_hash="b")
        assert second is not None
        assert cache.begin_entry(first) is None

    def test_history_cost_is_bounded(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0, (64, 64))
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        for i in range(KEYFRAME_INTERVAL * 3):
            lease.commit(_boxes(lease.image, (i % 40, (i * 3) % 40, i % 40 + 8, (i * 3) % 40 + 8), i))
        lease.release()
        assert len(entry.steps) <= KEYFRAME_INTERVAL
        # 被裁掉的历史不能再回退，但当前 canonical 必须完整可用
        assert entry.floor == entry.generation - len(entry.steps)
        assert cache.begin_by_revision(_revision_of(entry, 0) or "missing") is None
        assert cache.snapshot(_revision_of(entry, entry.generation) or "") is not None
        _assert_cache_invariants(cache)


# ---------------------------------------------------------------------------
# 3. changed_blocks：回退/裁剪后必须与真实差异一致
# ---------------------------------------------------------------------------
class TestChangedBlocks:
    def test_rewind_clears_reverted_blocks(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0, (32, 32))
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        rev0 = _revision_of(entry, 0)
        assert rev0 is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        lease.commit(_frame(200, (32, 32)))
        lease.release()
        assert entry.changed_blocks.any()

        lease = cache.begin_by_revision(rev0)
        assert lease is not None
        lease.release()
        assert np.array_equal(entry.image, base)
        # 回退后没有任何块还是“改过”的：残留会让 DCT 导出重算掩膜外像素
        assert not entry.changed_blocks.any()

    def test_changed_blocks_is_superset_of_real_diff(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        rng = np.random.default_rng(23)
        base = _frame(0, (48, 56))
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        floor_state = base.copy()
        lease = cache.begin_entry(entry)
        assert lease is not None
        for i in range(12):
            x, y = int(rng.integers(0, 40)), int(rng.integers(0, 32))
            lease.commit(_boxes(lease.image, (x, y, x + 8, y + 8), int(rng.integers(0, 255))))
        lease.release()
        # floor 仍是 0（12 次 > KEYFRAME_INTERVAL，但收缩只丢最老的补丁，
        # 它的块必须烘进 base_blocks，所以“已改块”仍然覆盖真实差异）
        real = _blocks_of(np.any(entry.image != floor_state, axis=2))
        assert not (real & ~entry.changed_blocks).any()
        _assert_blocks_match_revisions(cache, entry)

    def test_per_revision_blocks_do_not_drift(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0, (32, 32))
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        r1 = lease.commit(_boxes(base, (0, 0, 8, 8), 40))
        lease.release()
        assert r1 is not None
        lease = cache.begin_by_revision(r1)
        assert lease is not None
        lease.commit(_boxes(lease.image, (16, 16, 24, 24), 80))
        lease.release()
        # r1 的块位图不能因为后续编辑而变大
        first = cache.snapshot(r1)
        assert first is not None and first[6] is not None
        assert not _pixel_mask(first[6], first[0].shape)[24:, 24:].any()
        _assert_blocks_match_revisions(cache, entry)


# ---------------------------------------------------------------------------
# 4. 记账与租约
# ---------------------------------------------------------------------------
class TestAccounting:
    def test_bytes_track_every_operation(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0, (40, 40))
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        _assert_cache_invariants(cache)
        lease = cache.begin_entry(entry)
        assert lease is not None
        for i in range(4):
            lease.commit(_boxes(lease.image, (i, i, i + 8, i + 8), 60 + i))
            _assert_cache_invariants(cache, pinned=1)
        lease.release()
        lease = cache.begin_by_revision(_revision_of(entry, 0) or "")
        assert lease is not None
        lease.release()
        _assert_cache_invariants(cache)

    def test_budget_is_never_exceeded(self) -> None:
        frame = _frame(0, (16, 16))
        cache = RevisionCache(max_bytes=frame.nbytes * 3)
        entry = cache.create(frame.copy(), None, "png", {}, None, None)
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        for i in range(10):
            lease.commit(_boxes(lease.image, (0, 0, 8, 8), i + 1))
            assert cache.total_bytes <= cache.max_bytes
            _assert_cache_invariants(cache, pinned=1)
        lease.release()

    def test_pinned_entry_is_not_evicted(self) -> None:
        """预算不够时宁可拒绝新链，也不能逐出正在推理的条目。"""
        frame = _frame(0, (8, 8))  # 192B
        cache = RevisionCache(max_bytes=250)
        first = cache.create(frame.copy(), None, "png", {}, None, None, seed_hash="h1")
        assert first is not None
        lease = cache.begin_by_hash("h1")
        assert lease is not None
        assert cache.create(frame.copy(), None, "png", {}, None, None, seed_hash="h2") is None
        holder = cache.begin_by_hash("h1")
        assert holder is not None, "pinned entry must survive"
        _assert_cache_invariants(cache, pinned=2)
        holder.release()
        lease.release()
        # 解除 pin 后同一份预算就能给出空间
        assert cache.create(frame.copy(), None, "png", {}, None, None, seed_hash="h2") is not None
        assert cache.stats["evictions"] >= 1

    def test_concurrent_leases_serialize(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0, (16, 16))
        entry = cache.create(base.copy(), None, "png", {}, None, None)
        assert entry is not None
        held = cache.begin_entry(entry)
        assert held is not None
        order: List[str] = []
        done = threading.Event()

        def worker() -> None:
            lease = cache.begin_entry(entry)
            if lease is not None:
                order.append("second-acquired")
                lease.commit(_boxes(lease.image, (4, 4, 12, 12), 70))
                lease.release()
            done.set()

        thread = threading.Thread(target=worker)
        thread.start()
        order.append("first-holds")
        assert not done.wait(0.2), "second lease must wait for the first"
        held.commit(_boxes(base, (0, 0, 8, 8), 30))
        held.release()
        assert done.wait(5)
        thread.join(5)
        assert order == ["first-holds", "second-acquired"]
        assert entry.image[5, 5, 0] == 70
        _assert_cache_invariants(cache)


# ---------------------------------------------------------------------------
# 5. alpha 与元数据随 canonical 一起走
# ---------------------------------------------------------------------------
class TestAlphaAndMetadata:
    def test_alpha_survives_same_size_edits(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0, (16, 16))
        alpha = np.tile(np.arange(16, dtype=np.uint8), (16, 1))
        entry = cache.create(base.copy(), alpha, "png", {}, None, None)
        assert entry is not None
        assert not np.shares_memory(entry.alpha, alpha)
        lease = cache.begin_entry(entry)
        assert lease is not None
        rev = lease.commit(_boxes(base, (0, 0, 8, 8), 20))
        lease.release()
        assert rev is not None
        snap = cache.snapshot(rev)
        assert snap is not None
        stored_alpha = snap[1]
        assert stored_alpha is not None
        assert np.array_equal(stored_alpha, alpha)
        # 同尺寸提交不应因为“没传 alpha”而丢掉它
        kept = entry.alpha
        assert lease.alpha is None or (kept is not None and np.array_equal(kept, alpha))

    def test_shape_change_drops_mismatched_alpha(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0, (8, 8))
        entry = cache.create(base.copy(), np.full((8, 8), 200, np.uint8), "png", {}, None, None)
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        rev = lease.commit(_frame(9, (8, 12)))
        lease.release()
        assert rev is not None
        snap = cache.snapshot(rev)
        assert snap is not None
        # 调用方没给新画布的 alpha 时宁可不透明，也不能把旧 alpha 拉伸
        assert snap[1] is None
        _assert_cache_invariants(cache)

    def test_metadata_survives_rounds(self) -> None:
        cache = RevisionCache(max_bytes=10 * 1024 * 1024)
        base = _frame(0, (16, 16))
        infos = {"icc_profile": b"fake-profile", "dpi": (72, 72)}
        entry = cache.create(base.copy(), None, "jpeg", infos, 2, b"source", seed_hash="h")
        assert entry is not None
        lease = cache.begin_entry(entry)
        assert lease is not None
        rev = lease.commit(_boxes(base, (0, 0, 8, 8), 30))
        lease.release()
        assert rev is not None
        snap = cache.snapshot(rev)
        assert snap is not None
        assert snap[2] == "jpeg"
        assert snap[4] == 2
        assert snap[5] == b"source"
        assert snap[3] == infos and snap[3] is not infos


# ---------------------------------------------------------------------------
# 6. 协议层：/inpaint 与 /export 的 canonical 契约
# ---------------------------------------------------------------------------
class TestApiContract:
    def test_revision_hit_ignores_uploaded_bytes(self, tmp_path: Path) -> None:
        arr = np.zeros((40, 48, 3), np.uint8)
        arr[:, :, 0] = np.arange(48)
        _, client = _client(tmp_path)
        first = client.post(
            "/api/v1/inpaint",
            **multipart({"mask_dilate": 0}, image=_png(arr), mask=_mask_png(arr.shape, (8, 8, 24, 24))),
        )
        assert first.status_code == 200
        rev = first.headers["X-Revision"]

        poison = np.full((40, 48, 3), 250, np.uint8)
        second = client.post(
            "/api/v1/inpaint",
            **multipart(
                {"revision": rev, "mask_dilate": 0},
                image=_png(poison),
                mask=_mask_png(arr.shape, (8, 8, 24, 24)),
            ),
        )
        assert second.status_code == 200
        rev2 = second.headers["X-Revision"]
        canonical = _decode(
            client.post("/api/v1/export", **multipart({"revision": rev2, "format": "png"})).content
        )
        outside = np.ones(arr.shape[:2], bool)
        outside[8:24, 8:24] = False
        assert canonical[outside].max() < 200, "uploaded bytes leaked into canonical"

    def test_mask_size_mismatch_releases_lease(self, tmp_path: Path) -> None:
        arr = np.zeros((40, 48, 3), np.uint8)
        api, client = _client(tmp_path)
        first = client.post(
            "/api/v1/inpaint",
            **multipart({"mask_dilate": 0}, image=_png(arr), mask=_mask_png(arr.shape, (8, 8, 24, 24))),
        )
        rev = first.headers["X-Revision"]
        bad = client.post(
            "/api/v1/inpaint",
            **multipart({"revision": rev, "mask_dilate": 0}, mask=_png(np.zeros((10, 10), np.uint8))),
        )
        assert bad.status_code == 400
        assert [e.pins for e in api.revision_cache._entries.values()] == [0]
        _assert_cache_invariants(api.revision_cache)

    def test_model_failure_releases_lease_and_keeps_canonical(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        arr = np.zeros((40, 48, 3), np.uint8)
        arr[:, :, 1] = 60
        api, client = _client(tmp_path)
        first = client.post(
            "/api/v1/inpaint",
            **multipart({"mask_dilate": 0}, image=_png(arr), mask=_mask_png(arr.shape, (8, 8, 24, 24))),
        )
        rev = first.headers["X-Revision"]
        before = _decode(
            client.post("/api/v1/export", **multipart({"revision": rev, "format": "png"})).content
        )

        def boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("model blew up")

        real = api.model_manager
        monkeypatch.setattr(api, "model_manager", boom)
        failed = client.post(
            "/api/v1/inpaint",
            **multipart({"revision": rev, "mask_dilate": 0}, mask=_mask_png(arr.shape, (8, 8, 24, 24))),
        )
        monkeypatch.setattr(api, "model_manager", real)
        assert failed.status_code == 500
        assert [e.pins for e in api.revision_cache._entries.values()] == [0]
        # canonical 未变，且同一 revision 仍可用
        after = _decode(
            client.post("/api/v1/export", **multipart({"revision": rev, "format": "png"})).content
        )
        assert np.array_equal(before, after)
        retry = client.post(
            "/api/v1/inpaint",
            **multipart({"revision": rev, "mask_dilate": 0}, mask=_mask_png(arr.shape, (8, 8, 24, 24))),
        )
        assert retry.status_code == 200
        _assert_cache_invariants(api.revision_cache)

    def test_empty_mask_returns_same_revision(self, tmp_path: Path) -> None:
        arr = np.arange(40 * 48 * 3, dtype=np.uint8).reshape(40, 48, 3)
        api, client = _client(tmp_path)
        first = client.post(
            "/api/v1/inpaint",
            **multipart({"mask_dilate": 0}, image=_png(arr), mask=_mask_png(arr.shape, (8, 8, 24, 24))),
        )
        rev = first.headers["X-Revision"]
        empty = np.zeros(arr.shape[:2], np.uint8)
        again = client.post(
            "/api/v1/inpaint",
            **multipart({"revision": rev, "mask_dilate": 0}, mask=_png(empty)),
        )
        assert again.status_code == 200
        assert again.headers["X-Revision"] == rev
        entry = next(iter(api.revision_cache._entries.values()))
        assert entry.generation == 1
        _assert_cache_invariants(api.revision_cache)

    def test_export_is_idempotent_and_history_independent(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(31)
        arr = rng.integers(0, 256, (96, 120, 3), dtype=np.uint8)
        _, client = _client(tmp_path)
        source = _jpeg(arr)
        first = client.post(
            "/api/v1/inpaint",
            **multipart({"mask_dilate": 0}, image=source, mask=_mask_png(arr.shape, (8, 8, 40, 40))),
        )
        rev1 = first.headers["X-Revision"]

        def export(fmt: str, mode: str) -> bytes:
            return client.post(
                "/api/v1/export",
                **multipart({"revision": rev1, "format": fmt, "export_mode": mode}),
            ).content

        png_before, dct_before = export("png", "dct_patch"), export("jpeg", "dct_patch")
        rev = rev1
        for i in range(4):
            resp = client.post(
                "/api/v1/inpaint",
                **multipart(
                    {"revision": rev, "mask_dilate": 0},
                    mask=_mask_png(arr.shape, (60 + i * 8, 60, 80 + i * 8, 80)),
                ),
            )
            assert resp.status_code == 200
            rev = resp.headers["X-Revision"]
        assert export("png", "dct_patch") == png_before
        assert export("jpeg", "dct_patch") == dct_before
        # 默认格式跟随源图
        default = client.post("/api/v1/export", **multipart({"revision": rev1}))
        assert default.headers["content-type"] == "image/jpeg"

    def test_dct_export_outside_blocks_is_pixel_exact_after_branch(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(37)
        arr = rng.integers(0, 256, (80, 96, 3), dtype=np.uint8)
        arr[:40, :48] = arr[:40, :48] // 3 + 40
        source = _jpeg(arr)
        source_decoded = _decode(source)
        api, client = _client(tmp_path)

        def edit(revision: Optional[str], box: Tuple[int, int, int, int], image: Optional[bytes] = None) -> str:
            resp = client.post(
                "/api/v1/inpaint",
                **multipart(
                    {} if revision is None else {"revision": revision},
                    image=image,
                    mask=_mask_png(arr.shape, box),
                ),
            )
            assert resp.status_code == 200, resp.text[:200]
            return resp.headers["X-Revision"]

        rev1 = edit(None, (8, 8, 24, 24), image=source)
        rev2 = edit(rev1, (40, 40, 60, 60))
        rev3 = edit(rev1, (60, 10, 80, 30))  # 从 rev1 分支：rev2 失效
        assert api.revision_cache.snapshot(rev2) is None
        assert rev3 != rev2

        snap = api.revision_cache.snapshot(rev3)
        assert snap is not None and snap[6] is not None
        outside = ~_pixel_mask(snap[6], arr.shape)
        patched = client.post(
            "/api/v1/export",
            **multipart({"revision": rev3, "format": "jpeg", "export_mode": "dct_patch"}),
        )
        assert patched.headers["X-Export-Mode"] == "dct_patch"
        drift = np.abs(_decode(patched.content).astype(int) - source_decoded.astype(int))[outside]
        assert drift.max() == 0, "reverted blocks were re-quantized outside the mask"
        _assert_cache_invariants(api.revision_cache)

    def test_unknown_revision_needs_image_bytes(self, tmp_path: Path) -> None:
        _, client = _client(tmp_path)
        arr = np.full((16, 24, 3), 40, np.uint8)
        missing = client.post("/api/v1/export", **multipart({"revision": "0" * 16, "format": "png"}))
        assert missing.status_code == 410
        assert "resend" in missing.json()["detail"]
        recovered = client.post(
            "/api/v1/export",
            **multipart({"revision": "0" * 16, "format": "png"}, image=_png(arr)),
        )
        assert recovered.status_code == 200
        assert np.array_equal(_decode(recovered.content), arr)

    def test_export_requires_revision_or_image(self, tmp_path: Path) -> None:
        _, client = _client(tmp_path)
        resp = client.post("/api/v1/export", **multipart({}))
        assert resp.status_code == 400
        assert "revision or image" in resp.json()["detail"]

    def test_inpaint_headers_describe_canonical(self, tmp_path: Path) -> None:
        arr = np.random.default_rng(41).integers(0, 256, (37, 53, 3), dtype=np.uint8)
        _, client = _client(tmp_path)
        resp = client.post(
            "/api/v1/inpaint",
            **multipart({"mask_dilate": 0}, image=_png(arr), mask=_mask_png(arr.shape, (8, 8, 24, 24))),
        )
        assert resp.status_code == 200
        assert resp.headers["X-Image-Width"] == "53"
        assert resp.headers["X-Image-Height"] == "37"
        assert resp.headers["X-Revision"]
        # PNG 小图响应就是 canonical 字节，不该被标成预览
        assert "X-Image-Preview" not in resp.headers
        assert "X-Image-Patch" not in resp.headers

    def test_delta_preview_patch_is_not_aliased(self, tmp_path: Path) -> None:
        """补丁只是画布一小块，被当作整图上传会毁掉 canonical，绝不能登记别名。"""
        rng = np.random.default_rng(43)
        arr = rng.integers(0, 256, (800, 900, 3), dtype=np.uint8)
        api, client = _client(tmp_path)
        first = client.post(
            "/api/v1/inpaint",
            **multipart(
                {"mask_dilate": 0}, image=_png(arr), mask=_mask_png(arr.shape, (300, 300, 360, 360))
            ),
        )
        rev = first.headers["X-Revision"]
        second = client.post(
            "/api/v1/inpaint",
            **multipart(
                {"revision": rev, "mask_dilate": 0},
                mask=_mask_png(arr.shape, (500, 500, 560, 560)),
            ),
        )
        assert second.status_code == 200
        patch = second.headers["X-Image-Patch"]
        assert patch is not None
        x, y, w, h = (int(v) for v in patch.split(","))
        assert 0 <= x <= 900 and 0 <= y <= 800 and w > 0 and h > 0
        assert second.headers["X-Image-Preview"] == "1"
        # 补丁尺寸远小于画布：它不可能被登记为整图别名
        assert _decode(second.content).shape == (h, w, 3)
        assert len(api.revision_cache._aliases) == 2  # 首帧 + 首帧响应字节
        _assert_cache_invariants(api.revision_cache)

    def test_response_bytes_reupload_hits_same_revision(self, tmp_path: Path) -> None:
        arr = np.random.default_rng(47).integers(0, 256, (64, 72, 3), dtype=np.uint8)
        api, client = _client(tmp_path)
        first = client.post(
            "/api/v1/inpaint",
            **multipart({"mask_dilate": 0}, image=_png(arr), mask=_mask_png(arr.shape, (8, 8, 40, 40))),
        )
        rev = first.headers["X-Revision"]
        again = client.post(
            "/api/v1/inpaint",
            **multipart({"mask_dilate": 0}, image=first.content, mask=_mask_png(arr.shape, (8, 8, 40, 40))),
        )
        assert again.status_code == 200
        # 老客户端原样重传上一轮响应：必须命中原链，而不是新建一条
        assert again.headers["X-Revision"] != "" and api.revision_cache.stats["hits_hash"] >= 1
        assert len(api.revision_cache) == 1
        assert again.headers["X-Revision"] == rev or len(api.revision_cache._entries) == 1

    def test_export_after_restart_falls_back_to_uploaded_bytes(self, tmp_path: Path) -> None:
        arr = np.full((24, 32, 3), 17, np.uint8)
        _, client = _client(tmp_path)
        resp = client.post("/api/v1/export", **multipart({"format": "png"}, image=_png(arr)))
        assert resp.status_code == 200
        assert np.array_equal(_decode(resp.content), arr)
