"""进程内无损编辑状态（revision cache）。

盒子契约：服务端内存里的解码后像素是 canonical state，
每轮 inpaint 直接在它上面继续编辑，不再把上一轮的**有损响应字节**解码回来。
本模块只负责保存这份 canonical 与它的撤销补丁，不做任何编解码。

内存布局：
- 每条链只有**一份**整帧 ``image``（当前 canonical）；
- 历史按“绝对补丁”保存：每一步记录被改写区域**改写前**的像素，
  撤销时按相反顺序贴回即可，不需要第二份整帧，也没有全帧拷贝；
- 每 8 步丢弃最老的补丁（keyframe 收缩），因此最老可达 revision 会失效，
  但当前 canonical 始终完整。

线程模型：全局锁只保护 LRU / revision 表；每张图另有自己的锁，推理期间
只 pin 住条目（避免被逐出），不会把编码/IO 排进 ``ModelManager.lock``。
"""
from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from loguru import logger

try:  # 可选依赖：只有 --delta-compress 开启时才需要
    import zstandard as _zstd
except ImportError:  # pragma: no cover - 环境差异
    _zstd = None  # type: ignore[assignment]

# keyframe 周期。保留最近 K 个撤销补丁，更老的 revision 失效。
KEYFRAME_INTERVAL = 8

Box = Tuple[int, int, int, int]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class _Step:
    """一次编辑的撤销补丁（绝对内容，不是差分）。"""

    generation: int
    box: Box
    before: Optional[np.ndarray] = None
    compressed: Optional[bytes] = None
    shape: Tuple[int, ...] = ()
    dtype: str = "uint8"
    # 这一步覆盖的 8x8 luma 块（bool 位图）。回退/裁剪后靠它把
    # `_Entry.changed_blocks` 精确重算回来，见 `_recompute_changed_blocks_locked`。
    blocks: Optional[np.ndarray] = None

    @property
    def nbytes(self) -> int:
        total = 0 if self.blocks is None else int(self.blocks.nbytes)
        if self.compressed is not None:
            return total + len(self.compressed)
        return total + (0 if self.before is None else int(self.before.nbytes))

    def materialize(self) -> np.ndarray:
        if self.before is not None:
            return self.before
        if self.compressed is None or _zstd is None:
            raise RuntimeError("compressed undo patch without zstandard")
        raw = _zstd.decompress(self.compressed)
        return np.frombuffer(raw, dtype=np.dtype(self.dtype)).reshape(self.shape)


@dataclass
class _Entry:
    image: np.ndarray
    alpha: Optional[np.ndarray]
    ext: str
    infos: Dict
    source_sampling: Optional[int]
    source_bytes: Optional[bytes]
    # 掩膜外 DCT 导出用：以 8x8 luma 块为粒度的“曾经改过”位图
    changed_blocks: np.ndarray
    # keyframe 基线（floor 那一代）已经改过的块。裁剪掉最老的撤销补丁时
    # 它的块并进这里，所以"改过"永远不会因为丢掉历史而丢失。
    base_blocks: Optional[np.ndarray] = None
    generation: int = 0
    floor: int = 0
    steps: list[_Step] = field(default_factory=list)
    revisions: Dict[str, int] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)
    pins: int = 0
    last_used: float = field(default_factory=time.monotonic)
    single_entry: bool = False

    @property
    def nbytes(self) -> int:
        total = self.image.nbytes
        if self.alpha is not None:
            total += self.alpha.nbytes
        total += self.changed_blocks.nbytes
        if self.base_blocks is not None:
            total += self.base_blocks.nbytes
        if self.source_bytes is not None:
            total += len(self.source_bytes)
        for step in self.steps:
            total += step.nbytes
        return total


def _changed_block_mask(diff: np.ndarray) -> np.ndarray:
    """把逐像素变化图缩成 8x8 块粒度（不完整边缘块按“变化”处理）。"""
    h, w = diff.shape[:2]
    bh = (h + 7) // 8
    bw = (w + 7) // 8
    out = np.zeros((bh, bw), dtype=bool)
    # 只在变化的行列范围内做 8x8 归约：
    rows = np.flatnonzero(diff.any(axis=1))
    if rows.size == 0:
        return out
    cols = np.flatnonzero(diff.any(axis=0))
    # 扩到 8 对齐的块边界，块外的部分本来就没有变化，不需要参与归约。
    by1, by2 = int(rows[0]) // 8, int(rows[-1]) // 8 + 1
    bx1, bx2 = int(cols[0]) // 8, int(cols[-1]) // 8 + 1
    sub = diff[by1 * 8 : min(h, by2 * 8), bx1 * 8 : min(w, bx2 * 8)]
    padded = np.zeros(((by2 - by1) * 8, (bx2 - bx1) * 8), dtype=bool)
    padded[: sub.shape[0], : sub.shape[1]] = sub
    out[by1:by2, bx1:bx2] = padded.reshape(by2 - by1, 8, bx2 - bx1, 8).any(
        axis=(1, 3)
    )
    return out


def _validate_frame(frame: np.ndarray, what: str) -> None:
    """canonical 帧必须是 uint8 HxWx3。

    尺寸相同但 dtype 不同（uint16/float）时，`_channel_diff` 里的 `cv2.compare`
    会报一条 “Sizes of input arguments do not match” 的矩阵错误，跟真实原因无关；
    这里提前给出能直接定位的值。
    """
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"canonical {what} must be uint8 HxWx3, got {frame.shape} {frame.dtype}"
        )


def _recompute_changed_blocks(entry: "_Entry") -> np.ndarray:
    """`base_blocks | 所有存活补丁的块`。

    回退会弹掉补丁，那些块就必须从“改过”里退回；否则 DCT 局部导出会把已撤销
    的块重新量化，掩膜外像素整体变一档（实测最大 143/255）。调用方需持有
    entry.lock。
    """
    out = (
        np.zeros_like(entry.changed_blocks)
        if entry.base_blocks is None
        else entry.base_blocks.copy()
    )
    for step in entry.steps:
        if step.blocks is not None:
            out |= step.blocks
    return out


def _bbox_of_diff(diff: np.ndarray) -> Optional[Box]:
    rows = np.flatnonzero(diff.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(diff.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def _channel_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐像素「任一通道不同」的布尔图。

    `np.any(a != b, axis=2)` 会先分配一份 (H,W,3) 的临时布尔数组再归约，12MP
    实测 155ms；`cv2.compare` 逐通道比完在 (H,W) 上做 OR，同帧 59ms，两条路
    的结果逐像素相同。传进来的常是行切片（非连续），cv2 自己处理 step。
    """
    diff = cv2.compare(a[:, :, 0], b[:, :, 0], cv2.CMP_NE)
    for c in (1, 2):
        diff = cv2.bitwise_or(
            diff, cv2.compare(a[:, :, c], b[:, :, c], cv2.CMP_NE)
        )
    return diff.astype(bool)


def _outside_equal(
    canonical: np.ndarray, result: np.ndarray, region: Box
) -> bool:
    """矩形之外的像素是否逐字节相同。

    只要盒外全部相同，盒内那把比较就等于整帧比较的结果。逐段比较用
    `np.array_equal`（带 stride 的视图直接比，不materialize）：12MP 上四段
    合计 8ms，比四段 `tobytes()` 的 15ms 快——后者要拷出 36MB 再 memcmp。
    """
    x1, y1, x2, y2 = region
    return (
        np.array_equal(canonical[:y1], result[:y1])
        and np.array_equal(canonical[y2:], result[y2:])
        and np.array_equal(canonical[y1:y2, :x1], result[y1:y2, :x1])
        and np.array_equal(canonical[y1:y2, x2:], result[y1:y2, x2:])
    )


def _diff_hinted(
    canonical: np.ndarray, result: np.ndarray, region: Optional[Box]
) -> np.ndarray:
    """逐像素变化图；有可信的 ``region`` 时只比较盒内。

    ``region`` 来自调用方的“模型可能改写区”（掩膜包围盒 + crop 边距），盒外
    先做一次逐字节校验：不相等说明提示不准（模型写了别处），直接退回全帧比较，
    所以这里永远返回与全帧比较等价的结果。
    """
    if region is not None:
        h, w = canonical.shape[:2]
        x1, y1, x2, y2 = region
        x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
        y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
        if x1 < x2 and y1 < y2 and _outside_equal(
            canonical, result, (x1, y1, x2, y2)
        ):
            diff = np.zeros((h, w), dtype=bool)
            diff[y1:y2, x1:x2] = _channel_diff(
                result[y1:y2, x1:x2], canonical[y1:y2, x1:x2]
            )
            return diff
    return _channel_diff(result, canonical)


class Lease:
    """一次 inpaint 对某条链的独占租约。

    ``image`` 是 canonical 的可写视图；命中旧 revision 时已经在锁内回退到
    该 revision（分支语义）。``commit`` 把推理结果写回并生成新 revision。
    """

    def __init__(self, cache: "RevisionCache", entry: _Entry):
        self.cache = cache
        self.entry = entry
        self._committed = False
        # 最近一次 commit 真正改写的矩形（逻辑像素）。画布尺寸变化（outpainting）
        # 与“无变化”都是 None —— 前者必须回全帧，后者没有内容可回。
        self.delta_box: Optional[Box] = None

    @property
    def image(self) -> np.ndarray:
        return self.entry.image

    @property
    def alpha(self) -> Optional[np.ndarray]:
        return self.entry.alpha

    @property
    def ext(self) -> str:
        return self.entry.ext

    @property
    def infos(self) -> Dict:
        return self.entry.infos

    @property
    def source_sampling(self) -> Optional[int]:
        return self.entry.source_sampling

    @property
    def source_bytes(self) -> Optional[bytes]:
        return self.entry.source_bytes

    @property
    def changed_blocks(self) -> np.ndarray:
        return self.entry.changed_blocks

    @property
    def current_revision(self) -> Optional[str]:
        for rev, gen in self.entry.revisions.items():
            if gen == self.entry.generation:
                return rev
        return None

    def commit(
        self,
        result_rgb: np.ndarray,
        *,
        alpha: Optional[np.ndarray] = None,
        region: Optional[Box] = None,
    ) -> Optional[str]:
        """提交一轮结果，返回新 revision。未采纳缓存时返回 None。

        ``alpha`` 只在画布尺寸变化（outpainting）时生效；同尺寸路径沿用条目里
        已有的 alpha，避免调用方每次都要传。

        ``region`` 是“模型可能改写的矩形”这一性能提示（掩膜包围盒 + CROP 边距）：
        只在这个矩形内做逐像素比较，盒外仍逐字节校验，校验不过就退回全帧比较。
        因此猜小了只损失速度，不会漏掉变化。
        """
        rev, box = self.cache._commit_with_box(
            self.entry, result_rgb, alpha=alpha, region=region
        )
        self.delta_box = box
        self._committed = True
        return rev

    def branch_generation(self) -> int:
        return self.entry.generation

    def release(self) -> None:
        if not self._committed:
            # 推理失败：保持当前（可能已回退到的）状态，只释放 pin。
            pass
        self.cache._release(self.entry)


class RevisionCache:
    def __init__(
        self, max_bytes: int = 512 * 1024 * 1024, delta_compress: bool = False
    ):
        self.max_bytes = max(0, int(max_bytes))
        self.delta_compress = bool(delta_compress and _zstd is not None)
        if delta_compress and _zstd is None:
            logger.warning(
                "--delta-compress requested but zstandard is not installed; "
                "undo patches stay raw"
            )
        self._lock = threading.RLock()
        self._entries: "OrderedDict[str, _Entry]" = OrderedDict()
        self._revisions: Dict[str, _Entry] = {}
        # 响应字节 sha256 → revision token（不是 (entry, gen)）：分支/回退会把失效
        # revision 同时从表里删掉，别名跟着变成 miss。绑 generation 会让“回退到
        # gen0 后重新提交出另一份 gen1”的旧别名命中别人的内容。
        self._aliases: "OrderedDict[str, str]" = OrderedDict()
        self._evicted_hashes: "OrderedDict[str, None]" = OrderedDict()
        self._ever_created = 0
        self._bytes = 0
        # 可观测指标（测试与 /server-config 之外的排障用）
        self.stats = {
            "hits_revision": 0,
            "hits_hash": 0,
            "miss_first_import": 0,
            "miss_evicted": 0,
            "miss_restart": 0,
            "admitted_history": 0,
            "admitted_single_entry": 0,
            "rejected_no_cache": 0,
            "evictions": 0,
        }

    # ------------------------------------------------------------------
    # 查询 / admission
    # ------------------------------------------------------------------
    def _remember_evicted(self, token: str) -> None:
        if not token:
            return
        self._evicted_hashes[token] = None
        self._evicted_hashes.move_to_end(token)
        while len(self._evicted_hashes) > 1024:
            self._evicted_hashes.popitem(last=False)

    def _miss_reason(self, token: Optional[str]) -> str:
        if token and token in self._evicted_hashes:
            return "evicted"
        if self._ever_created == 0:
            return "restart"
        return "restart"

    def _lookup_locked(
        self, token: Optional[str], by_hash: bool = False
    ) -> Optional[Tuple[_Entry, int]]:
        if not token:
            return None
        if by_hash:
            # 别名存的是 revision token，解析它就走 revision 那套有效性规则：
            # 被回退/裁剪逐出时别名自动 miss，不需要另外维护清道夫。
            token = self._aliases.get(token)
            if token is None:
                return None
        found = self._revisions.get(token)
        if found is None:
            return None
        gen = found.revisions.get(token)
        if gen is None or gen < found.floor:
            return None
        found.last_used = time.monotonic()
        self._entries.move_to_end(str(id(found)))
        return found, gen

    def _begin(self, token: Optional[str], by_hash: bool) -> Optional[Lease]:
        with self._lock:
            hit = self._lookup_locked(token, by_hash=by_hash)
            if hit is None:
                reason = self._miss_reason(token)
                if token:
                    key = "miss_evicted" if reason == "evicted" else "miss_restart"
                    self.stats[key] += 1
                    logger.info(
                        f"revision cache miss ({reason}): "
                        f"{'hash' if by_hash else 'revision'}={token[:16]}…"
                    )
                return None
            entry, gen = hit
            entry.pins += 1
        entry.lock.acquire()
        # 回退到请求的 generation（分支语义）。单条目模式只能是最新。
        if gen != entry.generation:
            try:
                rewound = self._rewind_locked(entry, gen)
            except BaseException:
                # 补丁材质化失败（zstd 损坏 / MemoryError）是数据损坏，要原样
                # 抛出（500），但必须先把租约还回去：否则该 revision 永久阻塞。
                entry.lock.release()
                with self._lock:
                    entry.pins -= 1
                raise
            if not rewound:
                entry.lock.release()
                with self._lock:
                    entry.pins -= 1
                logger.info(
                    f"revision cache miss (evicted): revision={str(token)[:16]}…"
                )
                self.stats["miss_evicted"] += 1
                return None
        if by_hash:
            self.stats["hits_hash"] += 1
        else:
            self.stats["hits_revision"] += 1
        return Lease(self, entry)

    def begin_by_revision(self, revision: str) -> Optional[Lease]:
        return self._begin(revision, by_hash=False)

    def begin_by_hash(self, digest: str) -> Optional[Lease]:
        return self._begin(digest, by_hash=True)

    def begin_entry(self, entry: _Entry) -> Optional[Lease]:
        """为刚 create() 的条目取租约（首轮导入路径）。

        create() 返回后到这个调用之间，另一线程的 create/_commit 可能已经把这条
        （pins 为 0 的）entry 逐出。此时返回 None，让调用方走单轮无 revision
        路径，而不是对已逐出的 entry 调 OrderedDict.move_to_end（KeyError → 500）。
        """
        with self._lock:
            key = str(id(entry))
            if self._entries.get(key) is not entry:
                return None
            entry.pins += 1
            entry.last_used = time.monotonic()
            self._entries.move_to_end(key)
        entry.lock.acquire()
        return Lease(self, entry)

    def _release(self, entry: _Entry) -> None:
        try:
            entry.lock.release()
        finally:
            with self._lock:
                entry.pins = max(0, entry.pins - 1)

    def _rewind_locked(self, entry: _Entry, generation: int) -> bool:
        if generation < entry.floor or generation > entry.generation:
            return False
        # steps 覆盖 (floor, generation]；按 generation 倒序贴回 before
        while entry.steps and entry.steps[-1].generation > generation:
            step = entry.steps[-1]
            x1, y1, x2, y2 = step.box
            entry.image[y1:y2, x1:x2] = step.materialize()
            entry.steps.pop()
            # 弹掉的补丁不再占用预算（与 _trim_locked 的扣减口径一致），
            # 否则反复分支/回退会让 _bytes 虚高，提前逐出。
            with self._lock:
                self._bytes -= step.nbytes
        entry.generation = generation
        # 失效的 revision 清掉。全局 _revisions 里那一份也必须同时删：不删的话
        # 反复分支会让它单向长大，并且让已逐出的 entry 被一条死键吊住不能回收。
        dropped = {
            rev for rev, gen in entry.revisions.items() if gen > generation
        }
        for rev in dropped:
            entry.revisions.pop(rev, None)
        entry.changed_blocks = _recompute_changed_blocks(entry)
        with self._lock:
            self._forget_revisions_locked(dropped)
        return True

    # ------------------------------------------------------------------
    # 创建 / 提交
    # ------------------------------------------------------------------
    def create(
        self,
        image: np.ndarray,
        alpha: Optional[np.ndarray],
        ext: str,
        infos: Dict,
        source_sampling: Optional[int],
        source_bytes: Optional[bytes],
        seed_hash: Optional[str] = None,
    ) -> Optional[_Entry]:
        if self.max_bytes <= 0:
            self.stats["rejected_no_cache"] += 1
            logger.warning(
                "revision cache disabled (--revision-cache-mb 0): "
                "each round falls back to the legacy lossy path"
            )
            return None

        base_bytes = int(image.nbytes)
        _validate_frame(image, "frame")
        single_entry = False
        if base_bytes > self.max_bytes:
            self.stats["rejected_no_cache"] += 1
            logger.warning(
                f"revision cache disabled: canonical frame {base_bytes / 2**20:.0f}MB "
                f"> budget {self.max_bytes / 2**20:.0f}MB, cache disabled for "
                f"{image.shape[1]}x{image.shape[0]} (use PNG source or larger "
                f"--revision-cache-mb)"
            )
            return None
        if base_bytes > self.max_bytes // 2:
            single_entry = True
            self.stats["admitted_single_entry"] += 1
            logger.warning(
                f"revision cache single-entry: canonical frame {base_bytes / 2**20:.0f}MB "
                f"> budget/2, keep latest canonical only (no undo history)"
            )
        else:
            self.stats["admitted_history"] += 1

        # 必须拷贝：`np.ascontiguousarray` 对已经连续的输入原样返回，canonical 会
        # 和调用方的帧（通常是解码出来的临时数组）共享内存，任何后续原地写入
        # 都会静默改掉已建立的 revision。
        image = np.array(image, dtype=np.uint8, copy=True, order="C")
        changed = np.zeros(
            ((int(image.shape[0]) + 7) // 8, (int(image.shape[1]) + 7) // 8),
            dtype=bool,
        )
        entry = _Entry(
            image=image,
            # alpha 也是 canonical 的一部分：同样拷贝，否则调用方（解码路径里
            # 它是 RGBA 临时数组的一个视图）事后改写会直接改掉已建立的 revision。
            alpha=None if alpha is None else np.array(alpha, copy=True),
            ext=ext,
            infos=dict(infos or {}),
            source_sampling=source_sampling,
            source_bytes=source_bytes,
            changed_blocks=changed,
            base_blocks=changed.copy(),
            single_entry=single_entry,
        )
        rev = secrets.token_hex(8)
        entry.revisions[rev] = 0
        key = str(id(entry))
        with self._lock:
            if not self._make_room_locked(entry.nbytes):
                self.stats["rejected_no_cache"] += 1
                logger.warning(
                    "revision cache disabled: no room for canonical frame "
                    f"({entry.nbytes / 2**20:.0f}MB needed)"
                )
                return None
            self._entries[key] = entry
            self._revisions[rev] = entry
            if seed_hash:
                self._aliases[seed_hash] = rev
            self._bytes += entry.nbytes
            self._ever_created += 1
        return entry

    def alias(self, digest: str, revision: str) -> None:
        """把“响应字节的 sha256”映射到 revision（无前端改动也能命中）。

        别名只存 revision token，不存 (entry, generation)：失效判定完全交给
        revision 表，回退/裁剪逐出一走，别名自动 miss。
        """
        with self._lock:
            entry = self._revisions.get(revision)
            if entry is None or not digest:
                return
            if entry.revisions.get(revision) is None:
                return
            self._aliases[digest] = revision
            self._aliases.move_to_end(digest)
            # 旧别名大量堆积时清掉最老的，保持 LRU 结构有界
            while len(self._aliases) > 4096:
                old, _ = self._aliases.popitem(last=False)
                if old in self._evicted_hashes:
                    self._evicted_hashes.pop(old, None)

    def _new_step(
        self,
        generation: int,
        box: Box,
        patch: np.ndarray,
        blocks: Optional[np.ndarray] = None,
    ) -> _Step:
        if self.delta_compress:
            assert _zstd is not None
            return _Step(
                generation=generation,
                box=box,
                compressed=_zstd.compress(patch.tobytes(), 3),
                shape=patch.shape,
                dtype=patch.dtype.str,
                blocks=blocks,
            )
        return _Step(generation=generation, box=box, before=patch, blocks=blocks)

    def _commit(
        self,
        entry: _Entry,
        result_rgb: np.ndarray,
        *,
        alpha: Optional[np.ndarray] = None,
        region: Optional[Box] = None,
    ) -> Optional[str]:
        rev, _box = self._commit_with_box(
            entry, result_rgb, alpha=alpha, region=region
        )
        return rev

    def _forget_revisions_locked(self, removed: set) -> None:
        """把已失效的 revision 从全局表与别名表里一并清掉（调用方持 self._lock）。

        只清 `removed` 里的键，不扫全表：别名指向的 revision 一旦消失，下一次
        `begin_by_hash` 自然 miss，这里同步清理只是防止两张表单向长大。
        """
        if not removed:
            return
        for rev in removed:
            self._revisions.pop(rev, None)
        if any(rev in removed for rev in self._aliases.values()):
            for digest, rev in list(self._aliases.items()):
                if rev in removed:
                    self._aliases.pop(digest, None)

    def _commit_with_box(
        self,
        entry: _Entry,
        result_rgb: np.ndarray,
        *,
        alpha: Optional[np.ndarray] = None,
        region: Optional[Box] = None,
    ) -> Tuple[Optional[str], Optional[Box]]:
        """同 ``_commit``，另回传本轮真正改写的矩形（供显示预览只编这一块）。

        回传的 box 只在“画布尺寸不变且确有像素变化”时非 None：outpainting
        换画布必须回全帧，无变化则没有可回的补丁。
        """
        _validate_frame(result_rgb, "commit result")
        box: Optional[Box] = None
        removed_revisions: set = set()
        with entry.lock:
            old_cost = entry.nbytes
            if result_rgb.shape[:2] != entry.image.shape[:2]:
                # 裁剪/扩展（outpainting）改变了画布：整帧成为新 keyframe。
                # 必须拷贝：调用方的帧通常是临时数组，共享内存会让后续写入
                # 静默改掉已建立的 revision。
                entry.image = np.array(result_rgb, dtype=np.uint8, copy=True, order="C")
                # 旧 alpha 与新画布不同尺寸，绝不能 resize；调用方按 extender
                # 几何重建后传进来，重建不了就是 None（导出保持不透明）。
                entry.alpha = None if alpha is None else np.array(alpha, copy=True)
                entry.steps.clear()
                entry.generation += 1
                entry.floor = entry.generation
                removed_revisions = set(entry.revisions)
                entry.revisions.clear()
                entry.changed_blocks = np.ones(
                    (
                        (result_rgb.shape[0] + 7) // 8,
                        (result_rgb.shape[1] + 7) // 8,
                    ),
                    dtype=bool,
                )
                entry.base_blocks = entry.changed_blocks.copy()
            else:
                diff = _diff_hinted(entry.image, result_rgb, region)
                box = _bbox_of_diff(diff) if diff.any() else None
                if box is None:
                    # 空掩膜 / 无变化：不新增 generation，直接复用当前 revision
                    for rev, gen in entry.revisions.items():
                        if gen == entry.generation:
                            return rev, None
                    return None, None
                blocks = _changed_block_mask(diff)
                x1, y1, x2, y2 = box
                entry.steps.append(
                    self._new_step(
                        generation=entry.generation + 1,
                        box=box,
                        patch=entry.image[y1:y2, x1:x2].copy(),
                        blocks=blocks,
                    )
                )
                entry.image[y1:y2, x1:x2] = result_rgb[y1:y2, x1:x2]
                entry.generation += 1
                entry.changed_blocks |= blocks

            if entry.single_entry:
                # 单条目模式：只保留最新 canonical，撤销历史不保留。撤销历史没了
                # 就等于“改过”已经永久落进 canon，把它烘进 base_blocks。
                entry.steps.clear()
                entry.floor = entry.generation
                entry.base_blocks = entry.changed_blocks.copy()
                removed_revisions = set(entry.revisions)
                entry.revisions.clear()
            elif len(entry.steps) > KEYFRAME_INTERVAL:
                drop = len(entry.steps) - KEYFRAME_INTERVAL
                for _ in range(drop):
                    step = entry.steps.pop(0)
                    # 丢弃的补丁不能再回退，它盖过的块必须烘进基线，否则
                    # 裁掉历史后 DCT 导出会把这些已落地的改动当成“没改过”。
                    if step.blocks is not None:
                        entry.base_blocks = (
                            step.blocks.copy()
                            if entry.base_blocks is None
                            else entry.base_blocks | step.blocks
                        )
                entry.floor = entry.generation - len(entry.steps)
                removed_revisions = {
                    rev
                    for rev, gen in entry.revisions.items()
                    if gen < entry.floor
                }
                for rev in removed_revisions:
                    entry.revisions.pop(rev, None)

            rev = secrets.token_hex(8)
            entry.revisions[rev] = entry.generation
            entry.last_used = time.monotonic()

            # LRU 记账与收缩都在 entry.lock 内完成：_trim_locked 会 pop
            # exclude.steps，而 snapshot 在 entry.lock 内迭代 steps，两者必须
            # 互斥。锁序始终是 entry.lock → self._lock（反向没有获取点）。
            with self._lock:
                self._bytes += entry.nbytes - old_cost
                self._forget_revisions_locked(removed_revisions)
                self._revisions[rev] = entry
                self._entries.move_to_end(str(id(entry)))
                self._trim_locked(exclude=entry)
        return rev, box

    # ------------------------------------------------------------------
    # 导出视图
    # ------------------------------------------------------------------
    def snapshot(
        self, revision: str
    ) -> Optional[
        Tuple[
            np.ndarray,
            Optional[np.ndarray],
            str,
            Dict,
            Optional[int],
            Optional[bytes],
            Optional[np.ndarray],
        ]
    ]:
        """返回 revision 对应的像素副本（导出不回流，不会影响 canonical）。"""
        with self._lock:
            hit = self._lookup_locked(revision, by_hash=False)
            if hit is None:
                return None
            entry, gen = hit
            entry.pins += 1
        entry.lock.acquire()
        try:
            # 先复制当前 canonical，再在副本上按相反顺序贴回 before。
            # 这样旧 revision 的导出不会把缓存原地改回过去。
            image = entry.image.copy()
            blocks = (
                np.zeros_like(entry.changed_blocks)
                if entry.base_blocks is None
                else entry.base_blocks.copy()
            )
            for step in reversed(entry.steps):
                if step.generation <= gen:
                    if step.blocks is not None:
                        blocks |= step.blocks
                    continue
                x1, y1, x2, y2 = step.box
                image[y1:y2, x1:x2] = step.materialize()
            return (
                image,
                None if entry.alpha is None else entry.alpha.copy(),
                entry.ext,
                dict(entry.infos),
                entry.source_sampling,
                entry.source_bytes,
                # 旧 revision 导出时只能报它自己那一代改过的块：拿当前位图
                # 会把后续轮次的块也标成“改过”，同一 revision 两次导出的
                # 字节就会不一样。
                blocks,
            )
        finally:
            entry.lock.release()
            with self._lock:
                entry.pins = max(0, entry.pins - 1)

    # ------------------------------------------------------------------
    # LRU
    # ------------------------------------------------------------------
    def _make_room_locked(self, needed: int) -> bool:
        if needed > self.max_bytes:
            return False
        while self._bytes + needed > self.max_bytes and self._entries:
            evicted = False
            for key, entry in list(self._entries.items()):
                if entry.pins:
                    continue
                self._entries.pop(key, None)
                self._bytes -= entry.nbytes
                for rev in list(entry.revisions):
                    self._revisions.pop(rev, None)
                    self._remember_evicted(rev)
                for digest, rev in list(self._aliases.items()):
                    if rev not in self._revisions:
                        self._aliases.pop(digest, None)
                        self._remember_evicted(digest)
                self.stats["evictions"] += 1
                logger.info(
                    f"revision cache evicted entry "
                    f"({entry.nbytes / 2**20:.1f}MB, {entry.image.shape[1]}x"
                    f"{entry.image.shape[0]})"
                )
                evicted = True
                break
            if not evicted:
                return False
        return True

    def _trim_locked(self, exclude: Optional[_Entry] = None) -> None:
        # 调用方必须持有 exclude.lock：下面会 pop exclude.steps，而
        # snapshot 在 entry.lock 内按 steps 回退像素。持 self._lock 调用。
        while self._bytes > self.max_bytes and self._entries:
            evicted = False
            for key, entry in list(self._entries.items()):
                if entry is exclude or entry.pins:
                    continue
                self._entries.pop(key, None)
                self._bytes -= entry.nbytes
                for rev in list(entry.revisions):
                    self._revisions.pop(rev, None)
                    self._remember_evicted(rev)
                for digest, rev in list(self._aliases.items()):
                    if rev not in self._revisions:
                        self._aliases.pop(digest, None)
                        self._remember_evicted(digest)
                self.stats["evictions"] += 1
                logger.info(
                    f"revision cache evicted entry "
                    f"({entry.nbytes / 2**20:.1f}MB, {entry.image.shape[1]}x"
                    f"{entry.image.shape[0]})"
                )
                evicted = True
                break
            if not evicted:
                # 唯一剩余条目就是当前条目：收缩历史以腾空间
                if exclude is not None and exclude.steps:
                    step = exclude.steps.pop(0)
                    # 丢弃的补丁不能再回退，它盖过的块必须烘进基线（同 _commit）
                    if step.blocks is not None:
                        exclude.base_blocks = (
                            step.blocks.copy()
                            if exclude.base_blocks is None
                            else exclude.base_blocks | step.blocks
                        )
                    self._bytes -= step.nbytes
                    exclude.floor += 1
                    dropped = {
                        rev
                        for rev, gen in exclude.revisions.items()
                        if gen < exclude.floor
                    }
                    for rev in dropped:
                        exclude.revisions.pop(rev, None)
                    self._forget_revisions_locked(dropped)
                    continue
                break

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._entries)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._bytes
