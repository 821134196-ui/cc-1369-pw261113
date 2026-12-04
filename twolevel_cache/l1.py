"""一级缓存（L1）：节点本地的只读副本。

一致性机制（全部围绕分区水位线展开）：

1. **水位线**：每个分区维护 ``watermark``，表示已处理到的失效事件序号。
2. **乱序暂存**：线上事件可能乱序/重复到达；连续序号直接应用，跳号的
   事件进有界暂存区，缺口填平后按序排空。序号 <= 水位线的事件一律视为
   重复/迟到，配合数据版本号判断，绝不会用旧事件淘汰新数据。
3. **失联与重连对账**：离线期间总线直接丢消息。重连时 L1 拿水位线向
   L2 对账——日志覆盖缺口则 *增量回放*（区分出"失效事件丢失"），日志
   已截断则 *分区全量重置*（"已发生完整回放"）。
4. **版本通告与 suspect 旁路**：L2 周期通告分区高水位，L1 发现自己落后
   时把分区标记为 suspect，该分区的读请求全部旁路到 L2，等失效流追平后
   再恢复本地命中——解决"失效流追不上写入"时的脏读。
5. **结构上禁止回填**：本类只持有 L2 的 ``get/reconcile/announce`` 只读
   接口，不存在写回 L2 的代码路径，本地旧值在任何状态下都不可能回填。
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Optional, Set

from .events import Announcement, Invalidation, Kind, PartState, ReplayOutcome
from .l2 import L2Cache


@dataclass(frozen=True)
class CacheEntry:
    value: object
    version: int


@dataclass
class L1Metrics:
    l1_hits: int = 0
    l1_misses: int = 0                 # 本地未命中，回源 L2 并回填
    bypass_reads: int = 0              # suspect/离线/对账中旁路到 L2 的读
    duplicate_events: int = 0          # 序号 <= 水位线的重复通知
    stale_events_ignored: int = 0      # 事件版本不新于本地条目，被忽略
    reordered_events: int = 0          # 进入乱序暂存区的事件
    resync_incremental: int = 0        # 重连后增量回放的分区次数
    resync_reset: int = 0              # 重连后全量重置的分区次数
    reconcile_events_applied: int = 0  # 对账回放应用的事件数
    suspect_enter: int = 0             # 分区进入 suspect 的次数
    suspect_clear: int = 0
    offline_reads: int = 0             # 失联期间服务本地副本的读
    offline_unavailable: int = 0       # 失联且本地无副本、无法服务的读

    def as_dict(self) -> Dict[str, int]:
        return dict(self.__dict__)


class L1Cache:
    def __init__(
        self,
        node_id: str,
        l2: L2Cache,
        *,
        reorder_window: int = 8,
        lag_policy: str = "bypass",
    ):
        """参数：

        * ``reorder_window`` —— 乱序暂存区容量，超出说明缺口无法靠暂存
          填平，立即主动对账
        * ``lag_policy``     —— 收到版本通告发现落后时的策略：
          ``bypass``（标记 suspect，读旁路，等失效流追平）或
          ``reconcile``（立即向 L2 主动对账补账）
        """
        assert lag_policy in ("bypass", "reconcile")
        self.node_id = node_id
        self.l2 = l2
        self.kind = l2.kind
        self.reorder_window = reorder_window
        self.lag_policy = lag_policy
        self.metrics = L1Metrics()

        self._entries: Dict[str, CacheEntry] = {}
        self._keys_by_partition: Dict[int, Set[str]] = defaultdict(set)
        # 分区水位线：已连续处理到的最大 seq
        self._watermark: Dict[int, int] = defaultdict(int)
        # 最近一次版本通告看到的 L2 高水位
        self._announced_high: Dict[int, int] = defaultdict(int)
        self._state: Dict[int, PartState] = {
            p: PartState.ONLINE for p in range(l2.num_partitions)
        }
        self._suspect: Set[int] = set()
        # 乱序暂存：partition -> (seq -> event)
        self._pending: Dict[int, Dict[int, Invalidation]] = defaultdict(dict)

    # ================================================================== #
    # 读路径
    # ================================================================== #
    def get(self, key: str) -> Optional[object]:
        partition = self.l2.partition_of(key)
        state = self._state[partition]

        # 失联：与 L2 的 RPC 也不通，只能服务本地副本（可能已过期，
        # 由调用方对照 L2 真值统计脏读）；本地没有就无法服务
        if state is PartState.OFFLINE:
            self.metrics.offline_reads += 1
            cached = self._entries.get(key)
            if cached is None:
                self.metrics.offline_unavailable += 1
                return None
            return cached.value

        # 对账中 / suspect / 水位落后：本地副本不可信，旁路到 L2
        if state is PartState.RECONCILING or partition in self._suspect:
            self.metrics.bypass_reads += 1
            return self._read_through_l2(key, partition)

        cached = self._entries.get(key)
        if cached is not None:
            # 命中前做轻量水位探测：通告间隔内发生的滞后只能靠逐读检查
            # 发现（只取分区序号，不回传数据体，开销远低于完整重读）
            high = self.l2.probe_watermark(key)
            if high > self._watermark[partition]:
                # 失效流追不上写入：本次旁路，并把分区标记 suspect
                if partition not in self._suspect:
                    self._suspect.add(partition)
                    self.metrics.suspect_enter += 1
                self._announced_high[partition] = max(
                    self._announced_high[partition], high
                )
                self.metrics.bypass_reads += 1
                return self._read_through_l2(key, partition)
            self.metrics.l1_hits += 1
            return cached.value

        # 本地未命中回源 L2（仅 ONLINE 状态回填，离线/对账期不污染本地）
        self.metrics.l1_misses += 1
        return self._read_through_l2(key, partition)

    def _read_through_l2(self, key: str, partition: int) -> Optional[object]:
        result = self.l2.get(key)
        # 注意：这里即使 L2 水位高于本地水位也不标记 suspect——本地没有
        # 条目时的 miss 是冷启动/正常未命中，不代表"有副本但过期"。
        # 滞后判定只来自两条路径：命中前的逐读探测、版本通告。
        self._announced_high[partition] = max(
            self._announced_high[partition], result.partition_watermark
        )
        # 只有本地水位与 L2 齐平时回填才安全：滞后状态下回填的条目会在
        # 迟到事件到达前被读到，等于把不可信数据放进本地
        if (
            result.entry is not None
            and self._state[partition] is PartState.ONLINE
            and partition not in self._suspect
            and result.partition_watermark <= self._watermark[partition]
        ):
            self._entries[key] = CacheEntry(result.entry.value, result.entry.version)
            self._keys_by_partition[partition].add(key)
        return None if result.entry is None else result.entry.value

    # ================================================================== #
    # 失效事件（线上消息，来自总线）
    # ================================================================== #
    def on_invalidation(self, event: Invalidation) -> None:
        partition = event.partition

        # 对账期间不接受线上事件：重连后以 reconcile 返回的日志为准，
        # 避免重复应用。离线状态下总线本来也不会投递。
        if self._state[partition] is not PartState.ONLINE:
            return

        if event.seq <= self._watermark[partition]:
            # 重复通知或迟到的旧事件。仍交给 _apply：seq 不会推进水位，
            # 但版本号复核能保证它绝不淘汰更新的本地条目
            self.metrics.duplicate_events += 1
            self._apply(event)
            return

        expected = self._watermark[partition] + 1
        if event.seq == expected:
            self._apply(event)
            self._drain_pending(partition)
        elif event.seq in self._pending[partition]:
            # 同一个 seq 的事件此前已暂存（总线重复投递）：内容是幂等的，
            # 忽略即可，不能覆盖暂存副本，更不能卡住水位推进
            self.metrics.duplicate_events += 1
        else:
            # 乱序跳号：暂存。暂存区超限说明缺口补不齐，主动对账
            self._pending[partition][event.seq] = event
            self.metrics.reordered_events += 1
            if len(self._pending[partition]) > self.reorder_window:
                self._reconcile_partition(partition)
            return

        # 失效流追平了通告水位，解除 suspect
        if partition in self._suspect and self._watermark[partition] >= self._announced_high[partition]:
            self._suspect.discard(partition)
            self.metrics.suspect_clear += 1

    def on_announcement(self, ann: Announcement) -> None:
        for partition, high in ann.watermarks.items():
            if self._state[partition] is not PartState.ONLINE:
                continue
            self._announced_high[partition] = max(self._announced_high[partition], high)
            lag = high - self._watermark[partition]
            if lag <= 0:
                # 已经追平（可能通告本身在网络上延迟、反而更旧）
                self._suspect.discard(partition)
                continue
            if self.lag_policy == "reconcile":
                self._reconcile_partition(partition)
            elif partition not in self._suspect:
                # 失效流追不上写入：先把分区判为可疑，读全部旁路
                self._suspect.add(partition)
                self.metrics.suspect_enter += 1

    # ================================================================== #
    # 失联 / 重连
    # ================================================================== #
    def go_offline(self) -> None:
        """节点失联：所有分区切 OFFLINE，暂存的乱序事件保留不动。"""
        for p in range(self.l2.num_partitions):
            self._state[p] = PartState.OFFLINE

    def reconnect(self) -> Dict[int, ReplayOutcome]:
        """节点恢复：逐分区与 L2 对账，返回每个分区的对账结局。

        结局即需求中要区分的两件事：

        * ``INCREMENTAL`` —— 失联期间丢失的失效事件仍在 L2 日志里，
          逐条回放，本地只重读真正被写过的 key；
        * ``RESET``       —— 日志已截断/分区代次已整体推进，做完整
          回放（本地分区清空，水位直接跳到最新）。
        """
        outcomes: Dict[int, ReplayOutcome] = {}
        for p in range(self.l2.num_partitions):
            if self._state[p] is not PartState.OFFLINE:
                outcomes[p] = ReplayOutcome.NONE
                continue
            self._state[p] = PartState.RECONCILING
            outcomes[p] = self._reconcile_partition(p)
        return outcomes

    # ================================================================== #
    # 内部：事件应用 / 暂存排空 / 对账
    # ================================================================== #
    def _apply(self, event: Invalidation) -> None:
        """应用一条失效事件。

        版本号用严格大于比较：同版本（本事件的重复通知）必须正常淘汰，
        只有本地条目**更新**（乱序旧事件，本地已被后续读刷新过）才忽略。
        seq 水位保证同一事件不会被重复应用两次。
        """
        partition = event.partition

        if event.kind is Kind.KEY:
            key = event.key
            cached = self._entries.get(key) if key is not None else None
            if cached is not None and cached.version > event.version:
                # 本地条目比事件新：乱序到达的旧事件，绝不能淘汰新值
                self.metrics.stale_events_ignored += 1
            elif cached is not None:
                del self._entries[key]
                self._keys_by_partition[partition].discard(key)
        else:
            # 分区重置：逐 key 用版本号复核，只淘汰比事件旧的条目
            for key in list(self._keys_by_partition.get(partition, ())):
                cached = self._entries[key]
                if cached.version > event.version:
                    self.metrics.stale_events_ignored += 1
                else:
                    del self._entries[key]
                    self._keys_by_partition[partition].discard(key)

        if event.seq > self._watermark[partition]:
            self._watermark[partition] = event.seq

    def _drain_pending(self, partition: int) -> None:
        """水位线推进后，按序排空暂存区里连续的事件。"""
        buf = self._pending[partition]
        while True:
            nxt = self._watermark[partition] + 1
            event = buf.pop(nxt, None)
            if event is None:
                return
            self._apply(event)

    def _reconcile_partition(self, partition: int) -> ReplayOutcome:
        result = self.l2.reconcile(partition, self._watermark[partition])

        if result.outcome is ReplayOutcome.NONE:
            self._watermark[partition] = result.watermark
        elif result.outcome is ReplayOutcome.INCREMENTAL:
            # 失效事件丢失但日志可补：按序回放，版本号检查依旧生效
            for event in result.events:
                self._apply(event)
                self.metrics.reconcile_events_applied += 1
            self._watermark[partition] = result.watermark
            self._pending[partition].clear()
            self.metrics.resync_incremental += 1
        else:
            # 完整回放：本地分区整体作废，水位跳到最新，旧值全部丢弃，
            # 之后读 miss 自然从 L2 拉新值（而不是把旧值推回 L2）
            for key in self._keys_by_partition.get(partition, ()):
                self._entries.pop(key, None)
            self._keys_by_partition[partition].clear()
            self._pending[partition].clear()
            self._watermark[partition] = result.watermark
            self.metrics.resync_reset += 1

        self._announced_high[partition] = max(
            self._announced_high[partition], result.watermark
        )
        if partition in self._suspect:
            self._suspect.discard(partition)
            self.metrics.suspect_clear += 1
        self._state[partition] = PartState.ONLINE
        return result.outcome

    # ================================================================== #
    # 诊断
    # ================================================================== #
    def watermark(self, partition: int) -> int:
        return self._watermark[partition]

    def state(self, partition: int) -> PartState:
        return self._state[partition]

    def is_suspect(self, partition: int) -> bool:
        return partition in self._suspect

    def cached_keys(self) -> Set[str]:
        return set(self._entries.keys())

    def local_entry(self, key: str) -> Optional[CacheEntry]:
        return self._entries.get(key)
