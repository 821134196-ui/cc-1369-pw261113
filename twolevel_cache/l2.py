"""二级缓存（L2）：共享数据本体 + 有界分区失效日志 + 版本通告。

设计要点：

* 每个分区维护独立的单调序号 ``seq``，写入即 +1 并追加一条失效日志。
* 日志是有界的（deque, maxlen = retention），模拟真实系统的复制积压
  缓冲区（如 Redis replication backlog）。日志截断后，过旧的 L1 无法
  增量补齐，只能整分区重置——这就是"完整回放"与"事件丢失可补"的分界。
* 数据条目带全局单调版本号，L1 取回数据时同时得到版本，乱序/重复的
  失效事件据此判定，不会把新值误淘汰。
"""

import hashlib
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

from .events import Announcement, Invalidation, Kind, ReconcileResult, ReplayOutcome


@dataclass(frozen=True)
class Entry:
    value: object
    version: int


@dataclass(frozen=True)
class ReadResult:
    """L2 读响应：数据 + 该分区当前高水位（捎带，供 L1 逐读检测滞后）。"""

    entry: Optional[Entry]
    partition_watermark: int


class L2Cache:
    def __init__(self, num_partitions: int = 4, retention: int = 16, kind: Kind = Kind.KEY):
        assert num_partitions > 0
        assert retention > 0
        self.num_partitions = num_partitions
        self.retention = retention
        self.kind = kind
        self._data: Dict[str, Entry] = {}
        # 每分区当前高水位（已分配的最大 seq）
        self._watermark: Dict[int, int] = defaultdict(int)
        # 每分区有界日志：保存最近 retention 条事件
        self._logs: Dict[int, Deque[Invalidation]] = {
            p: deque(maxlen=retention) for p in range(num_partitions)
        }
        self._next_version = 0
        # 观测指标
        self.puts = 0
        self.gets = 0                # 数据读取（真实重读量）
        self.watermark_checks = 0    # 仅取分区水位的轻量探测，不回传数据
        self.reconcile_calls = 0
        self.reset_count = 0
        self.incremental_count = 0

    # ------------------------------------------------------------------ #
    # 分区路由（确定性 hash，避免依赖解释器的字符串 hash 随机化）
    # ------------------------------------------------------------------ #
    def partition_of(self, key: str) -> int:
        digest = hashlib.md5(key.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % self.num_partitions

    # ------------------------------------------------------------------ #
    # 写路径
    # ------------------------------------------------------------------ #
    def put(self, key: str, value: object, *, caller: str = "client") -> Invalidation:
        """写入 L2 并产生一条失效事件。

        ``caller`` 仅用于审计：L1 在结构上不允许调用本方法（由 L1 侧的
        守卫和测试共同保证旧值不回填）。
        """
        if caller == "l1":
            raise PermissionError(
                "L1 是只读副本，禁止把本地旧值回填到 L2（backfill guard）"
            )
        partition = self.partition_of(key)
        self._next_version += 1
        version = self._next_version
        self._data[key] = Entry(value=value, version=version)

        self._watermark[partition] += 1
        seq = self._watermark[partition]
        if self.kind is Kind.KEY:
            event = Invalidation(seq, partition, key, version, Kind.KEY)
        else:
            # 分区重置粒度：事件不携带具体 key，语义是整区作废
            event = Invalidation(seq, partition, None, version, Kind.PARTITION)
        self._logs[partition].append(event)

        self.puts += 1
        return event

    # ------------------------------------------------------------------ #
    # 读路径
    # ------------------------------------------------------------------ #
    def get(self, key: str) -> ReadResult:
        """读数据并捎带分区高水位。

        L1 拿这个水位和本地水位逐读比对：只要本地水位落后，就说明失效
        流还没追平写入，本地任何条目都不可信——不依赖通告周期也能在
        第一时间发现滞后（通告负责在没有读流量时也能主动旁路）。
        """
        self.gets += 1
        partition = self.partition_of(key)
        return ReadResult(self._data.get(key), self._watermark[partition])

    def probe_watermark(self, key: str) -> int:
        """轻量探测：只返回 key 所在分区的高水位，不回传数据体。

        用于 L1 本地命中时的逐读新鲜度检查，成本远低于一次完整 get。
        """
        self.watermark_checks += 1
        return self._watermark[self.partition_of(key)]

    def watermark(self, partition: int) -> int:
        return self._watermark[partition]

    def watermarks(self) -> Dict[int, int]:
        return {p: self._watermark[p] for p in range(self.num_partitions)}

    def announce(self, tick: int) -> Announcement:
        return Announcement(tick=tick, watermarks=self.watermarks())

    # ------------------------------------------------------------------ #
    # 重连对账：L1 带着自己的分区水位来补账
    # ------------------------------------------------------------------ #
    def reconcile(self, partition: int, last_applied: int) -> ReconcileResult:
        """返回 L1 从 ``last_applied`` 追平当前水位所需的事件。

        * ``last_applied`` 之后的事件都还在有界日志里 -> 增量回放；
        * 日志最老一条的 seq 已经大于 ``last_applied + 1`` -> 中间存在
          截断缺口，增量不可行，整分区重置。
        """
        self.reconcile_calls += 1
        current = self._watermark[partition]
        if current <= last_applied:
            return ReconcileResult(ReplayOutcome.NONE, current, ())

        log = self._logs[partition]
        if not log:
            # 理论上 current > last_applied 时日志非空，防御性处理
            self.reset_count += 1
            return ReconcileResult(ReplayOutcome.RESET, current, ())

        oldest = log[0].seq
        if oldest <= last_applied + 1:
            events: Tuple[Invalidation, ...] = tuple(
                e for e in log if e.seq > last_applied
            )
            self.incremental_count += 1
            return ReconcileResult(ReplayOutcome.INCREMENTAL, current, events)

        # 缺口：需要的事件已经被日志截断，只能全量重置
        self.reset_count += 1
        return ReconcileResult(ReplayOutcome.RESET, current, ())

    # ------------------------------------------------------------------ #
    # 测试/诊断辅助
    # ------------------------------------------------------------------ #
    def snapshot_log(self, partition: int) -> List[Invalidation]:
        return list(self._logs[partition])
