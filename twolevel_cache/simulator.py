"""确定性离散事件驱动器与工作负载生成。

同一个 action plan 可以分别在 KEY / PARTITION 两种失效粒度下重放，
保证对比实验除失效粒度外完全一致。

每个 tick 的处理顺序：

1. 执行本 tick 的计划动作（写入 / 读 / 节点上下线）
2. L2 按周期产生版本通告
3. 总线泵送到点消息（失效事件、通告），驱动 L1 状态机
"""

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .bus import EventBus
from .events import Kind, ReplayOutcome
from .l1 import L1Cache, L1Metrics
from .l2 import L2Cache

# 动作：(tick, 类型, 参数...)
#   ("write", key, value)
#   ("read", node_id, key)
#   ("offline", node_id)
#   ("online", node_id)
Action = Tuple


def generate_plan(
    *,
    ticks: int,
    node_ids: Sequence[str],
    keyspace: int,
    writes_per_tick: float,
    reads_per_tick: float,
    hot_ratio: float = 0.8,
    hot_fraction: float = 0.2,
    offline_windows: Optional[Sequence[Tuple[str, int, int]]] = None,
    seed: int = 0,
) -> List[Action]:
    """生成确定性动作计划。

    读负载带偏斜：``hot_ratio`` 比例的读落在 ``hot_fraction`` 比例的热 key 上，
    贴近真实应用的访问分布，也让缓存命中率有意义。
    """
    rng = random.Random(seed)
    n_hot = max(1, int(keyspace * hot_fraction))
    hot_keys = [f"k{i}" for i in range(n_hot)]
    all_keys = [f"k{i}" for i in range(keyspace)]
    windows = sorted(offline_windows or [], key=lambda w: (w[1], w[0]))
    win_by_tick: Dict[int, List[Tuple[str, bool]]] = {}
    for node_id, start, end in windows:
        win_by_tick.setdefault(start, []).append((node_id, False))
        win_by_tick.setdefault(end, []).append((node_id, True))

    plan: List[Action] = []
    for tick in range(ticks):
        for node_id, is_up in win_by_tick.get(tick, ()):
            plan.append((tick, "online" if is_up else "offline", node_id))

        n_writes = int(writes_per_tick) + (1 if rng.random() < writes_per_tick % 1 else 0)
        for _ in range(n_writes):
            key = rng.choice(all_keys)
            plan.append((tick, "write", key, f"v{tick}-{key}"))

        n_reads = int(reads_per_tick) + (1 if rng.random() < reads_per_tick % 1 else 0)
        for _ in range(n_reads):
            node_id = rng.choice(list(node_ids))
            key = rng.choice(hot_keys) if rng.random() < hot_ratio else rng.choice(all_keys)
            plan.append((tick, "read", node_id, key))
    return plan


@dataclass
class RunResult:
    kind: Kind
    ticks: int
    l2: L2Cache
    nodes: Dict[str, L1Cache]
    bus: EventBus
    stale_online_reads: int = 0     # 在线/对账后读到脏值——必须为 0
    stale_offline_reads: int = 0    # 失联期间本地副本过期（可接受的降级）
    unavailable_reads: int = 0
    correct: bool = True
    failures: List[str] = field(default_factory=list)

    def l2_rereads(self) -> int:
        """L2 承担的总重读量（所有发往 L2 的 get 调用）。"""
        return self.l2.gets

    def aggregate_l1(self) -> L1Metrics:
        total = L1Metrics()
        for node in self.nodes.values():
            m = node.metrics
            for name in total.__dict__:
                setattr(total, name, getattr(total, name) + getattr(m, name))
        return total


class Simulator:
    def __init__(
        self,
        kind: Kind,
        node_ids: Sequence[str],
        *,
        num_partitions: int = 4,
        retention: int = 16,
        delay_range: Tuple[int, int] = (1, 1),
        duplicate_prob: float = 0.0,
        lag_policy: str = "bypass",
        announce_interval: int = 5,
        reorder_window: int = 8,
        seed: int = 0,
    ):
        self.kind = kind
        self.node_ids = list(node_ids)
        self.announce_interval = announce_interval
        self.l2 = L2Cache(num_partitions=num_partitions, retention=retention, kind=kind)
        self.bus = EventBus(delay_range=delay_range, duplicate_prob=duplicate_prob, seed=seed)
        self.nodes: Dict[str, L1Cache] = {}
        for node_id in node_ids:
            node = L1Cache(node_id, self.l2, reorder_window=reorder_window, lag_policy=lag_policy)
            self.nodes[node_id] = node
            self.bus.subscribe(node_id, self._make_handler(node))
        self.reconnect_outcomes: List[Tuple[int, str, Dict[int, ReplayOutcome]]] = []

    def _make_handler(self, node: L1Cache):
        from .events import Announcement, Invalidation

        def handler(message):
            if isinstance(message, Invalidation):
                node.on_invalidation(message)
            elif isinstance(message, Announcement):
                node.on_announcement(message)

        return handler

    def run(self, plan: Sequence[Action]) -> RunResult:
        result = RunResult(kind=self.kind, ticks=0, l2=self.l2, nodes=self.nodes, bus=self.bus)
        max_tick = max((a[0] for a in plan), default=0)

        # 按 tick 分组，保持计划内顺序
        by_tick: Dict[int, List[Action]] = {}
        for action in plan:
            by_tick.setdefault(action[0], []).append(action)

        for tick in range(max_tick + 1):
            result.ticks = tick + 1
            for action in by_tick.get(tick, ()):
                self._execute(action, tick, result)
            if self.announce_interval > 0 and tick % self.announce_interval == 0:
                # 版本通告走带外即时通道（独立于失效事件流的低延迟控制面），
                # 这样它才能在失效流积压时抢先暴露水位差
                ann = self.l2.announce(tick)
                for node_id in self.node_ids:
                    if self.bus.is_online(node_id):
                        self.nodes[node_id].on_announcement(ann)
            self.bus.pump(tick)

        # 排空剩余延迟消息
        flush_tick = max_tick + self.bus.pending() + 2
        self.bus.pump(flush_tick)
        result.correct = not result.failures
        return result

    def _execute(self, action: Action, tick: int, result: RunResult) -> None:
        _, op = action[0], action[1]

        if op == "write":
            _, _, key, value = action
            event = self.l2.put(key, value)
            # 只向在线节点广播；离线节点的消息在总线侧直接丢弃
            online_nodes = [n for n in self.node_ids if self.bus.is_online(n)]
            self.bus.publish(tick, online_nodes, event)

        elif op == "read":
            _, _, node_id, key = action
            node = self.nodes[node_id]
            got = node.get(key)
            truth = self.l2.get(key)
            # 上面的 l2.get 只是读真值，不计入 L2 重读量统计
            self.l2.gets -= 1
            truth_value = None if truth.entry is None else truth.entry.value

            partition = self.l2.partition_of(key)
            if node.state(partition).value == "offline":
                if got is not None and got != truth_value:
                    result.stale_offline_reads += 1
                if got is None:
                    result.unavailable_reads += 1
            else:
                if got != truth_value:
                    result.stale_online_reads += 1
                    result.failures.append(
                        f"tick={tick} node={node_id} key={key} got={got!r} truth={truth_value!r}"
                    )

        elif op == "offline":
            _, _, node_id = action
            self.bus.set_online(node_id, False)
            self.nodes[node_id].go_offline()

        elif op == "online":
            _, _, node_id = action
            self.bus.set_online(node_id, True)
            outcomes = self.nodes[node_id].reconnect()
            self.reconnect_outcomes.append((tick, node_id, outcomes))

        else:
            raise AssertionError(f"unknown action: {action}")
