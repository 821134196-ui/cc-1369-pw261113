"""失效事件总线：模拟线上消息通道的延迟、重复与离线丢失。

总线本身不保存消息（消息的持久化在 L2 的有界日志里，重连时走
reconcile RPC 补账）。节点离线期间发布的消息直接不投递——这正是
"失联导致失效事件丢失"的来源。
"""

import heapq
import random
from typing import Callable, Dict, List, Tuple


# (投递时刻, 序列号, 接收节点, 消息)
_Pending = Tuple[int, int, str, object]


class EventBus:
    def __init__(
        self,
        delay_range: Tuple[int, int] = (1, 1),
        duplicate_prob: float = 0.0,
        duplicate_extra_delay: int = 1,
        seed: int = 0,
    ):
        """参数：

        * ``delay_range``         —— 投递延迟（tick）的闭区间，(1,1) 表示固定 1 tick
        * ``duplicate_prob``      —— 每条消息额外复制一份的概率（重复通知）
        * ``duplicate_extra_delay`` —— 重复副本相对原消息的额外延迟
        """
        self._rng = random.Random(seed)
        self._delay_range = delay_range
        self._duplicate_prob = duplicate_prob
        self._dup_delay = duplicate_extra_delay
        self._online: Dict[str, bool] = {}
        self._handlers: Dict[str, Callable[[object], None]] = {}
        self._heap: List[_Pending] = []
        self._serial = 0
        self.published = 0
        self.delivered = 0
        self.dropped_offline = 0
        self.duplicates = 0

    def subscribe(self, node_id: str, handler: Callable[[object], None]) -> None:
        self._online[node_id] = True
        self._handlers[node_id] = handler

    def set_online(self, node_id: str, online: bool) -> None:
        self._online[node_id] = online

    def is_online(self, node_id: str) -> bool:
        return self._online.get(node_id, False)

    def publish(self, tick: int, node_ids: List[str], message: object) -> None:
        """向若干节点广播一条失效事件或版本通告。"""
        self.published += 1
        for node_id in node_ids:
            copies = 1
            if self._rng.random() < self._duplicate_prob:
                copies = 2
                self.duplicates += 1
            for i in range(copies):
                lo, hi = self._delay_range
                delay = self._rng.randint(lo, hi) + (self._dup_delay if i == 1 else 0)
                self._serial += 1
                heapq.heappush(
                    self._heap,
                    (tick + delay, self._serial, node_id, message),
                )

    def pump(self, tick: int) -> None:
        """投递所有到期消息；接收方离线则丢弃（消息不排队等上线）。"""
        while self._heap and self._heap[0][0] <= tick:
            _, _, node_id, message = heapq.heappop(self._heap)
            if not self._online.get(node_id, False):
                self.dropped_offline += 1
                continue
            self.delivered += 1
            self._handlers[node_id](message)

    def pending(self) -> int:
        return len(self._heap)
