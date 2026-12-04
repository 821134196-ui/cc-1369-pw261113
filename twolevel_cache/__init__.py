"""本地两级应用缓存：L1 节点本地缓存 + L2 共享缓存的一致性模拟。

模块组成：

* ``events``    —— 线上协议的消息与状态定义
* ``l2``        —— 二级缓存：数据本体、分区序号、有界失效日志、版本通告
* ``bus``       —— 失效事件总线：延迟、重复投递、离线丢消息
* ``l1``        —— 一级缓存：水位线、乱序暂存、重连对账、suspect 旁路读
* ``simulator`` —— 确定性离散事件驱动器与工作负载
"""

from .events import Announcement, Invalidation, Kind, PartState, ReconcileResult, ReplayOutcome
from .l1 import L1Cache, L1Metrics
from .l2 import L2Cache
from .bus import EventBus

__all__ = [
    "Announcement",
    "Invalidation",
    "Kind",
    "PartState",
    "ReconcileResult",
    "ReplayOutcome",
    "L1Cache",
    "L1Metrics",
    "L2Cache",
    "EventBus",
]
