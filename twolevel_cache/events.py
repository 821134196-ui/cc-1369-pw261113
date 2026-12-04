"""线上协议的数据结构与状态枚举。"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Kind(Enum):
    """失效粒度。

    * ``KEY``       —— 按键增量失效，事件只影响一个 key
    * ``PARTITION`` —— 按分区重置，事件意味着整个分区代次推进，本地副本整区作废
    """

    KEY = "key"
    PARTITION = "partition"


class PartState(Enum):
    """L1 上单个分区的运行状态。"""

    ONLINE = "online"          # 正常接收失效流
    OFFLINE = "offline"        # 节点失联中，事件在总线侧被丢弃
    RECONCILING = "reconciling"  # 重连对账进行中（增量回放或全量重置）


class ReplayOutcome(Enum):
    """重连对账的结局，用来区分"失效事件丢失"与"已发生完整回放"。"""

    NONE = "none"                      # 没有缺口，什么都不用补
    INCREMENTAL = "incremental"        # 日志覆盖缺口：丢失的失效事件逐条回放
    RESET = "reset"                    # 日志已截断：分区全量重置，水位直接跳到最新


@dataclass(frozen=True)
class Invalidation:
    """一次写入产生的失效事件。

    ``seq`` 是分区内单调递增的日志序号（L1 的水位线按它推进）；
    ``version`` 是该 key 数据本身的全局单调版本，用于乱序/重复到达时
    判断本地条目是否真的比事件更旧。
    """

    seq: int
    partition: int
    key: Optional[str]
    version: int
    kind: Kind


@dataclass(frozen=True)
class Announcement:
    """L2 周期性发出的版本通告：每个分区当前的高水位。"""

    tick: int
    watermarks: dict  # type: ignore[type-arg]  # dict[int, int]


@dataclass(frozen=True)
class ReconcileResult:
    """L2 响应 L1 重连对账请求的结果。"""

    outcome: ReplayOutcome
    watermark: int
    events: tuple  # type: ignore[type-arg]  # tuple[Invalidation, ...]
