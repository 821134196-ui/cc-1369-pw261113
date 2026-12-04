"""对比实验：按键增量失效（KEY）vs 按分区重置（PARTITION）。

同一套确定性动作计划在两种失效粒度下各跑一遍，对比：

* L2 数据重读量（gets）与轻量水位探测量（watermark_checks）
* L1 命中率、旁路读、suspect 进入次数
* 重连对账：增量回放次数 / 全量重置次数 / 回放事件数
* 在线脏读（两种粒度都必须为 0）

场景覆盖：

1. 基线：无重复、无离线、低写入压力
2. 重复通知：总线以固定概率复制消息
3. 失联回归：节点离线窗口，事件丢失后重连对账
4. 失效流追不上写入：高写入压力 + 大投递延迟，suspect 旁路生效
5. 日志截断：小 retention + 长离线，强制走全量重置
"""

import sys
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, "/workspace")

from twolevel_cache import Kind  # noqa: E402
from twolevel_cache.simulator import RunResult, Simulator, generate_plan  # noqa: E402


@dataclass
class Scenario:
    name: str
    description: str
    kwargs: dict
    plan_kwargs: dict


SCENARIOS: List[Scenario] = [
    Scenario(
        "baseline",
        "基线：固定延迟 1 tick，无重复，无离线",
        kwargs=dict(retention=32, delay_range=(1, 1), duplicate_prob=0.0),
        plan_kwargs=dict(ticks=150, keyspace=32, writes_per_tick=1.0,
                         reads_per_tick=4.0, offline_windows=[]),
    ),
    Scenario(
        "duplicate_notifications",
        "重复通知：每条消息 35% 概率复制一份",
        kwargs=dict(retention=32, delay_range=(1, 2), duplicate_prob=0.35),
        plan_kwargs=dict(ticks=150, keyspace=32, writes_per_tick=1.0,
                         reads_per_tick=4.0, offline_windows=[]),
    ),
    Scenario(
        "offline_reconnect",
        "失联回归：两个节点各有离线窗口，事件丢失后重连对账",
        kwargs=dict(retention=32, delay_range=(1, 2), duplicate_prob=0.1),
        plan_kwargs=dict(ticks=150, keyspace=32, writes_per_tick=1.2,
                         reads_per_tick=4.0,
                         offline_windows=[("n1", 30, 55), ("n2", 90, 110)]),
    ),
    Scenario(
        "invalidation_lag_mild",
        "轻度滞后：投递延迟 2 tick，suspect 间歇触发",
        kwargs=dict(retention=64, delay_range=(2, 2), duplicate_prob=0.1),
        plan_kwargs=dict(ticks=150, keyspace=24, writes_per_tick=1.5,
                         reads_per_tick=4.0, offline_windows=[]),
    ),
    Scenario(
        "invalidation_lag",
        "失效流追不上写入：投递延迟 4 tick + 高写入压力，长期 suspect",
        kwargs=dict(retention=64, delay_range=(4, 4), duplicate_prob=0.1),
        plan_kwargs=dict(ticks=150, keyspace=24, writes_per_tick=3.0,
                         reads_per_tick=4.0, offline_windows=[]),
    ),
    Scenario(
        "log_truncation",
        "日志截断：retention=6 + 长离线，强制全量重置",
        kwargs=dict(retention=6, delay_range=(1, 2), duplicate_prob=0.1),
        plan_kwargs=dict(ticks=150, keyspace=32, writes_per_tick=2.0,
                         reads_per_tick=4.0,
                         offline_windows=[("n1", 30, 70), ("n2", 80, 120)]),
    ),
]


def run_scenario(scenario: Scenario, kind: Kind) -> RunResult:
    nodes = ["n1", "n2"]
    plan = generate_plan(node_ids=nodes, seed=1234, **scenario.plan_kwargs)
    sim = Simulator(
        kind, nodes, num_partitions=4,
        announce_interval=5, lag_policy="bypass", seed=1234,
        **scenario.kwargs,
    )
    return sim.run(plan)


def metrics_row(r: RunResult) -> Dict[str, int]:
    m = r.aggregate_l1()
    return {
        "L2 数据重读": r.l2.gets,
        "L2 水位探测": r.l2.watermark_checks,
        "L1 命中": m.l1_hits,
        "L1 未命中": m.l1_misses,
        "suspect 旁路": m.bypass_reads,
        "suspect 进入": m.suspect_enter,
        "重复事件": m.duplicate_events,
        "乱序暂存": m.reordered_events,
        "增量回放次数": m.resync_incremental,
        "全量重置次数": m.resync_reset,
        "回放事件数": m.reconcile_events_applied,
        "在线脏读": r.stale_online_reads,
        "离线降级旧读": r.stale_offline_reads,
        "离线不可用": r.unavailable_reads,
    }


def format_table(rows: List[Tuple[str, Dict[str, int]]]) -> str:
    keys = list(rows[0][1].keys())
    widths = [max(len(k), *(len(str(r[1][k])) for r in rows)) for k in keys]
    header = "指标".ljust(14) + "".join(k.rjust(w + 2) for k, w in zip(keys, widths))
    lines = [header, "-" * len(header)]
    for name, vals in rows:
        line = name.ljust(14) + "".join(str(vals[k]).rjust(w + 2) for k, w in zip(keys, widths))
        lines.append(line)
    return "\n".join(lines)


def main() -> None:
    print("=" * 100)
    print("两级缓存对比实验：同一确定性负载，两种失效粒度（数值为两个 L1 节点的合计）")
    print("=" * 100)

    summary: List[Tuple[str, int, int, float]] = []
    for scenario in SCENARIOS:
        r_key = run_scenario(scenario, Kind.KEY)
        r_part = run_scenario(scenario, Kind.PARTITION)
        assert r_key.stale_online_reads == 0, (scenario.name, r_key.failures)
        assert r_part.stale_online_reads == 0, (scenario.name, r_part.failures)
        # 同一计划下 L2 的写入序列与分区水位必须完全一致：
        # 两种模式的差异只来自失效粒度，不来自数据面
        assert r_key.l2.watermarks() == r_part.l2.watermarks()
        assert r_key.l2.puts == r_part.l2.puts

        print(f"\n■ 场景：{scenario.name} —— {scenario.description}")
        print(format_table([
            ("KEY 按键", metrics_row(r_key)),
            ("PART 分区", metrics_row(r_part)),
        ]))

        kg, pg = r_key.l2.gets, r_part.l2.gets
        delta = ((pg - kg) / kg * 100.0) if kg else 0.0
        summary.append((scenario.name, kg, pg, delta))

    print("\n" + "=" * 100)
    print("汇总：L2 数据重读量对比（核心指标）")
    print("=" * 100)
    print(f"{'场景':<26}{'KEY 重读':>12}{'PART 重读':>12}{'分区重置增幅':>16}")
    for name, kg, pg, delta in summary:
        print(f"{name:<26}{kg:>12}{pg:>12}{delta:>15.1f}%")

    print("\n解读：")
    print("1. 两种粒度在线脏读恒为 0——正确性不依赖失效粒度。")
    print("2. PARTITION 模式下任何写入都作废整个分区，热 key 的本地副本被连带淘汰，")
    print("   L2 重读量随分区内写入量放大；KEY 模式只重读真正变化的 key。")
    print("3. 写入越偏斜、分区越大、读越集中在热区，PARTITION 的额外重读越显著。")
    print("4. 日志截断时两种模式都只能全量重置；KEY 在日志可覆盖时保留精确增量优势。")


if __name__ == "__main__":
    main()
