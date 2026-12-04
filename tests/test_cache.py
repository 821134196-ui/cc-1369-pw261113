"""两级缓存一致性测试。

覆盖矩阵：

* 写/读/失效基本路径、L1 命中与回填
* 重复通知（去重，且不淘汰更新值）
* 乱序事件（暂存、按序排空）
* 失联后增量回放（区分"失效事件丢失"）
* 日志截断后分区全量重置（"已发生完整回放"）
* 版本通告 + suspect 旁路（失效流追不上写入时不脏读）
* 旧值不回填（结构守卫 + 三种运行时场景）
* 两种失效粒度下的随机长计划零在线脏读
"""

import unittest

from twolevel_cache import (
    EventBus,
    Kind,
    L1Cache,
    L2Cache,
    PartState,
    ReplayOutcome,
)
from twolevel_cache.simulator import Simulator, generate_plan


def build(kind=Kind.KEY, retention=16, duplicate_prob=0.0, lag_policy="bypass",
          delay_range=(1, 1), nodes=("n1",), announce_interval=5):
    sim = Simulator(
        kind,
        list(nodes),
        num_partitions=2,
        retention=retention,
        delay_range=delay_range,
        duplicate_prob=duplicate_prob,
        lag_policy=lag_policy,
        announce_interval=announce_interval,
        seed=42,
    )
    return sim


def run(sim, plan):
    result = sim.run(plan)
    assert result.failures == [], result.failures
    return result


def keys_in_partition(l2, partition, count=10):
    out = []
    for i in range(1000):
        key = f"pk{i}"
        if l2.partition_of(key) == partition:
            out.append(key)
            if len(out) == count:
                return out
    raise AssertionError("not enough keys in partition")


class BasicPathTests(unittest.TestCase):
    def test_write_then_miss_populates_l1_then_hit(self):
        sim = build()
        l1, l2 = sim.nodes["n1"], sim.l2
        run(sim, [
            (0, "write", "a", 1),
            (2, "read", "n1", "a"),   # 失效先到，本地 miss -> 回源回填
            (3, "read", "n1", "a"),   # 命中 L1
        ])
        self.assertEqual(l1.metrics.l1_misses, 1)
        self.assertEqual(l1.metrics.l1_hits, 1)
        self.assertEqual(l1.local_entry("a").value, 1)

    def test_invalidation_evicts_cached_key(self):
        sim = build()
        l1 = sim.nodes["n1"]
        result = run(sim, [
            (0, "write", "a", 1),
            (2, "read", "n1", "a"),   # 回填 -> 1 次 miss
            (4, "write", "a", 2),     # 失效事件（tick=5 投递）淘汰本地条目
            (6, "read", "n1", "a"),   # 已淘汰 -> miss，从 L2 取新值并回填
            (7, "read", "n1", "a"),   # 命中新值
        ])
        self.assertEqual(result.stale_online_reads, 0)
        self.assertEqual(l1.local_entry("a").value, 2)
        self.assertEqual(l1.metrics.l1_hits, 1)
        self.assertEqual(l1.metrics.l1_misses, 2)

    def test_partition_mode_reset_event_evicts_whole_partition(self):
        sim = build(kind=Kind.PARTITION)
        l1, l2 = sim.nodes["n1"], sim.l2
        p0_keys = keys_in_partition(l2, 0, count=3)
        plan = [(0, "write", k, 1) for k in p0_keys]
        plan += [(2, "read", "n1", k) for k in p0_keys]   # 全部回填
        plan.append((4, "write", p0_keys[0], 2))           # 分区重置事件
        plan.append((6, "read", "n1", p0_keys[1]))         # 旁路读触发重置落地
        run(sim, plan)
        # 重置事件当 tick 已清空分区；之后读过的 key 以新版本回填，
        # 没读过的 key 本地仍然没有
        self.assertNotIn(p0_keys[2], l1.cached_keys())
        self.assertEqual(l1.local_entry(p0_keys[1]).version, l2.get(p0_keys[1]).entry.version)


class DuplicateAndOrderTests(unittest.TestCase):
    def test_duplicate_notifications_are_idempotent(self):
        sim = build(duplicate_prob=1.0)  # 总线对每条消息复制一份
        l1 = sim.nodes["n1"]
        result = run(sim, [
            (0, "write", "a", 1),
            (2, "read", "n1", "a"),
            (4, "write", "a", 2),
            (6, "read", "n1", "a"),
            (8, "read", "n1", "a"),
        ])
        self.assertEqual(result.stale_online_reads, 0)
        self.assertGreaterEqual(l1.metrics.duplicate_events, 2)
        self.assertEqual(l1.local_entry("a").version, 2)

    def test_duplicate_event_never_evicts_fresher_local_entry(self):
        """直接驱动 L1：先给新值，再喂一条同 key 的旧事件。"""
        l2 = L2Cache(num_partitions=1, retention=8, kind=Kind.KEY)
        l1 = L1Cache("n1", l2)
        l2.put("a", 1)                       # version=1, seq=1
        l1.on_invalidation(l2.snapshot_log(0)[0])
        l1.get("a")                          # 回填 version=1
        l2.put("a", 2)                       # version=2, seq=2
        l1.on_invalidation(l2.snapshot_log(0)[-1])
        l1.get("a")                          # 回填 version=2
        # 重放 seq=1 的旧事件（迟到/重复），不能淘汰 version=2 的本地条目
        old = l2.snapshot_log(0)[0]
        l1.on_invalidation(old)
        self.assertIsNotNone(l1.local_entry("a"))
        self.assertEqual(l1.local_entry("a").version, 2)
        self.assertGreaterEqual(l1.metrics.stale_events_ignored, 1)

    def test_reordered_events_drain_in_sequence_order(self):
        l2 = L2Cache(num_partitions=1, retention=8, kind=Kind.KEY)
        l1 = L1Cache("n1", l2)
        events = [l2.put("a", i) for i in range(1, 4)]  # seq 1,2,3
        l1.on_invalidation(events[2])  # 先到 seq=3 -> 暂存，水位不动
        self.assertEqual(l1.watermark(0), 0)
        self.assertEqual(l1.metrics.reordered_events, 1)
        l1.on_invalidation(events[0])  # seq=1 -> 应用；seq=2 仍缺，暂存区留 seq=3
        self.assertEqual(l1.watermark(0), 1)
        self.assertEqual(set(l1._pending[0]), {3})
        l1.on_invalidation(events[1])  # seq=2 到达 -> 应用并排空暂存的 seq=3
        self.assertEqual(l1.watermark(0), 3)


class ReconnectTests(unittest.TestCase):
    def test_offline_lost_invalidations_replayed_incrementally(self):
        """失联期间的失效事件仍在 L2 日志内 -> 增量回放。"""
        sim = build(retention=32)
        l1, l2 = sim.nodes["n1"], sim.l2
        p0 = keys_in_partition(l2, 0, count=3)
        plan = [
            (0, "write", p0[0], 1),
            (2, "read", "n1", p0[0]),     # 回填
            (3, "offline", "n1"),
            (4, "write", p0[0], 2),       # 离线期间：事件在总线侧丢失
            (5, "write", p0[1], 9),
            (6, "online", "n1"),          # 重连对账（当 tick 同步完成）
        ]
        result = run(sim, plan)
        outcomes = sim.reconnect_outcomes[0][2]
        self.assertEqual(outcomes[0], ReplayOutcome.INCREMENTAL)
        self.assertEqual(l1.metrics.resync_incremental, 1)
        self.assertEqual(l1.metrics.resync_reset, 0)
        # 增量回放精确淘汰被写过的 key；未被写过的本地条目继续保留
        self.assertIsNone(l1.local_entry(p0[0]))
        self.assertNotIn(p0[1], l1.cached_keys())
        # 之后的读全部得到 L2 真值，零脏读
        result2 = run(sim, [(7, "read", "n1", p0[0]), (8, "read", "n1", p0[1])])
        self.assertEqual(result2.stale_online_reads, 0)
        self.assertEqual(l1.local_entry(p0[0]).value, 2)
        self.assertEqual(l1.local_entry(p0[1]).value, 9)

    def test_log_truncation_forces_full_partition_reset(self):
        """缺口超出日志保留 -> 完整回放（分区重置），结局可与增量区分。"""
        sim = build(retention=4)
        l1, l2 = sim.nodes["n1"], sim.l2
        p0 = keys_in_partition(l2, 0, count=6)
        plan = [
            (0, "write", p0[0], 1),
            (2, "read", "n1", p0[0]),
            (3, "offline", "n1"),
        ]
        # 离线期间对分区 0 写入超过 retention，日志把旧事件截断
        plan += [(4 + i, "write", p0[i % len(p0)], 100 + i) for i in range(6)]
        plan += [
            (11, "online", "n1"),   # 对账当 tick 立即检查：本地分区已清空
            (12, "read", "n1", p0[0]),
            (13, "read", "n1", p0[1]),
        ]
        result = run(sim, plan)
        self.assertEqual(result.stale_online_reads, 0)
        outcomes = sim.reconnect_outcomes[0][2]
        self.assertEqual(outcomes[0], ReplayOutcome.RESET)
        self.assertEqual(l1.metrics.resync_reset, 1)
        self.assertEqual(l1.metrics.resync_incremental, 0)
        # 重置后读回的都是 L2 真值
        self.assertEqual(l1.local_entry(p0[0]).value, 100)
        self.assertEqual(l1.local_entry(p0[1]).value, 101)

    def test_reset_discards_stale_local_value_without_backfill(self):
        """重置路径：本地旧值只能被丢弃，绝不能写回 L2。"""
        l2 = L2Cache(num_partitions=1, retention=2, kind=Kind.KEY)
        l1 = L1Cache("n1", l2)
        l2.put("a", 1)
        l1.get("a")  # 本地缓存 value=1
        l1.go_offline()
        # 写爆日志：retention=2，写 4 次后 seq=1 的事件已被截断
        for i in range(2, 6):
            l2.put("a", i)
        l2_puts_before = l2.puts
        outcomes = l1.reconnect()
        self.assertEqual(outcomes[0], ReplayOutcome.RESET)
        # 重置后本地分区被清空，读回的是 L2 真值，且 L1 没有任何写回
        self.assertIsNone(l1.local_entry("a"))
        self.assertEqual(l2.puts, l2_puts_before)
        self.assertEqual(l2.get("a").entry.value, 5)

    def test_offline_window_serves_stale_local_but_heals_on_reconnect(self):
        """失联期间可读旧副本（降级），重连后立刻恢复一致。"""
        sim = build(retention=32)
        l1, l2 = sim.nodes["n1"], sim.l2
        p0 = keys_in_partition(l2, 0, count=1)
        result = run(sim, [
            (0, "write", p0[0], 1),
            (2, "read", "n1", p0[0]),
            (3, "offline", "n1"),
            (4, "write", p0[0], 2),
            (5, "read", "n1", p0[0]),   # 离线降级：读到旧值 1
            (6, "online", "n1"),
            (7, "read", "n1", p0[0]),   # 对账后：读到新值 2
        ])
        self.assertEqual(result.stale_offline_reads, 1)
        self.assertEqual(result.stale_online_reads, 0)

    def test_stale_local_value_never_backfills_l2_across_nodes(self):
        """n1 带着失联期旧值重连：它的旧值绝不能覆盖 L2 / 影响 n2。"""
        sim = build(retention=32, nodes=("n1", "n2"))
        n1, n2, l2 = sim.nodes["n1"], sim.nodes["n2"], sim.l2
        p0 = keys_in_partition(l2, 0, count=1)
        run(sim, [
            (0, "write", p0[0], "shared-1"),
            (2, "read", "n1", p0[0]),   # n1 缓存 shared-1
            (2, "read", "n2", p0[0]),   # n2 缓存 shared-1
            (3, "offline", "n1"),
            (4, "write", p0[0], "shared-2"),  # L2 与 n2 前进，n1 停在旧值
            (5, "read", "n2", p0[0]),
            (6, "online", "n1"),               # n1 对账，旧值只能丢弃
            (7, "read", "n1", p0[0]),
        ])
        # L2 真值从未被任何 L1 写回污染
        self.assertEqual(l2.get(p0[0]).entry.value, "shared-2")
        self.assertEqual(n1.local_entry(p0[0]).value, "shared-2")
        # n2 的读同样始终拿到真值（无论本地是否保留副本）
        self.assertEqual(n2.get(p0[0]), "shared-2")
        self.assertEqual(l2.puts, 2)  # 只有两次客户端写入，无 L1 回填


    def test_one_reconnect_can_mix_incremental_and_reset_across_partitions(self):
        """同一次重连：日志可覆盖的分区走增量，被截断的分区走全量重置。"""
        sim = build(retention=4)
        l1, l2 = sim.nodes["n1"], sim.l2
        p0 = keys_in_partition(l2, 0, count=6)
        p1 = keys_in_partition(l2, 1, count=2)
        plan = [
            (0, "write", p0[0], 1), (0, "write", p1[0], 1),
            (2, "read", "n1", p0[0]), (2, "read", "n1", p1[0]),
            (3, "offline", "n1"),
        ]
        # 分区 0 写爆 retention（截断 -> RESET）；分区 1 只写 1 次（可补 -> INCREMENTAL）
        plan += [(4 + i, "write", p0[i % len(p0)], 50 + i) for i in range(6)]
        plan.append((8, "write", p1[1], 7))
        plan += [
            (11, "online", "n1"),
            (12, "read", "n1", p0[0]),
            (13, "read", "n1", p1[1]),
        ]
        result = run(sim, plan)
        self.assertEqual(result.stale_online_reads, 0)
        outcomes = sim.reconnect_outcomes[0][2]
        self.assertEqual(outcomes[0], ReplayOutcome.RESET)
        self.assertEqual(outcomes[1], ReplayOutcome.INCREMENTAL)
        self.assertEqual(l1.metrics.resync_reset, 1)
        self.assertEqual(l1.metrics.resync_incremental, 1)


class AnnouncementAndLagTests(unittest.TestCase):
    def _p0_keys(self, l2, n=4):
        return keys_in_partition(l2, 0, count=n)

    def test_announcement_marks_suspect_without_waiting_for_a_read(self):
        """通告的价值：没有读流量时也能主动发现滞后，下一次读直接旁路。

        逐读水位探测只能在"读发生时"发现滞后；版本通告让 L1 在写积压
        期间就把分区标记 suspect，第一次落到该分区的读不再先碰本地副本。
        """
        sim = build(retention=64, announce_interval=4, delay_range=(3, 3))
        l1, l2 = sim.nodes["n1"], sim.l2
        p0 = self._p0_keys(l2)
        plan = [
            (0, "write", p0[0], 1),
            (3, "read", "n1", p0[0]),   # 回填，之后不再读，探测无从触发
        ]
        # tick 4..7 持续突发写；总线延迟 3 tick，事件全部积压在路上。
        # tick=8 的通告（tick 8 发、tick 11 到）先于迟到事件暴露水位差
        plan += [(4 + i, "write", p0[i % len(p0)], i) for i in range(4)]
        plan.append((12, "read", "n1", p0[0]))   # 分区已 suspect -> 旁路
        result = run(sim, plan)
        self.assertEqual(result.stale_online_reads, 0)
        self.assertGreaterEqual(l1.metrics.suspect_enter, 1)
        self.assertGreaterEqual(l1.metrics.bypass_reads, 1)

    def test_read_path_watermark_probe_catches_lag_between_announcements(self):
        """两个通告之间的滞后由逐读水位探测兜住，同样不脏读。"""
        sim = build(retention=64, announce_interval=1000, delay_range=(3, 3))
        l1, l2 = sim.nodes["n1"], sim.l2
        p0 = self._p0_keys(l2, 3)
        result = run(sim, [
            (0, "write", p0[0], 1),
            (3, "read", "n1", p0[0]),   # 回填（延迟 3，tick=3 事件已齐）
            (4, "write", p0[1], 7),     # 新写，失效 tick=7 才到
            (6, "read", "n1", p0[0]),   # 探测发现分区水位更高 -> 旁路
        ])
        self.assertEqual(result.stale_online_reads, 0)
        self.assertGreaterEqual(l1.metrics.suspect_enter, 1)
        self.assertGreaterEqual(l1.metrics.bypass_reads, 1)

    def test_suspect_clears_after_invalidation_stream_catches_up(self):
        sim = build(retention=64, announce_interval=4, delay_range=(3, 3))
        l1, l2 = sim.nodes["n1"], sim.l2
        p0 = self._p0_keys(l2, 3)
        plan = [(0, "write", p0[0], 1), (3, "read", "n1", p0[0])]
        plan += [(4 + i, "write", p0[i % 3], i) for i in range(4)]
        plan.append((12, "read", "n1", p0[0]))   # 积压期：进入 suspect
        plan.append((20, "read", "n1", p0[0]))   # 事件流早已追平：解除
        result = run(sim, plan)
        self.assertEqual(result.stale_online_reads, 0)
        self.assertGreaterEqual(l1.metrics.suspect_enter, 1)
        self.assertGreaterEqual(l1.metrics.suspect_clear, 1)
        self.assertFalse(l1.is_suspect(0))

    def test_reconcile_lag_policy_catches_up_immediately(self):
        sim = build(retention=64, lag_policy="reconcile",
                    announce_interval=4, delay_range=(3, 3))
        l1, l2 = sim.nodes["n1"], sim.l2
        p0 = self._p0_keys(l2, 3)
        plan = [(0, "write", p0[0], 1), (3, "read", "n1", p0[0])]
        plan += [(4 + i, "write", p0[i % 3], i) for i in range(4)]
        plan.append((12, "read", "n1", p0[0]))   # 通告触发主动对账
        result = run(sim, plan)
        self.assertEqual(result.stale_online_reads, 0)
        self.assertGreaterEqual(l1.metrics.resync_incremental, 1)


class BackfillGuardTests(unittest.TestCase):
    def test_l2_refuses_put_from_l1_caller(self):
        l2 = L2Cache(num_partitions=1)
        with self.assertRaises(PermissionError):
            l2.put("a", 1, caller="l1")

    def test_l1_has_no_write_path_to_l2(self):
        import inspect

        src = inspect.getsource(L1Cache)
        self.assertNotIn(".put(", src)
        self.assertNotIn("caller=", src)

    def test_l1_fresh_value_survives_late_stale_event(self):
        """本地比事件新（其他节点已写过又收到迟到广播）：不回填、不误删。"""
        l2 = L2Cache(num_partitions=1, retention=8)
        l1 = L1Cache("n1", l2)
        e1 = l2.put("a", 1)
        l1.on_invalidation(e1)          # 水位推进到 1
        l1.get("a")                     # 本地 version=1
        e2 = l2.put("a", 2)
        l1.on_invalidation(e2)          # 正常失效淘汰，水位推进到 2
        l1.get("a")                     # 本地 version=2
        # 此刻重放 seq=1 的旧事件（消息重复/极端乱序）：
        # 本地条目 version=2 > 事件 version=1，必须保留
        l1.on_invalidation(e1)
        self.assertEqual(l1.local_entry("a").version, 2)
        self.assertGreaterEqual(l1.metrics.stale_events_ignored, 1)
        self.assertEqual(l1.watermark(0), 2)


class RandomPlanInvariantTests(unittest.TestCase):
    def _assert_no_stale_reads(self, kind, seed):
        plan = generate_plan(
            ticks=120,
            node_ids=("n1", "n2"),
            keyspace=24,
            writes_per_tick=1.5,
            reads_per_tick=3.0,
            offline_windows=[("n1", 20, 40), ("n2", 60, 75)],
            seed=seed,
        )
        sim = build(kind=kind, retention=8, duplicate_prob=0.25,
                    delay_range=(1, 3), nodes=("n1", "n2"))
        result = sim.run(plan)
        self.assertEqual(result.stale_online_reads, 0, result.failures)

    def test_key_mode_random_plan(self):
        self._assert_no_stale_reads(Kind.KEY, seed=7)

    def test_partition_mode_random_plan(self):
        self._assert_no_stale_reads(Kind.PARTITION, seed=7)

    def test_plan_is_deterministic(self):
        kwargs = dict(ticks=30, node_ids=("n1",), keyspace=8,
                      writes_per_tick=1.0, reads_per_tick=2.0, seed=3)
        self.assertEqual(generate_plan(**kwargs), generate_plan(**kwargs))


class EdgeCaseTests(unittest.TestCase):
    def test_empty_plan_does_nothing(self):
        sim = build()
        result = sim.run([])
        self.assertEqual(result.l2_rereads(), 0)
        self.assertEqual(result.stale_online_reads, 0)
        self.assertEqual(sim.nodes["n1"].metrics.l1_hits, 0)

    def test_stale_announcement_never_raises_suspect(self):
        """比本地水位更旧的通告（网络延迟）不能触发 suspect。"""
        from twolevel_cache import Announcement

        l2 = L2Cache(num_partitions=1, retention=8)
        l1 = L1Cache("n1", l2)
        l2.put("a", 1)
        l1.on_invalidation(l2.snapshot_log(0)[0])  # 水位到 1
        # 通告一个更旧的水位 0
        l1.on_announcement(Announcement(tick=99, watermarks={0: 0}))
        self.assertFalse(l1.is_suspect(0))
        self.assertEqual(l1.metrics.suspect_enter, 0)

    def test_single_partition_partition_mode_acts_like_global_reset(self):
        """单分区下，一条更新版本的分区重置事件作废该分区全部本地副本。"""
        # 用 KEY 模式先建立 3 个本地副本
        l2 = L2Cache(num_partitions=1, retention=16, kind=Kind.KEY)
        node = L1Cache("nx", l2)
        for i in range(3):
            node.on_invalidation(l2.put(f"k{i}", i))
        for i in range(3):
            node.get(f"k{i}")
        self.assertEqual(len(node.cached_keys()), 3)
        # 切换到 PARTITION 粒度后的一次写入，版本更新、事件覆盖整个分区
        l2.kind = Kind.PARTITION
        reset_event = l2.put("k0", 99)
        self.assertIsNone(reset_event.key)
        node.on_invalidation(reset_event)
        self.assertEqual(node.cached_keys(), set())

    def test_reconnect_without_any_offline_returns_none(self):
        l2 = L2Cache(num_partitions=2, retention=8)
        l1 = L1Cache("n1", l2)
        outcomes = l1.reconnect()  # 本就 ONLINE
        self.assertTrue(all(o is ReplayOutcome.NONE for o in outcomes.values()))
        self.assertEqual(l1.metrics.resync_reset, 0)
        self.assertEqual(l1.metrics.resync_incremental, 0)


if __name__ == "__main__":
    unittest.main()
