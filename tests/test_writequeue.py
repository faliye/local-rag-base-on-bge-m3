"""写入队列测试。

要证的不是"包了一层还能跑"，而是**写操作真的被串成了一条线**：
任何时刻最多一个写任务在执行，且执行顺序 = 投递顺序。
这是那一整类写竞态"结构上不可能发生"的依据 —— 证不出来就等于没做。
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.writequeue import WriteQueue  # noqa: E402


def test_writes_never_overlap():
    """并发投递 20 个任务，任何时刻在跑的必须只有 1 个。"""
    q = WriteQueue()
    inflight = 0
    max_inflight = 0
    guard = threading.Lock()

    def job():
        nonlocal inflight, max_inflight
        with guard:
            inflight += 1
            max_inflight = max(max_inflight, inflight)
        time.sleep(0.01)  # 拉长执行窗口，重叠了就一定会被抓到
        with guard:
            inflight -= 1
        return "ok"

    threads = [threading.Thread(target=lambda: q.submit(job)) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert all(not t.is_alive() for t in threads), "有线程卡住"
    assert max_inflight == 1, f"同时有 {max_inflight} 个写任务在跑，没有串行化"


def test_execution_order_matches_submit_order():
    """先投递的先执行 —— 顺序错乱会让 delete_tail 之类的操作落在错误的状态上。"""
    q = WriteQueue()
    done: list[int] = []
    started = threading.Event()

    # 先塞一个慢任务占住写线程，保证后面的任务都在队列里排队
    blocker = threading.Event()

    def slow():
        started.set()
        blocker.wait(timeout=10)
        done.append(-1)

    threading.Thread(target=lambda: q.submit(slow)).start()
    assert started.wait(timeout=10), "写线程没启动"

    threads = []
    for i in range(10):
        threads.append(threading.Thread(target=lambda n=i: q.submit(lambda: done.append(n))))
        threads[-1].start()
        time.sleep(0.01)  # 保证投递顺序确定

    blocker.set()
    for t in threads:
        t.join(timeout=30)
    assert done == [-1] + list(range(10)), f"执行顺序与投递顺序不一致：{done}"


def test_failed_job_does_not_kill_the_writer():
    """一个任务抛异常，后续任务必须照常执行。

    写线程一旦被异常带走，所有后续写入会静默卡死 ——
    表现为"索引命令一直不返回"，排查时毫无线索。
    """
    q = WriteQueue()

    def boom():
        raise ValueError("故意炸")

    with pytest.raises(ValueError, match="故意炸"):
        q.submit(boom)

    assert q.submit(lambda: "still alive") == "still alive", "写线程被异常带走了"
    assert q.stats()["failed"] == 1
    assert q.stats()["done"] >= 1


def test_exception_is_raised_to_the_caller_not_swallowed():
    """异常必须原样抛回调用方 —— 吞掉的话客户端会以为写成功了。"""
    q = WriteQueue()

    def boom():
        raise RuntimeError("向量缓存与库不同步")

    with pytest.raises(RuntimeError, match="不同步"):
        q.submit(boom)


def test_return_value_passes_through():
    """返回值原样传回：HTTP 语义不能因为加了队列而改变。"""
    q = WriteQueue()
    payload = {"chunks": 12, "upserted": 3, "skipped": 9}
    assert q.submit(lambda: payload) == payload


def test_stats_reports_queue_depth():
    """排队深度要可见 —— 否则"索引怎么半天不返回"没法区分排队还是卡死。"""
    q = WriteQueue()
    started = threading.Event()
    blocker = threading.Event()

    def slow():
        started.set()
        blocker.wait(timeout=10)

    threading.Thread(target=lambda: q.submit(slow)).start()
    assert started.wait(timeout=10)
    waiters = [threading.Thread(target=lambda: q.submit(lambda: None)) for _ in range(5)]
    for t in waiters:
        t.start()
    time.sleep(0.3)

    assert q.stats()["pending"] >= 1, f"排队深度没反映出来：{q.stats()}"
    blocker.set()
    for t in waiters:
        t.join(timeout=30)
    assert q.stats()["max_depth"] >= 1
