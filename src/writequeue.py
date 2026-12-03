"""单写入线程 + 任务队列：把所有写操作串成一条线。

为什么值得做：
    写入路径 99.5% 的时间在 GPU 编码上（实测同一份数据，要编码 194ms/块、
    全部跳过 0.96ms/块，差 200 倍），而编码本来就被 embedder 锁串行化了 ——
    2GB 显存一次只能跑一个 batch。所以单写入线程几乎不损失吞吐。

    换来的是把一整类竞态从"靠锁纪律挡住"变成"结构上不可能发生"：
    `plan → 编码 → upsert → delete_tail` 由单线程顺序执行，天然原子；
    prune 走同一条队列，不会再插进别人编码到一半的中间。
    本项目此前修过 7 个并发缺陷、其中 3 个静默丢数据 —— 这个数字本身
    就说明锁纪律在这里很难做对。

HTTP 语义保持不变：请求线程投递任务后**等自己那个 future**，
仍然同步返回统计，客户端和 skill 一行都不用改。
"""
from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future
from typing import Any, Callable

# 队列上限：写入方最多也就几台机器，堆到这个数说明下游卡死了，
# 与其无限堆积到内存耗尽，不如快速失败让客户端重试（重试是幂等的）。
MAX_PENDING = 256


class _Job:
    __slots__ = ("fn", "future", "label", "enqueued_at")

    def __init__(self, fn: Callable[[], Any], label: str) -> None:
        self.fn = fn
        self.future: Future = Future()
        self.label = label
        self.enqueued_at = time.perf_counter()


class WriteQueue:
    def __init__(self) -> None:
        self._q: queue.Queue[_Job | None] = queue.Queue(maxsize=MAX_PENDING)
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()
        self._stats = {"done": 0, "failed": 0, "max_wait_ms": 0.0, "max_depth": 0}

    def _ensure_running(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        with self._start_lock:
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._run, name="bge-writer", daemon=True
            )
            self._thread.start()

    def _run(self) -> None:
        while True:
            job = self._q.get()
            if job is None:  # 停止信号
                self._q.task_done()
                return
            waited = (time.perf_counter() - job.enqueued_at) * 1000
            self._stats["max_wait_ms"] = max(self._stats["max_wait_ms"], waited)
            try:
                job.future.set_result(job.fn())
                self._stats["done"] += 1
            except BaseException as e:  # noqa: BLE001
                # 一个任务失败绝不能拖垮写线程 —— 否则后续所有写入静默卡死，
                # 表现为"索引命令一直不返回"，排查起来毫无线索。
                job.future.set_exception(e)
                self._stats["failed"] += 1
            finally:
                self._q.task_done()

    def submit(self, fn: Callable[[], Any], label: str = "") -> Any:
        """投递写任务并等它完成。异常原样抛回调用方，语义与直接调用一致。"""
        self._ensure_running()
        job = _Job(fn, label)
        try:
            self._q.put(job, timeout=30)
        except queue.Full as e:
            raise RuntimeError(
                f"写入队列已满（{MAX_PENDING} 个待处理），服务端可能卡住了；"
                f"稍后重试即可，重复提交是幂等的"
            ) from e
        self._stats["max_depth"] = max(self._stats["max_depth"], self._q.qsize())
        return job.future.result()

    def stats(self) -> dict:
        return {
            "pending": self._q.qsize(),
            "running": bool(self._thread and self._thread.is_alive()),
            **self._stats,
            "max_wait_ms": round(self._stats["max_wait_ms"], 1),
        }


_INSTANCE: WriteQueue | None = None
_INIT_LOCK = threading.Lock()


def get_write_queue() -> WriteQueue:
    global _INSTANCE
    if _INSTANCE is None:
        with _INIT_LOCK:
            if _INSTANCE is None:
                _INSTANCE = WriteQueue()
    return _INSTANCE
