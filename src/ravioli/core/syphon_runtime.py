"""Shared Cocoa run-loop pump for Syphon discovery / receive / publish.

Syphon はサーバー発見・新フレーム通知を distributed notification で行うため、
run-loop を定期的に回さないとイベントが届かない。sink(送信) と source(受信) の
双方がこの pump を使う。darwin 専用 — syphon は各コードパス内で遅延 import する。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

RUN_LOOP_PUMP_INTERVAL_S = 0.001


@runtime_checkable
class RunLoopPump(Protocol):
    """1 回の呼び出しで保留中の Cocoa イベントを短時間処理する。"""

    def update_run_loop(self) -> None: ...


def make_run_loop_pump() -> RunLoopPump:
    """発見・受信・送信で共有する run-loop pump を作る。

    SyphonServerDirectory.update_run_loop() が run-loop を回す唯一の公開手段なので、
    ここでは discovery directory を pump として流用する(発見結果は使わない)。
    """
    from syphon import SyphonServerDirectory  # pyright: ignore[reportMissingTypeStubs]

    pump = SyphonServerDirectory()
    pump.run_loop_interval = RUN_LOOP_PUMP_INTERVAL_S
    return pump
