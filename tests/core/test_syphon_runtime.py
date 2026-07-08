from ravioli.core.syphon_runtime import RunLoopPump, make_run_loop_pump


def test_make_run_loop_pump_returns_pumpable() -> None:
    pump = make_run_loop_pump()
    assert isinstance(pump, RunLoopPump)
    pump.update_run_loop()
