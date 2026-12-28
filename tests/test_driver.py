# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from openarm_driver import driver as driver_module
from openarm_driver import health as health_module
from openarm_driver.base_safety import CheckResult
from openarm_driver.config import get_default_config
from openarm_driver.driver import SingleArmDriver
from openarm_driver.health import _HealthMonitor
from openarm_driver.safety import JointPosChecker, JointVelocityChecker


class MotorStub:
    def __init__(self):
        self.position = 0.5
        self.velocity = 0.0
        self.torque = 0.0
        self.tmos = 25
        self.trotor = 30
        self.error = False
        self.code = 0

    def get_position(self):
        return self.position

    def get_velocity(self):
        return self.velocity

    def get_torque(self):
        return self.torque

    def get_state_tmos(self):
        return self.tmos

    def get_state_trotor(self):
        return self.trotor

    def has_error(self):
        return self.error

    def get_error_code(self):
        return self.code


class CounterFake:
    def __init__(self, count=0, ago=1.0):
        self.count = count
        self._ago = ago

    def seconds_ago(self):
        return self._ago


class BusFake:
    def __init__(self):
        for name in health_module._BUS_COUNTER_NAMES:
            setattr(self, name, CounterFake())


class LinkStatsFake:
    def __init__(self, responses=0, commands_sent=0):
        self.responses = responses
        self.commands_sent = commands_sent

    def ask(self, answered=True):
        """Record one command, and its reply unless the axis is silent."""
        self.commands_sent += 1
        if answered:
            self.responses += 1


class CanMock:
    """Stands in for openarm_can.OpenArm and the collections it hands out.

    Calls whose result the driver never looks at (enable_all, recv_all, ...)
    fall through __getattr__ and return the mock itself. Anything whose
    return value the driver reads is implemented explicitly, so a value
    that is compared or indexed is a real one rather than the mock.
    """

    def __init__(self, *args, **kwargs):
        self.motors = []
        self.links = []
        self.bus = BusFake()
        self.link_running = True
        self.unmatched = {}

    def __getattr__(self, name):
        return self

    def __call__(self, *args, **kwargs):
        return self

    def init_arm_motors(self, motor_types, *args):
        self.motors = [MotorStub() for _ in motor_types]
        self.links = [LinkStatsFake() for _ in motor_types]

    def get_motors(self):
        return self.motors

    def get_link_stats(self, i):
        return self.links[i]

    def get_bus_status(self):
        return self.bus

    def is_link_running(self):
        return self.link_running

    def get_unmatched_frames(self):
        return self.unmatched

    def mit_control_all(self, mit_params):
        for motor, mit_param in zip(self.motors, mit_params):
            motor.position = mit_param.q


@pytest.fixture
def can_mock(monkeypatch):
    monkeypatch.setattr("openarm_driver.driver.oa.OpenArm", CanMock)


@pytest.fixture
def config_mock_hard_delta_limit(monkeypatch):
    monkeypatch.setattr(
        "openarm_driver.config.Config.get_joint_delta_position_limits",
        lambda self: [0.5] * 8,
    )


def test_start_syncs_command_to_measured_position(can_mock):
    driver = SingleArmDriver("right_arm")
    assert driver.last_command_dispatch_timestamp_ns is None
    driver.last_command_dispatch_timestamp_ns = 123
    driver.last_command = np.full(8, -100.0)
    driver._on_start = lambda: None

    assert driver.start() is True

    assert driver.last_command_dispatch_timestamp_ns is None
    np.testing.assert_allclose(driver.last_command, driver.latest_state["qpos"])
    assert driver.started


class RejectAfterChecker:
    def __init__(self, accepted_calls):
        self.accepted_calls = accepted_calls
        self.calls = 0

    def check(self, position, **kwargs):
        self.calls += 1
        if self.accepted_calls is None or self.calls <= self.accepted_calls:
            return CheckResult(is_safe=True)
        return CheckResult(is_safe=False, force_stop=True, message="test delta limit")


def test_stop(can_mock, monkeypatch):
    driver = SingleArmDriver("right_arm")
    calls = []
    driver.started = True
    driver._on_stop = lambda: calls.append("trajectory")
    driver.openarm.disable_all = lambda: calls.append("disable")
    monkeypatch.setattr(driver_module.time, "sleep", lambda _: None)

    driver.stop()

    assert calls == ["trajectory", "disable"]
    assert not driver.started
    assert driver.safety_stop_reason is None


def test_stop_skips_motion_after_safety_stop(can_mock, monkeypatch, caplog):
    driver = SingleArmDriver("right_arm", safety_checker=RejectAfterChecker(0))
    assert driver.send_position(driver.last_command) is False
    disable_calls = []
    driver.started = True
    driver._on_stop = lambda: pytest.fail("stop trajectory should be skipped")
    driver.openarm.disable_all = lambda: disable_calls.append(True)
    monkeypatch.setattr("openarm_driver.driver.time.sleep", lambda _: None)

    with caplog.at_level(logging.WARNING):
        driver.stop()

    assert not driver.started
    assert disable_calls == [True]
    assert driver.safety_stop_reason == "test delta limit"
    assert any("skipping stop trajectory" in r.message for r in caplog.records)


def test_stop_can_skip_motion_without_safety_latch(can_mock, monkeypatch):
    driver = SingleArmDriver("right_arm")
    driver.started = True
    driver._on_stop = lambda: pytest.fail("stop trajectory should be skipped")
    calls = []
    driver.openarm.disable_all = lambda: calls.append("disable")
    monkeypatch.setattr(driver_module.time, "sleep", lambda _: None)

    driver.stop(run_trajectory=False)

    assert calls == ["disable"]
    assert not driver.started
    assert driver.safety_stop_reason is None


def test_stop_attempts_disable_when_trajectory_raises(can_mock):
    driver = SingleArmDriver("right_arm")
    driver.started = True
    calls = []

    def fail_trajectory():
        raise RuntimeError("trajectory failed")

    driver._on_stop = fail_trajectory
    driver.openarm.disable_all = lambda: calls.append("disable")
    with pytest.raises(RuntimeError, match="trajectory failed"):
        driver.stop()

    assert calls == ["disable"]
    assert not driver.started


def test_disable_failure_is_not_reported_as_stopped(can_mock):
    driver = SingleArmDriver("right_arm")
    driver.started = True

    def fail_disable():
        raise RuntimeError("disable failed")

    driver.openarm.disable_all = fail_disable
    with pytest.raises(RuntimeError, match="disable failed"):
        driver.stop(run_trajectory=False)
    assert driver.started


def test_safety_stop_reason_is_read_only(can_mock):
    driver = SingleArmDriver("right_arm", safety_checker=RejectAfterChecker(0))
    assert driver.safety_stop_reason is None
    assert driver.send_position(driver.last_command) is False
    assert driver.safety_stop_reason == "test delta limit"
    with pytest.raises(AttributeError):
        driver.safety_stop_reason = None


@pytest.mark.parametrize("phase", ["start", "stop"])
def test_configured_trajectory_stops_on_rejection(can_mock, monkeypatch, caplog, phase):
    monkeypatch.setattr(driver_module.time, "sleep", lambda _: None)
    checker = RejectAfterChecker(1)
    driver = SingleArmDriver("right_arm", safety_checker=checker)
    move = {"position": {"right_arm": [0.6] * 8}, "hz": 10, "duration": 0.4}
    monkeypatch.setattr(
        driver.config, f"get_{phase}_config", lambda: {"moves": [move, move]}
    )
    disable_calls = []
    driver.openarm.disable_all = lambda: disable_calls.append(True)
    driver.started = True

    with caplog.at_level(logging.WARNING):
        result = getattr(driver, phase)()

    assert checker.calls == 2
    assert not driver.started
    assert driver.safety_stop_reason == "test delta limit"
    if phase == "start":
        assert result is False
        assert disable_calls == []
        assert any("startup incomplete" in r.message for r in caplog.records)
    else:
        assert disable_calls == [True]
        assert any("stop trajectory interrupted" in r.message for r in caplog.records)


def test_legacy_start_hook_cannot_hide_latched_failure(can_mock, monkeypatch):
    monkeypatch.setattr(driver_module.time, "sleep", lambda _: None)
    driver = SingleArmDriver("right_arm", safety_checker=RejectAfterChecker(0))

    def legacy_hook():
        driver.smooth_move(driver.last_command, hz=10, duration=0.2)

    driver._on_start = legacy_hook
    assert driver.start() is False
    assert not driver.started
    assert driver.safety_stop_reason == "test delta limit"


def test_start_completes_all_configured_moves(can_mock, monkeypatch):
    monkeypatch.setattr(driver_module.time, "sleep", lambda _: None)
    checker = RejectAfterChecker(None)
    driver = SingleArmDriver("right_arm", safety_checker=checker)
    move = {"position": {"right_arm": [0.6] * 8}, "hz": 10, "duration": 0.3}
    monkeypatch.setattr(
        driver.config, "get_start_config", lambda: {"moves": [move, move]}
    )

    assert driver.start() is True
    assert checker.calls == 6
    assert driver.started
    assert driver.safety_stop_reason is None


def test_start_hook_rejection_latches_and_blocks_commands(can_mock, monkeypatch):
    monkeypatch.setattr(driver_module.time, "sleep", lambda _: None)
    checker = RejectAfterChecker(None)
    driver = SingleArmDriver("right_arm", safety_checker=checker)
    driver._on_start = lambda: False

    assert driver.start() is False
    assert not driver.started
    assert driver.safety_stop_reason == "Start trajectory was interrupted"
    assert driver.send_position(driver.last_command) is False
    assert checker.calls == 0


def test_recovery_clears_latch_and_resyncs_position(can_mock, monkeypatch):
    monkeypatch.setattr(driver_module.time, "sleep", lambda _: None)
    checker = RejectAfterChecker(0)
    driver = SingleArmDriver("right_arm", safety_checker=checker)
    assert driver.send_position(driver.last_command) is False
    driver.stop()
    checker.accepted_calls = None
    monkeypatch.setattr(driver.config, "get_start_config", lambda: {"moves": []})
    driver.last_command = np.full(8, -100.0)
    driver.last_command_dispatch_timestamp_ns = 123

    assert driver.start() is True
    assert driver.started
    assert driver.safety_stop_reason is None
    assert driver.last_command_dispatch_timestamp_ns is None
    np.testing.assert_allclose(driver.last_command, driver.latest_state["qpos"])
    assert driver.send_position(driver.last_command) is True


def test_fetch_position(can_mock):
    driver = SingleArmDriver("right_arm")
    driver.fetch_position(refresh=True)
    driver.fetch_position(refresh=False)


def test_fetch_velocity(can_mock):
    driver = SingleArmDriver("right_arm")
    driver.fetch_velocity(refresh=True)
    driver.fetch_velocity(refresh=False)


def test_fetch_torque(can_mock):
    driver = SingleArmDriver("right_arm")
    driver.fetch_torque(refresh=True)
    driver.fetch_torque(refresh=False)


def test_fetch_mos_temperature(can_mock):
    driver = SingleArmDriver("right_arm")
    temps = driver.fetch_mos_temperature(refresh=True)
    assert temps.tolist() == [25] * 8
    driver.fetch_mos_temperature(refresh=False)


def test_fetch_rotor_temperature(can_mock):
    driver = SingleArmDriver("right_arm")
    temps = driver.fetch_rotor_temperature(refresh=True)
    assert temps.tolist() == [30] * 8
    driver.fetch_rotor_temperature(refresh=False)


def test_fetch_state(can_mock):
    driver = SingleArmDriver("right_arm")
    driver.fetch_state(refresh=True)
    driver.fetch_state(refresh=False)


def test_send_position(can_mock, monkeypatch):
    monkeypatch.setattr("openarm_driver.driver.time.monotonic", lambda: 1.01)
    monkeypatch.setattr("openarm_driver.driver.time.time_ns", lambda: 123)
    driver = SingleArmDriver("right_arm")
    driver.last_command = np.zeros(8)
    driver.last_command_time_s = 1.0
    requested = np.full(8, 0.01)
    expected = requested.copy()

    sent = driver.send_position(requested)
    requested.fill(1.0)

    assert sent
    np.testing.assert_allclose(driver.last_command, expected)
    assert driver.last_command_dispatch_timestamp_ns == 123
    np.testing.assert_allclose(
        driver.latest_state["qpos"][: driver.num_mit_motors],
        expected[: driver.num_mit_motors],
    )


def test_send_position_does_not_update_state_on_dispatch_error(can_mock, monkeypatch):
    driver = SingleArmDriver("right_arm")
    driver.last_command = np.zeros(8)
    driver.last_command_time_s = 1.0
    driver.last_command_dispatch_timestamp_ns = 123
    monkeypatch.setattr("openarm_driver.driver.time.monotonic", lambda: 1.01)
    monkeypatch.setattr("openarm_driver.driver.time.time_ns", lambda: 456)

    def fail_dispatch(_):
        raise RuntimeError("dispatch failed")

    driver.openarm.mit_control_all = fail_dispatch

    with pytest.raises(RuntimeError, match="dispatch failed"):
        driver.send_position(np.full(8, 0.01))

    np.testing.assert_allclose(driver.last_command, np.zeros(8))
    assert driver.last_command_time_s == 1.0
    assert driver.last_command_dispatch_timestamp_ns == 123


def test_smooth_move(can_mock):
    driver = SingleArmDriver("right_arm")
    assert driver.smooth_move([0.0] * 8, 50.0, 1.0) is True


def test_smooth_move_stops_without_sleeping_after_rejection(can_mock, monkeypatch):
    checker = RejectAfterChecker(1)
    driver = SingleArmDriver("right_arm", safety_checker=checker)
    sleeps = []
    monkeypatch.setattr(driver_module.time, "sleep", sleeps.append)

    assert driver.smooth_move(driver.last_command, hz=10, duration=1) is False
    assert checker.calls == 2
    assert sleeps == [0.1]


@pytest.mark.parametrize("phase", ["start", "stop"])
def test_legacy_trajectory_return_none_is_accepted(can_mock, monkeypatch, phase):
    driver = SingleArmDriver("right_arm")
    move = {"position": {"right_arm": [0.5] * 8}, "hz": 10, "duration": 0.1}
    monkeypatch.setattr(
        driver.config, f"get_{phase}_config", lambda: {"moves": [move, move]}
    )
    calls = []
    driver.smooth_move = lambda *args, **kwargs: calls.append(True)

    assert getattr(driver, f"move_to_{phase}_position")() is True
    assert len(calls) == 2


def test_pos_limit(can_mock):
    config = get_default_config()
    checker = JointPosChecker(config.get_joint_limits("right_arm"))
    driver = SingleArmDriver("right_arm", safety_checker=checker)
    upper_limits = config.get_joint_limits("right_arm")[:, 1]
    driver.send_position(upper_limits + 1.0)
    np.testing.assert_allclose(driver.last_command, upper_limits)


def test_delta_pos_limit(can_mock, config_mock_hard_delta_limit, caplog, monkeypatch):
    driver = SingleArmDriver("right_arm")
    previous = driver.last_command.copy()
    command_times = iter([0.0, 1.0, 2.0])
    monkeypatch.setattr(
        "openarm_driver.driver.time.monotonic",
        lambda: next(command_times),
    )

    with caplog.at_level(logging.WARNING, logger="openarm_driver.driver"):
        results = [driver.send_position([3.0] * 8) for _ in range(3)]

    assert results == [False, False, False]
    assert driver.safety_stop_reason is not None
    np.testing.assert_allclose(driver.last_command, previous)
    assert sum("Safety stop" in record.message for record in caplog.records) == 2


def test_velocity_limit():
    checker = JointVelocityChecker([1.0, 2.0])
    driver = SimpleNamespace(last_command=np.zeros(2))

    result = checker.check([1.0, -1.0], driver=driver, dt_s=0.1)

    assert not result.is_safe
    np.testing.assert_allclose(result.fixed_joint_positions, [0.1, -0.2])


def test_default_velocity_limit_updates_command(can_mock, monkeypatch):
    driver = SingleArmDriver("right_arm")
    driver.last_command = np.zeros(8)
    driver.last_command_time_s = 1.0
    monkeypatch.setattr(
        "openarm_driver.driver.time.monotonic",
        lambda: 1.01,
    )

    requested = np.full(8, 0.1)
    limits = np.asarray(driver.config.get_joint_velocity_limits())
    expected = np.clip(requested, -limits * 0.01, limits * 0.01)

    driver.send_position(requested)

    np.testing.assert_allclose(driver.last_command, expected)
    np.testing.assert_allclose(
        driver.latest_state["qpos"][: driver.num_mit_motors],
        expected[: driver.num_mit_motors],
    )
    assert driver.last_command_time_s == pytest.approx(1.01)


@pytest.mark.parametrize("dt_s", [np.nan, np.inf, -0.1])
def test_velocity_limit_rejects_invalid_dt(dt_s):
    checker = JointVelocityChecker([1.0])
    driver = SimpleNamespace(last_command=np.zeros(1))

    with pytest.raises(ValueError, match="period"):
        checker.check([1.0], driver=driver, dt_s=dt_s)


def test_driver_caps_command_dt(can_mock, monkeypatch):
    monkeypatch.setattr("openarm_driver.driver.time.monotonic", lambda: 2.0)

    class RecordingChecker:
        def check(self, joint_positions, **kwargs):
            self.dt_s = kwargs["dt_s"]
            return CheckResult(is_safe=True)

    checker = RecordingChecker()
    driver = SingleArmDriver("right_arm", safety_checker=checker)
    driver.last_command_time_s = 1.0
    driver.send_position(driver.last_command)

    assert checker.dt_s == pytest.approx(0.04)


# --- bus and per-axis health reporting -------------------------------------
#
# The _HealthMonitor tests build the monitor directly from the fakes below,
# without a SingleArmDriver.


class CollectionFake:
    def __init__(self, link, motor):
        self.link = link
        self.motor = motor

    def get_link_stats(self, i):
        return self.link

    def get_motors(self):
        return [self.motor]


class OpenArmFake:
    def __init__(self, bus, link_running=True, unmatched=None):
        self.bus = bus
        self.link_running = link_running
        self.unmatched = unmatched if unmatched is not None else {}

    def get_bus_status(self):
        return self.bus

    def is_link_running(self):
        return self.link_running

    def get_unmatched_frames(self):
        return self.unmatched


def test_bus_counter_logs_once_per_increment(caplog):
    bus = BusFake()
    monitor = _HealthMonitor(OpenArmFake(bus), "right_arm", "can0", [], [])

    with caplog.at_level(logging.WARNING, logger="openarm_driver.driver"):
        monitor._log_bus_health(0.0)
    assert caplog.records == []

    bus.bus_off.count = 1
    with caplog.at_level(logging.WARNING, logger="openarm_driver.driver"):
        monitor._log_bus_health(1.0)
    assert any("bus_off" in r.getMessage() for r in caplog.records)

    # A latched counter that has not moved must not be reported again; at
    # control-loop rates that would be one line per cycle forever. Well past
    # the cooldown, so silence here is about the count, not the rate limit.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="openarm_driver.driver"):
        monitor._log_bus_health(1.0 + health_module.FAULT_LOG_COOLDOWN_S * 2)
    assert caplog.records == []


def test_carrier_loss_and_recovery_each_log_once(caplog):
    openarm = OpenArmFake(BusFake(), link_running=False)
    monitor = _HealthMonitor(openarm, "right_arm", "can0", [], [])

    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_bus_health(0.0)
    assert any("lost carrier" in r.getMessage() for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_bus_health(1.0)
    assert caplog.records == []

    openarm.link_running = True
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_bus_health(2.0)
    assert any("carrier restored" in r.getMessage() for r in caplog.records)


def test_unmatched_frame_reports_only_new_ones(caplog):
    unmatched = {0x00: 3}
    openarm = OpenArmFake(BusFake(), unmatched=unmatched)
    monitor = _HealthMonitor(openarm, "right_arm", "can0", [], [])

    with caplog.at_level(logging.WARNING, logger="openarm_driver.driver"):
        monitor._log_bus_health(0.0)
    assert any("0x00" in r.getMessage() for r in caplog.records)

    # Past the cooldown, so silence means the count did not move.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="openarm_driver.driver"):
        monitor._log_bus_health(health_module.FAULT_LOG_COOLDOWN_S * 2)
    assert caplog.records == []


def test_axis_silence_reported_only_after_the_timeout(caplog):
    now = 100.0
    link = LinkStatsFake()
    collection = CollectionFake(link, MotorStub())
    monitor = _HealthMonitor(
        OpenArmFake(BusFake()), "right_arm", "can0", [collection], [("arm[0]", 0, 0)]
    )

    # Answered: healthy, nothing to say.
    link.ask(answered=True)
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_axis_health(now)
    assert caplog.records == []

    # First unanswered command only starts the clock. Reporting here is what
    # made every axis look silent on the very first cycle.
    link.ask(answered=False)
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_axis_health(now)
    assert caplog.records == []

    # Still inside the timeout.
    now += health_module.AXIS_STALE_TIMEOUT_S / 2
    link.ask(answered=False)
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_axis_health(now)
    assert caplog.records == []

    now += health_module.AXIS_STALE_TIMEOUT_S
    link.ask(answered=False)
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_axis_health(now)
    assert any("went silent" in r.getMessage() for r in caplog.records)

    caplog.clear()
    now += 1.0
    link.ask(answered=False)
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_axis_health(now)
    assert caplog.records == []

    link.ask(answered=True)
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_axis_health(now)
    assert any("responding again" in r.getMessage() for r in caplog.records)


def test_axis_not_addressed_is_not_called_silent(caplog):
    # Polling without sending anything -- fetch_state(refresh=False) in a
    # loop -- must not be read as the motor having gone quiet.
    now = 100.0
    link = LinkStatsFake()
    collection = CollectionFake(link, MotorStub())
    monitor = _HealthMonitor(
        OpenArmFake(BusFake()), "right_arm", "can0", [collection], [("arm[0]", 0, 0)]
    )
    link.ask(answered=True)
    monitor._log_axis_health(now)

    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        for _ in range(5):
            now += health_module.AXIS_STALE_TIMEOUT_S
            monitor._log_axis_health(now)

    assert caplog.records == []


def test_motor_fault_named_in_log_and_cleared(caplog, monkeypatch):
    monkeypatch.setattr(
        health_module.oa,
        "motor_error_to_string",
        lambda code: "OVERCURRENT" if code == 0xA else "UNKNOWN",
        raising=False,
    )
    motor = MotorStub()
    collection = CollectionFake(LinkStatsFake(), motor)
    monitor = _HealthMonitor(
        OpenArmFake(BusFake()), "right_arm", "can0", [collection], [("arm[0]", 0, 0)]
    )

    motor.error = True
    motor.code = 0xA
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_axis_health(0.0)
    assert any("OVERCURRENT" in r.getMessage() for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_axis_health(1.0)
    assert caplog.records == []

    motor.error = False
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor._log_axis_health(2.0)
    assert any("error cleared" in r.getMessage() for r in caplog.records)


def test_check_reports_bus_and_axes_at_most_once_per_interval(caplog):
    bus = BusFake()
    openarm = OpenArmFake(bus)
    motor = MotorStub()
    collection = CollectionFake(LinkStatsFake(), motor)
    monitor = _HealthMonitor(
        openarm, "right_arm", "can0", [collection], [("arm[0]", 0, 0)]
    )

    # A check that is due looks at the bus and at every axis.
    bus.bus_off.count = 1
    motor.error = True
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor.check(100.0)
    messages = [r.getMessage() for r in caplog.records]
    assert any("bus_off" in m for m in messages)
    assert any("arm[0] reports" in m for m in messages)

    # Within the interval nothing is read, so a new fault waits for the next
    # check that is due.
    caplog.clear()
    openarm.link_running = False
    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor.check(100.0 + health_module.HEALTH_CHECK_INTERVAL_S / 2)
    assert caplog.records == []

    with caplog.at_level(logging.INFO, logger="openarm_driver.driver"):
        monitor.check(100.0 + health_module.HEALTH_CHECK_INTERVAL_S * 2)
    assert any("lost carrier" in r.getMessage() for r in caplog.records)


def test_snapshot_reports_each_axis_and_the_bus(monkeypatch):
    # What get_health() returns: a status per axis in axes order, SILENT for
    # one that stopped answering, then the carrier and every bus counter.
    monkeypatch.setattr(
        health_module.oa,
        "motor_error_to_string",
        lambda code: "OVERCURRENT" if code == 0xA else "ENABLED",
        raising=False,
    )
    silent_link = LinkStatsFake()
    faulty = MotorStub()
    faulty.code = 0xA
    bus = BusFake()
    monitor = _HealthMonitor(
        OpenArmFake(bus, link_running=False),
        "right_arm",
        "can0",
        [
            CollectionFake(LinkStatsFake(), MotorStub()),
            CollectionFake(silent_link, MotorStub()),
            CollectionFake(LinkStatsFake(), faulty),
        ],
        [("arm[0]", 0, 0), ("arm[1]", 1, 0), ("gripper", 2, 0)],
    )
    # arm[1] goes unanswered past the timeout, and the carrier drops.
    now = 100.0
    for _ in range(3):
        silent_link.ask(answered=False)
        monitor._log_axis_health(now)
        now += health_module.AXIS_STALE_TIMEOUT_S
    monitor._log_bus_health(now)
    # A different count on each counter, so a mix-up between them shows.
    for count, name in enumerate(health_module._BUS_COUNTER_NAMES):
        getattr(bus, name).count = count

    motor_status, bus_state = monitor.snapshot()

    assert motor_status == ["ENABLED", "SILENT", "OVERCURRENT"]
    assert bus_state == {
        "carrier": False,
        **{name: count for count, name in enumerate(health_module._BUS_COUNTER_NAMES)},
    }


def test_state_update_reports_health(can_mock, caplog, monkeypatch):
    # Through the public entry point, with the driver built normally: a
    # fault that openarm_can starts reporting shows up in the log on the
    # next state update.
    clock = [100.0]
    monkeypatch.setattr(driver_module.time, "monotonic", lambda: clock[0])
    driver = SingleArmDriver("right_arm")

    # Past the check interval, so the fault is not hidden by the throttle.
    clock[0] += health_module.HEALTH_CHECK_INTERVAL_S * 2
    driver.openarm.bus.bus_off.count = 1
    with caplog.at_level(logging.WARNING, logger="openarm_driver.driver"):
        driver.fetch_state()

    assert any("bus_off" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("gripper_posforce", [True, False])
def test_health_monitor_created_on_init(can_mock, monkeypatch, gripper_posforce):
    monkeypatch.setattr(
        "openarm_driver.config.Config.get_gripper_posforce",
        lambda self: gripper_posforce,
    )
    # CanMock hands itself out for every collection, so the gripper gets one
    # of its own here to show which collection the gripper axis reads.
    gripper = CollectionFake(LinkStatsFake(), MotorStub())
    monkeypatch.setattr(CanMock, "get_gripper", lambda self: gripper, raising=False)
    driver = SingleArmDriver("right_arm", can_interface="can1")

    monitor = driver._health_monitor
    assert isinstance(monitor, _HealthMonitor)
    assert monitor.openarm is driver.openarm
    assert monitor.arm_side == "right_arm"
    assert monitor.can_interface == "can1"
    arm = driver.openarm.get_arm()
    if gripper_posforce:
        # Seven MIT joints, then the gripper from its own collection.
        axes = [(f"arm[{i}]", 0, i) for i in range(7)] + [("gripper", 1, 0)]
        collections = [arm, gripper]
    else:
        # The gripper is the eighth MIT motor of the arm.
        axes = [(f"arm[{i}]", 0, i) for i in range(8)]
        collections = [arm]
    assert monitor._axes == axes
    assert monitor._collections == collections


def test_fetch_state_ticks_health_monitor(can_mock, monkeypatch):
    driver = SingleArmDriver("right_arm")
    monkeypatch.setattr(driver_module.time, "monotonic", lambda: 123.0)
    calls = []
    driver.openarm.recv_all = lambda timeout_us: calls.append("recv_all")
    driver._health_monitor.check = lambda now: calls.append(("check", now))

    driver.fetch_state()

    # Once per update, after recv_all(), so it judges the replies just read.
    assert calls == ["recv_all", ("check", 123.0)]


def test_get_health_returns_monitor_snapshot(can_mock):
    driver = SingleArmDriver("right_arm")
    snapshot = (["ENABLED"] * 8, {"carrier": True})
    driver._health_monitor.snapshot = lambda: snapshot

    assert driver.get_health() is snapshot


def test_can_interface_defaults_to_config(can_mock):
    driver = SingleArmDriver("right_arm")
    assert driver.can_interface == get_default_config().get_can_interface("right_arm")


def test_can_interface_can_be_overridden(can_mock):
    driver = SingleArmDriver("right_arm", can_interface="can0")
    assert driver.can_interface == "can0"


def test_repeating_counter_is_reported_once_then_summarised(caplog):
    # write_other advances once per failed frame, so an interface that is down
    # moves it several times per cycle. Reporting each increment buried the
    # rest of the log under one line per frame.
    now = 100.0
    bus = BusFake()
    monitor = _HealthMonitor(OpenArmFake(bus), "right_arm", "can0", [], [])

    bus.write_other.count = 8
    with caplog.at_level(logging.WARNING, logger="openarm_driver.driver"):
        monitor._log_bus_health(now)
    assert sum("write_other" in r.getMessage() for r in caplog.records) == 1

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="openarm_driver.driver"):
        for _ in range(50):
            now += 0.01
            bus.write_other.count += 8
            monitor._log_bus_health(now)
    assert caplog.records == []

    # Suppressed increments accumulate rather than being lost.
    now += health_module.FAULT_LOG_COOLDOWN_S
    bus.write_other.count += 8
    with caplog.at_level(logging.WARNING, logger="openarm_driver.driver"):
        monitor._log_bus_health(now)
    assert any("+408" in r.getMessage() for r in caplog.records), [
        r.getMessage() for r in caplog.records
    ]
