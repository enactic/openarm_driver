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

"""Driver for OpenArm."""

import logging
import time
from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike
import openarm_can as oa

from .config import Config, get_default_config
from .base_safety import Checker, CompositeChecker
from .health import _HealthMonitor
from .safety import (
    JointPosChecker,
    JointDeltaPosChecker,
    JointVelocityChecker,
)


logger = logging.getLogger(__name__)

MAX_COMMAND_DT_S = 0.04
SAFETY_STOP_WARNING_INTERVAL_S = 2.0


def _create_default_checker(arm_side: str, config: Config) -> CompositeChecker:
    """Create basic checker with joint limits."""
    joint_limits = config.get_joint_limits(arm_side)
    delta_limits = config.get_joint_delta_position_limits()
    checkers = [
        JointPosChecker(joint_limits),
        JointDeltaPosChecker(delta_limits),
    ]
    velocity_limits = config.get_joint_velocity_limits()
    if velocity_limits is not None:
        checkers.append(JointVelocityChecker(velocity_limits))
    return CompositeChecker(checkers)


class SingleArmDriver:
    """Driver for single arm."""

    def __init__(
        self,
        arm_side: str,
        config: Config | None = None,
        kps: ArrayLike | None = None,
        kds: ArrayLike | None = None,
        safety_checker: Checker | None = None,
        can_interface: str | None = None,
    ):
        """Initialize single arm driver.

        Args:
            arm_side: "left_arm" or "right_arm".
            config: Driver configuration. Uses default if None.
            kps: Proportional gains. Uses config defaults if None.
            kds: Derivative gains. Uses config defaults if None.
            safety_checker: Safety checker to use. If None, creates a basic
                           checker with joint limits.
            can_interface: SocketCAN interface to use, overriding the config.
                           Interface names are a property of the machine
                           rather than of the arm, so a host that renames
                           them can point at one without editing the config.

        """
        self.config = config if config is not None else get_default_config()
        self.arm_side = arm_side
        self.can_interface = (
            self.config.get_can_interface(self.arm_side)
            if can_interface is None
            else can_interface
        )
        self.openarm = oa.OpenArm(self.can_interface, True)
        self.latest_state = None
        self.started = False
        self._safety_stop_reason: str | None = None
        self._last_safety_warning_time_s: float | None = None

        # Load joint offsets from config
        self.joint_offsets = self.config.get_joint_offsets(self.arm_side)

        # Load motor configuration from config
        motor_type_strs = self.config.get_motor_types()
        motor_types = [getattr(oa.MotorType, mt) for mt in motor_type_strs]
        send_ids = self.config.get_send_ids()
        recv_ids = self.config.get_recv_ids()
        self.gripper_posforce = self.config.get_gripper_posforce()
        self.gripper_posforce_limits = self.config.get_gripper_posforce_limits()

        # Initialize motors
        if self.gripper_posforce:
            self.num_mit_motors = 7
            self.openarm.init_arm_motors(motor_types[:-1], send_ids[:-1], recv_ids[:-1])
            self.openarm.init_gripper_motor(
                motor_types[-1], send_ids[-1], recv_ids[-1], oa.ControlMode.POS_FORCE
            )
        else:
            self.num_mit_motors = 8
            self.openarm.init_arm_motors(motor_types, send_ids, recv_ids)

        self.openarm.set_callback_mode_all(oa.CallbackMode.STATE)

        # Use provided gains or defaults from config
        self.kps = self.config.get_default_kps() if kps is None else np.array(kps)
        self.kds = self.config.get_default_kds() if kds is None else np.array(kds)

        # If no checker is provided, use the default safety checks.
        self.safety_checker = (
            _create_default_checker(arm_side, self.config)
            if safety_checker is None
            else safety_checker
        )

        # get_arm()/get_gripper() return references to the same underlying
        # collections for the life of self.openarm, so these are resolved
        # once. Axes carry an index into health_collections rather than the
        # collection itself, so that the motor list of each can be fetched
        # once per cycle instead of once per axis.
        health_collections = [self.openarm.get_arm()]
        health_axes = [(f"arm[{i}]", 0, i) for i in range(self.num_mit_motors)]
        if self.gripper_posforce:
            health_collections.append(self.openarm.get_gripper())
            health_axes.append(("gripper", 1, 0))
        self._health_monitor = _HealthMonitor(
            self.openarm,
            self.arm_side,
            self.can_interface,
            health_collections,
            health_axes,
        )

        # iterate until commutation is stable
        for _ in range(20):
            time.sleep(0.01)
            self.last_command = self.fetch_position(refresh=True)
        # Monotonic time drives rate limits; wall time correlates external events.
        self.last_command_time_s = time.monotonic()
        self.last_command_dispatch_timestamp_ns: int | None = None

    @property
    def safety_stop_reason(self) -> str | None:
        """Return the safety-stop reason, or None when no stop is latched."""
        return self._safety_stop_reason

    def start(self) -> bool:
        """Start the arm and report whether its startup trajectory completed."""
        self.started = False
        self._safety_stop_reason = None
        self._last_safety_warning_time_s = None
        self.openarm.set_callback_mode_all(oa.CallbackMode.STATE)
        self.openarm.enable_all()
        self.set_latest_state(timeout_us=500)
        self.openarm.refresh_all()
        self.set_latest_state(timeout_us=500)
        self.last_command = self.latest_state["qpos"].copy()
        self.last_command_time_s = time.monotonic()
        # Do not expose command metadata from a previous enable session.
        self.last_command_dispatch_timestamp_ns = None
        # Accept legacy None-returning hooks while retaining any latched failure.
        if self._on_start() is False or self._safety_stop_reason is not None:
            if self._safety_stop_reason is None:
                self._safety_stop_reason = "Start trajectory was interrupted"
            logger.warning(
                "%s: startup incomplete: %s; position commands blocked until stop/start",
                self.arm_side,
                self._safety_stop_reason,
            )
            return False
        self.started = True
        return True

    def stop(self, *, run_trajectory: bool = True):
        """Disable the arm, optionally running its configured stop trajectory."""
        try:
            if run_trajectory and self._safety_stop_reason is None:
                if self._on_stop() is False or self._safety_stop_reason is not None:
                    logger.warning(
                        "%s: stop trajectory interrupted; disabling motors",
                        self.arm_side,
                    )
            elif self._safety_stop_reason is not None:
                logger.warning(
                    "%s: skipping stop trajectory after safety stop: %s; disabling motors",
                    self.arm_side,
                    self._safety_stop_reason,
                )
        finally:
            self.openarm.disable_all()
            self.started = False
        self.set_latest_state(timeout_us=1000)
        time.sleep(1)

    def get_health(self) -> tuple[list[str], dict]:
        """Return the current per-axis status and bus state.

        For callers outside this class (e.g. a dora node publishing it
        alongside qpos) that want the current picture rather than a log line.
        Axis silence is read from the same tracking `_HealthMonitor.check()`
        already maintains rather than recomputed here, so this never
        disagrees with what was just logged -- and a caller does not need to
        know about openarm_can's API to get it, only this method's.

        Returns:
            (motor_status, bus): `motor_status` has one entry per axis, in
            qpos order (joints, then gripper) -- the motor's own status name,
            or "SILENT" if it has stopped answering. `bus` has `carrier`
            (bool) plus a count for each fault class in
            `health._BUS_COUNTER_NAMES`.

        """
        return self._health_monitor.snapshot()

    def set_latest_state(self, timeout_us=300):
        """Update the state."""
        self.openarm.recv_all(timeout_us)
        self._health_monitor.check(time.monotonic())
        motor_values = (
            (
                m.get_position(),
                m.get_velocity(),
                m.get_torque(),
                m.get_state_tmos(),
                m.get_state_trotor(),
            )
            for m in self._iter_motors()
        )
        qpos, qvel, qtau, tmos, trotor = zip(*motor_values)
        self.latest_state = {
            "qpos": np.array(qpos, dtype=float) - self.joint_offsets,
            "qvel": np.array(qvel, dtype=float),
            "qtorque": np.array(qtau, dtype=float),
            "tmos": np.array(tmos, dtype=int),
            "trotor": np.array(trotor, dtype=int),
        }

    def fetch_state(self, refresh=True) -> dict[str, np.ndarray]:
        """Fetch the state."""
        if refresh:
            self.openarm.refresh_all()
        # TODO: maybe ?
        self.set_latest_state(timeout_us=300)
        return self.latest_state

    def fetch_position(self, refresh=True) -> np.ndarray:
        """Fetch the position."""
        return self.fetch_state(refresh=refresh)["qpos"]

    def fetch_velocity(self, refresh=True) -> np.ndarray:
        """Fetch the velocity."""
        return self.fetch_state(refresh=refresh)["qvel"]

    def fetch_torque(self, refresh=True) -> np.ndarray:
        """Fetch the torque."""
        return self.fetch_state(refresh=refresh)["qtorque"]

    def fetch_mos_temperature(self, refresh=True) -> np.ndarray:
        """Fetch the MOS temperature for each motor."""
        return self.fetch_state(refresh=refresh)["tmos"]

    def fetch_rotor_temperature(self, refresh=True) -> np.ndarray:
        """Fetch the rotor temperature for each motor."""
        return self.fetch_state(refresh=refresh)["trotor"]

    def send_position(self, position: ArrayLike) -> bool:
        """Dispatch a checked position target and report whether it was sent."""
        command_time_s = time.monotonic()
        if self._safety_stop_reason is not None:
            self._warn_safety_stop(command_time_s)
            return False

        elapsed_s = max(command_time_s - self.last_command_time_s, 0.0)
        dt_s = min(elapsed_s, MAX_COMMAND_DT_S)
        checked_result = self.safety_checker.check(
            position,
            driver=self,
            dt_s=dt_s,
        )
        if not checked_result.is_safe:
            if checked_result.force_stop:
                self._safety_stop_reason = checked_result.message
                self._warn_safety_stop(command_time_s)
                return False
            if checked_result.fixed_joint_positions is not None:
                position = checked_result.fixed_joint_positions

        target_pos = np.array(position, dtype=float)
        mit_params = [
            oa.MITParam(
                self.kps[i],
                self.kds[i],
                target_pos[i] + self.joint_offsets[i],
                0,
                0,
            )
            for i in range(self.num_mit_motors)
        ]
        dispatch_timestamp_ns = time.time_ns()
        self.openarm.get_arm().mit_control_all(mit_params)
        if self.gripper_posforce:
            # TODO: Now We should multiply 10 to convert Nm to pu?
            self.openarm.get_gripper().set_position(
                target_pos[-1] + self.joint_offsets[-1],
                speed_rad_s=self.gripper_posforce_limits[0],
                torque_pu=self.gripper_posforce_limits[1] / 4.5,
            )

        self.last_command = target_pos
        self.last_command_time_s = command_time_s
        self.last_command_dispatch_timestamp_ns = dispatch_timestamp_ns
        self.set_latest_state(timeout_us=300)
        return True

    def _warn_safety_stop(self, command_time_s: float):
        last_warning = self._last_safety_warning_time_s
        if (
            last_warning is None
            or command_time_s - last_warning >= SAFETY_STOP_WARNING_INTERVAL_S
        ):
            logger.warning(
                "Safety stop: %s; ignoring position commands until stop/start",
                self._safety_stop_reason,
            )
            self._last_safety_warning_time_s = command_time_s

    def smooth_move(
        self,
        position: ArrayLike,
        hz: float,
        duration: float,
    ) -> bool:
        """Send an interpolated trajectory, returning False on safety rejection."""
        num_steps = int(hz * duration)
        if num_steps <= 0:
            raise ValueError(
                f"smooth_move step calc error: hz {hz}, duration: {duration}"
            )
        for smoothed_position in self._interpolate(
            np.array([np.array(self.last_command), np.array(position)]),
            num_steps=num_steps,
        ):
            if self.send_position(smoothed_position) is False:
                return False
            time.sleep(1.0 / hz)
        return True

    def move_to_start_position(self) -> bool:
        """Send the configured start moves, stopping on safety rejection."""
        start_config = self.config.get_start_config()
        if start_config["moves"]:
            for move in start_config["moves"]:
                completed = self.smooth_move(
                    move["position"][self.arm_side],
                    hz=move["hz"],
                    duration=move["duration"],
                )
                if completed is False:
                    return False
        return True

    def move_to_stop_position(self) -> bool:
        """Send the configured stop moves, stopping on safety rejection."""
        end_config = self.config.get_stop_config()
        if end_config["moves"]:
            for move in end_config["moves"]:
                completed = self.smooth_move(
                    move["position"][self.arm_side],
                    hz=move["hz"],
                    duration=move["duration"],
                )
                if completed is False:
                    return False
        return True

    def _interpolate(
        self, positions: np.ndarray, num_steps: int
    ) -> Iterator[np.ndarray]:
        for a0, a1 in zip(positions[:-1], positions[1:]):
            yield from np.linspace(a0, a1, num_steps)

    def _iter_motors(self) -> Iterator:
        yield from self.openarm.get_arm().get_motors()
        if self.gripper_posforce:
            yield self.openarm.get_gripper().get_motors()[0]

    def _on_start(self):
        return self.move_to_start_position()

    def _on_stop(self):
        return self.move_to_stop_position()
