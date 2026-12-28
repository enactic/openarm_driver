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

"""Bus and per-axis health monitoring for OpenArm."""

import logging

import openarm_can as oa


# Same logger as driver.py (<package>.driver), so that logging configured
# for the driver covers these reports too.
logger = logging.getLogger(__name__.rpartition(".")[0] + ".driver")

# How long an axis may go without a reply before it is reported as silent.
# Deliberately generous: this only decides when a line is logged, never how the
# arm is driven, so it should not fire on an ordinary single missed frame.
AXIS_STALE_TIMEOUT_S = 0.2

# Shortest gap between two health checks. set_latest_state runs every
# control cycle, and reading the diagnostics costs about as much as the rest
# of that function; at this interval the cost is negligible and the delay is
# still far below AXIS_STALE_TIMEOUT_S, which is what decides when anything
# is reported.
HEALTH_CHECK_INTERVAL_S = 0.02

# Shortest gap between two reports of the same bus counter. Counters that
# advance once per failed frame would otherwise produce a line per frame for
# as long as the fault lasts.
FAULT_LOG_COOLDOWN_S = 5.0

# openarm_can.BusStatus fields that are ErrorCounter (count + seconds_ago()).
# Listed explicitly so a name that disappears upstream shows up as "stops being
# logged" during review rather than as a surprise at runtime.
_BUS_COUNTER_NAMES = (
    "bus_off",
    "error_passive",
    "error_warning",
    "tx_overflow",
    "rx_overflow",
    "ack_error",
    "tx_timeout",
    "restarted",
    "write_net_down",
    "write_no_buffer",
    "write_other",
)


class _IncrementReporter:
    """Reports growth of monotonically increasing counters, keyed by name.

    A counter is reported the first time it moves, and at most once per
    `cooldown_s` after that. Write failures advance once per failed frame, so
    reporting every increment means a line per frame for as long as the fault
    lasts. Suppressed increments are accumulated into the next report rather
    than dropped, so the totals stay honest.
    """

    def __init__(self, cooldown_s: float):
        self._cooldown_s = cooldown_s
        self._reported: dict = {}
        self._reported_at: dict = {}

    def take(self, key, count: int, now: float) -> int | None:
        """Growth since the last report, or None if there is nothing to say."""
        reported = self._reported.get(key, 0)
        if count <= reported:
            return None
        at = self._reported_at.get(key)
        if at is not None and now - at < self._cooldown_s:
            return None
        self._reported[key] = count
        self._reported_at[key] = now
        return count - reported


class _HealthMonitor:
    """Reports bus and per-axis faults that openarm_can detects.

    SingleArmDriver ticks it from set_latest_state() and returns its
    snapshot() from get_health().
    """

    def __init__(
        self,
        openarm: oa.OpenArm,
        arm_side: str,
        can_interface: str,
        collections: list,
        axes: list[tuple[str, int, int]],
    ):
        """Initialize health monitor.

        Args:
            openarm: The openarm_can.OpenArm whose diagnostics are read.
            arm_side: "left_arm" or "right_arm", for the log lines.
            can_interface: SocketCAN interface of `openarm`, for the log lines.
            collections: Motor collections the axes refer to, e.g. the ones
                         `openarm.get_arm()` and `openarm.get_gripper()` return.
            axes: (label, index into `collections`, motor index) of each axis,
                  in qpos order.

        """
        self.openarm = openarm
        self.arm_side = arm_side
        self.can_interface = can_interface
        self._collections = list(collections)
        self._axes = list(axes)
        # The per-axis history below is indexed the same way as _axes.
        self._axis_was_stale = [False] * len(self._axes)
        self._axis_had_error = [False] * len(self._axes)
        # Delivery counts as of the previous report, and when the current run
        # of unanswered commands started. Silence is judged from these rather
        # than from the time of the last reply, so that an axis nothing has
        # asked anything of is not mistaken for one that stopped answering.
        self._axis_last_sent = [0] * len(self._axes)
        self._axis_last_recv = [0] * len(self._axes)
        self._axis_unanswered_since: list[float | None] = [None] * len(self._axes)
        self._bus_counter_log = _IncrementReporter(FAULT_LOG_COOLDOWN_S)
        self._unmatched_log = _IncrementReporter(FAULT_LOG_COOLDOWN_S)
        self._link_was_down = False
        self._checked_at = 0.0

    def snapshot(self) -> tuple[list[str], dict]:
        """Return the current per-axis status and bus state.

        See SingleArmDriver.get_health() for the format.
        """
        motor_status = []
        for idx, (_, ci, i) in enumerate(self._axes):
            if self._axis_was_stale[idx]:
                motor_status.append("SILENT")
                continue
            motor = self._collections[ci].get_motors()[i]
            motor_status.append(oa.motor_error_to_string(motor.get_error_code()))

        bus = self.openarm.get_bus_status()
        bus_state = {"carrier": not self._link_was_down}
        for name in _BUS_COUNTER_NAMES:
            bus_state[name] = getattr(bus, name).count
        return motor_status, bus_state

    # Detection only. These report what openarm_can already knows about the
    # bus and each motor; whether a given fault should stop the arm depends on
    # context this class cannot see, so that decision is left to the caller.
    #
    # Logged on change rather than every call, because this runs from
    # set_latest_state, which a control loop reaches every cycle. A standing
    # fault would otherwise repeat one line hundreds of times a second.

    def check(self, now: float):
        """Log what has changed on the bus and on each axis.

        `now` is a time.monotonic() reading; the bus and every axis are
        judged against it. Does nothing if the previous check was less than
        HEALTH_CHECK_INTERVAL_S ago.
        """
        if now - self._checked_at < HEALTH_CHECK_INTERVAL_S:
            return
        self._checked_at = now
        self._log_bus_health(now)
        self._log_axis_health(now)

    def _log_bus_health(self, now):
        bus = self.openarm.get_bus_status()
        for name in _BUS_COUNTER_NAMES:
            counter = getattr(bus, name)
            delta = self._bus_counter_log.take(name, counter.count, now)
            if delta is not None:
                logger.warning(
                    "%s: bus %s %s +%d (total %d, latest %.2fs ago)",
                    self.arm_side,
                    self.can_interface,
                    name,
                    delta,
                    counter.count,
                    counter.seconds_ago(),
                )

        link_running = self.openarm.is_link_running()
        if not link_running and not self._link_was_down:
            logger.warning(
                "%s: interface %s lost carrier (bus-off with no auto-restart, "
                "or unplugged)",
                self.arm_side,
                self.can_interface,
            )
        elif link_running and self._link_was_down:
            logger.info(
                "%s: interface %s carrier restored",
                self.arm_side,
                self.can_interface,
            )
        self._link_was_down = not link_running

        for can_id, count in self.openarm.get_unmatched_frames().items():
            delta = self._unmatched_log.take(can_id, count, now)
            if delta is not None:
                logger.warning(
                    "%s: unmatched reply on id 0x%02X +%d (a motor's master id, "
                    "RID 7, is likely misconfigured)",
                    self.arm_side,
                    can_id,
                    delta,
                )

    def _log_axis_health(self, now):
        # get_motors() copies and builds the whole list, and is the only
        # by-collection motor accessor openarm_can exposes to Python, so it is
        # called once per collection rather than once per axis.
        motors_per_collection = [c.get_motors() for c in self._collections]
        for idx, (label, ci, i) in enumerate(self._axes):
            collection = self._collections[ci]
            link = collection.get_link_stats(i)

            # An unplugged motor raises no bus error at all: CAN acknowledges
            # a frame if any node hears it, so a missing axis is only visible
            # as replies that stop arriving.
            #
            # Judged on "asked and not answered" rather than on time since the
            # last reply. MotorLinkStats.is_stale() reports an axis with no
            # replies yet as stale, which every axis is for the first cycle,
            # and it cannot tell an axis that went quiet from one this loop
            # stopped addressing.
            sent, recv = link.commands_sent, link.responses
            answered = recv > self._axis_last_recv[idx]
            asked = sent > self._axis_last_sent[idx]
            self._axis_last_sent[idx] = sent
            self._axis_last_recv[idx] = recv

            if answered:
                self._axis_unanswered_since[idx] = None
                if self._axis_was_stale[idx]:
                    logger.info("%s: %s responding again", self.arm_side, label)
                    self._axis_was_stale[idx] = False
            elif asked:
                started = self._axis_unanswered_since[idx]
                if started is None:
                    self._axis_unanswered_since[idx] = now
                elif (
                    not self._axis_was_stale[idx]
                    and now - started > AXIS_STALE_TIMEOUT_S
                ):
                    logger.warning(
                        "%s: %s went silent (no reply for %.2fs, %d/%d commands "
                        "answered overall)",
                        self.arm_side,
                        label,
                        now - started,
                        recv,
                        sent,
                    )
                    self._axis_was_stale[idx] = True
            # Neither asked nor answered: nothing was addressed to this axis
            # since the last report, so there is nothing to conclude.

            motor = motors_per_collection[ci][i]
            has_error = motor.has_error()
            if has_error and not self._axis_had_error[idx]:
                logger.warning(
                    "%s: %s reports %s",
                    self.arm_side,
                    label,
                    oa.motor_error_to_string(motor.get_error_code()),
                )
            elif self._axis_had_error[idx] and not has_error:
                logger.info("%s: %s error cleared", self.arm_side, label)
            self._axis_had_error[idx] = has_error
