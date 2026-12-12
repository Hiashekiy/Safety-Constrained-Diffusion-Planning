#!/usr/bin/env python3
"""MPCC velocity command generator: replaces traj_server plus the velocity relay.

Consumes the Gauge path and its convex corridor and produces the velocity and yaw
rate the flight controller needs, at 10 Hz, with the corridor enforced as a hard
constraint inside the horizon (see mpcc_hpipm). HPIPM solves each QP in about
4 ms, so the loop stays well inside the control period.

Altitude is not a decision variable: z velocity is zero and PX4 holds cruise_height.

    rosrun graduation_robocup mpcc_node.py iris 0
"""

from __future__ import annotations

import json
import sys

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import PositionTarget
from nav_msgs.msg import Path
from std_msgs.msg import String

from mpcc_core import ArcLengthPath, MpccConfig
from mpcc_hpipm import Corridor, HpipmMpccController


class MpccNode:
    def __init__(self) -> None:
        self.vehicle_type = sys.argv[1] if len(sys.argv) > 1 else rospy.get_param("~vehicle_type", "iris")
        self.vehicle_id = sys.argv[2] if len(sys.argv) > 2 else rospy.get_param("~vehicle_id", "0")
        self.ns = self.vehicle_type + "_" + self.vehicle_id

        self.cruise_height = float(rospy.get_param("~cruise_height", 5.0))
        # uniform inward offset on every corridor facet, metres
        self.constraint_margin = float(rospy.get_param("~constraint_margin", 0.10))
        # first order lag of the real velocity loop; measure it with a step input and
        # only then enable the inversion, over estimating it causes overshoot
        self.lag_tau = float(rospy.get_param("~lag_tau", 0.0))
        # slew limit on the commanded velocity, m/s^2; 0 borrows accel_max
        command_rate = float(rospy.get_param("~command_rate_max", 0.0))
        self.command_rate_max = command_rate if command_rate > 0.0 else None
        self.rate_hz = float(rospy.get_param("~rate", 10.0))
        self.frame = rospy.get_param("~coordinate_frame", "local_ned")
        # defaults are the smooth preset validated on the planner output: the cost
        # prices jerk, and tracking is deliberately looser than the corridor allows
        self.config = MpccConfig(
            horizon=int(rospy.get_param("~horizon", 30)),
            lag_tau=float(rospy.get_param("~lag_tau", 0.0)),
            command_rate_max=self.command_rate_max,
            dt=1.0 / float(rospy.get_param("~rate", 10.0)),
            speed_max=float(rospy.get_param("~speed_max", 3.0)),
            accel_max=float(rospy.get_param("~accel_max", 6.0)),
            jerk_max=float(rospy.get_param("~jerk_max", 20.0)),
            cruise_speed=float(rospy.get_param("~cruise_speed", 2.0)),
            weight_contour=float(rospy.get_param("~weight_contour", 1.0)),
            weight_lag=float(rospy.get_param("~weight_lag", 8.0)),
            weight_speed=float(rospy.get_param("~weight_speed", 0.3)),
            weight_progress=float(rospy.get_param("~weight_progress", 0.1)),
            weight_margin=float(rospy.get_param("~weight_margin", 1.0)),
            margin_soft_m=float(rospy.get_param("~margin_soft_m", 0.55)),
            terminal_scale=float(rospy.get_param("~terminal_scale", 10.0)),
            curvature_window_m=float(rospy.get_param("~curvature_window_m", 0.30)),
            curvature_accel_fraction=float(rospy.get_param("~curvature_accel_fraction", 0.7)),
            weight_accel=float(rospy.get_param("~weight_accel", 0.5)),
            weight_jerk=float(rospy.get_param("~weight_jerk", 0.2)),
            reference_blend=float(rospy.get_param("~reference_blend", 1.0)),
        )

        self.controller = None
        self.corridor = None
        self.progress = 0.0
        self.pose = None
        self.velocity = np.zeros(2)
        self.yaw = 0.0

        rospy.Subscriber(rospy.get_param("~path", "/" + self.ns + "/gauge/path"),
                         Path, self.path_callback, queue_size=1)
        rospy.Subscriber(rospy.get_param("~corridor", "/" + self.ns + "/gauge/corridor"),
                         String, self.corridor_callback, queue_size=1)
        rospy.Subscriber(rospy.get_param("~pose", "/" + self.ns + "/mavros/local_position/pose"),
                         PoseStamped, self.pose_callback, queue_size=1)
        rospy.Subscriber(rospy.get_param("~vel", "/" + self.ns + "/mavros/local_position/velocity_local"),
                         TwistStamped, self.velocity_callback, queue_size=1)
        self.setpoint_pub = rospy.Publisher(rospy.get_param("~setpoint",
                                                            "/" + self.ns + "/mavros/setpoint_raw/local"),
                                            PositionTarget, queue_size=1)
        self.debug_pub = rospy.Publisher(rospy.get_param("~debug", "/" + self.ns + "/gauge/mpcc_debug"),
                                         String, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / self.rate_hz), self.timer_callback)
        rospy.loginfo("mpcc ready: %.0f Hz, horizon %d, cruise %.1f m/s, height %.1f m",
                      self.rate_hz, self.config.horizon, self.config.cruise_speed,
                      self.cruise_height)

    # -- inputs ---------------------------------------------------------------
    def corridor_callback(self, msg: String) -> None:
        try:
            self.corridor = Corridor.from_json(json.loads(msg.data))
            self.corridor.margin_m = self.constraint_margin
        except Exception as exc:
            rospy.logwarn("mpcc: corridor rejected: %s", exc)
            self.corridor = None
        if self.controller is not None:
            self.controller.set_corridor(self.corridor)

    def path_callback(self, msg: Path) -> None:
        points = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses],
                          dtype=np.float64)
        if len(points) < 2:
            rospy.logwarn("mpcc: path with %d points ignored", len(points))
            return
        path = ArcLengthPath(points, sample_ds=0.5)
        # progress belongs to one path, so it is re-derived on the new one instead of
        # being carried across; the whole path is searched because a replanned path does
        # not always start at the vehicle
        if self.pose is not None:
            position = np.array([self.pose.pose.position.x, self.pose.pose.position.y])
            self.progress = float(path.project(position, 0.0, window_m=path.length)[0])
        else:
            self.progress = 0.0

        previous = self.controller
        # a corridor built for another plan is not reused: set_corridor would rescale its
        # arc length to fit, which warps an obsolete constraint into a plausible looking
        # one. Until the matching corridor arrives the new path is tracked without it.
        carried_corridor = self.corridor
        if (carried_corridor is not None
                and abs(float(carried_corridor.arc_length[-1]) - path.length) > 0.5):
            carried_corridor = None
            rospy.loginfo("mpcc: old corridor dropped, %.1f m vs %.1f m path",
                          float(self.corridor.arc_length[-1]), path.length)
        self.controller = HpipmMpccController(path, self.config, carried_corridor)
        # the warm start belongs to the old path's stage stations, so it is dropped and
        # the solve is cold; what has to survive is the state the command is built from
        if previous is not None:
            self.controller.adopt_state(previous, float(np.linalg.norm(self.velocity)))
        rospy.loginfo("mpcc: new path %d points, %.1f m, from s=%.2f, corridor %s",
                      len(points), path.length, self.progress,
                      "yes" if self.corridor is not None else "no")

    def pose_callback(self, msg: PoseStamped) -> None:
        self.pose = msg
        q = msg.pose.orientation
        self.yaw = float(np.arctan2(2.0 * (q.w * q.z + q.x * q.y),
                                    1.0 - 2.0 * (q.y * q.y + q.z * q.z)))

    def velocity_callback(self, msg: TwistStamped) -> None:
        self.velocity = np.array([msg.twist.linear.x, msg.twist.linear.y])

    # -- control --------------------------------------------------------------
    def timer_callback(self, _event) -> None:
        if self.controller is None or self.pose is None:
            return
        position = np.array([self.pose.pose.position.x, self.pose.pose.position.y])
        command = self.controller.step(position, self.velocity, self.progress, self.yaw)
        self.progress = command["s"]

        target = PositionTarget()
        target.header.stamp = rospy.Time.now()
        target.header.frame_id = "world"
        target.coordinate_frame = (PositionTarget.FRAME_LOCAL_NED if self.frame == "local_ned"
                                   else PositionTarget.FRAME_LOCAL_ENU)
        # velocity only: no position, no acceleration feedforward, yaw left to yaw_rate
        target.type_mask = (PositionTarget.IGNORE_PX | PositionTarget.IGNORE_PY
                            | PositionTarget.IGNORE_PZ | PositionTarget.IGNORE_AFX
                            | PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ
                            | PositionTarget.IGNORE_YAW)
        target.velocity.x = float(command["velocity"][0])
        target.velocity.y = float(command["velocity"][1])
        target.velocity.z = 0.0
        target.yaw_rate = float(command["yaw_rate"])
        self.setpoint_pub.publish(target)
        self.debug_pub.publish(String(data=json.dumps({
            "s": round(float(command["s"]), 2),
            "speed": round(float(command["speed"]), 2),
            "contour_error": round(float(command["contour_error"]), 3),
            "path_remaining": round(float(command["path_remaining"]), 2),
            "hpipm_status": int(command["hpipm_status"]),
            "corridor_active": bool(command["corridor_active"]),
            "corridor_relax_m": round(float(command["corridor_relax_m"]), 3),
            "prediction_violation": round(float(command["prediction_violation"]), 6),
        })))


def main() -> int:
    rospy.init_node("mpcc_node", anonymous=False)
    MpccNode()
    rospy.spin()
    return 0


if __name__ == "__main__":
    sys.exit(main())
