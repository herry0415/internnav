#!/usr/bin/env python

import math
import os
import sys

import casadi as ca
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from scipy.interpolate import interp1d


class Mpc_controller:
    def __init__(self, global_planed_traj, N=20, desired_v=0.3, v_max=0.4, w_max=0.4, ref_gap=4):
        #! 当策略网络返回的是一小段局部轨迹时，使用这个控制器。
        # 它会在每个控制周期求解一个有限时域优化问题，把“轨迹”变成平滑的速度命令 (v, w)。
        #
        # 参考资料：
        # - MPC 介绍：https://www.mathworks.com/help/mpc/gs/what-is-mpc.html
        # - 下面使用的 CasADi Opti 文档：https://web.casadi.org/docs/#opti-stack
        """Initialize the MPC controller.

        Args:
            global_planed_traj (np.ndarray): The global planned trajectory, shape (n, 2).
            N (int): Prediction horizon.
            desired_v (float): Desired linear velocity.
            v_max (float): Maximum linear velocity.
            w_max (float): Maximum angular velocity.
            ref_gap (int): Gap between reference points in the prediction horizon.
        """
        self.N, self.desired_v, self.ref_gap, self.T = N, desired_v, ref_gap, 0.1
        self.ref_traj = self.make_ref_denser(global_planed_traj)
        self.ref_traj_len = N // ref_gap + 1

        # 这里只在初始化时搭一次优化问题。
        # 后续每次 solve() 时只更新：
        # - 当前机器人状态 x0
        # - 从最新规划轨迹中采样得到的参考状态 xs
        opti = ca.Opti()
        opt_controls = opti.variable(N, 2)
        v, w = opt_controls[:, 0], opt_controls[:, 1]

        opt_states = opti.variable(N + 1, 3)
        # x, y, theta = opt_states[:, 0], opt_states[:, 1], opt_states[:, 2]

        # parameters
        opt_x0 = opti.parameter(3)
        opt_xs = opti.parameter(3 * self.ref_traj_len)  # the intermidia state may also be the parameter

        # 单轮车/差速底盘常用的平面运动学模型：
        # x_dot = v * cos(theta), y_dot = v * sin(theta), theta_dot = w
        # 这里用它来描述机器人底盘的路径跟踪行为。
        f = lambda x_, u_: ca.vertcat(*[u_[0] * ca.cos(x_[2]), u_[0] * ca.sin(x_[2]), u_[1]])  # noqa

        # 初始状态约束：预测轨迹必须从机器人当前位姿开始。
        opti.subject_to(opt_states[0, :] == opt_x0.T)
        for i in range(N):
            x_next = opt_states[i, :] + f(opt_states[i, :], opt_controls[i, :]).T * self.T
            opti.subject_to(opt_states[i + 1, :] == x_next)

        # 目标函数：
        # - 用 R 惩罚控制量过大
        # - 每隔 ref_gap 个时刻，用 Q 惩罚和参考路径的偏差
        #
        # 直观理解：
        # 一方面希望尽量贴着规划轨迹走，
        # 另一方面又不希望速度和转向指令过于激进。
        Q = np.diag([10.0, 10.0, 0.0])
        R = np.diag([0.05, 0.2])
        obj = 0
        for i in range(N):
            obj = obj + ca.mtimes([opt_controls[i, :], R, opt_controls[i, :].T])
            if i % ref_gap == 0:
                nn = i // ref_gap
                obj = obj + ca.mtimes(
                    [
                        (opt_states[i, :] - opt_xs[nn * 3 : nn * 3 + 3].T),
                        Q,
                        (opt_states[i, :] - opt_xs[nn * 3 : nn * 3 + 3].T).T,
                    ]
                )

        opti.minimize(obj)

        # 控制量硬约束。
        # 这里的上限最好和 Go2 真机能稳定跟踪的速度范围保持一致。
        opti.subject_to(opti.bounded(0, v, v_max))
        opti.subject_to(opti.bounded(-w_max, w, w_max))

        opts_setting = {
            'ipopt.max_iter': 100,
            'ipopt.print_level': 0,
            'print_time': 0,
            'ipopt.acceptable_tol': 1e-8,
            'ipopt.acceptable_obj_change_tol': 1e-6,
        }
        opti.solver('ipopt', opts_setting)
        # opts_setting = { 'qpsol':'osqp','hessian_approximation':'limited-memory','max_iter':200,'convexify_strategy':'regularize','beta':0.5,'c1':1e-4,'tol_du':1e-3,'tol_pr':1e-6}
        # opti.solver('sqpmethod',opts_setting)

        self.opti = opti
        self.opt_xs = opt_xs
        self.opt_x0 = opt_x0
        self.opt_controls = opt_controls
        self.opt_states = opt_states
        self.last_opt_x_states = None
        self.last_opt_u_controls = None

    def make_ref_denser(self, ref_traj, ratio=50):
        # 模型返回的轨迹点可能比较稀疏。
        # 如果直接拿稀疏点做 MPC 跟踪，控制会比较跳。
        # 所以这里先把参考轨迹插值加密。
        x_orig = np.arange(len(ref_traj))
        new_x = np.linspace(0, len(ref_traj) - 1, num=len(ref_traj) * ratio)

        interp_func_x = interp1d(x_orig, ref_traj[:, 0], kind='linear')
        interp_func_y = interp1d(x_orig, ref_traj[:, 1], kind='linear')

        uniform_x = interp_func_x(new_x)
        uniform_y = interp_func_y(new_x)
        ref_traj = np.stack((uniform_x, uniform_y), axis=1)

        return ref_traj

    def update_ref_traj(self, global_planed_traj):
        self.ref_traj = self.make_ref_denser(global_planed_traj)
        self.ref_traj_len = self.N // self.ref_gap + 1

    def solve(self, x0):
        # x0 是当前机器人在世界坐标系下的状态 [x, y, yaw]。
        # 返回的 opt_u_controls[0] 才是这个控制周期真正发送给机器人的控制量；
        # 下一个周期会重新求解一次。
        # 这就是 MPC 的“滚动时域 / receding horizon”思想。
        ref_traj = self.find_reference_traj(x0, self.ref_traj)
        # fake a yaw angle
        ref_traj = np.concatenate((ref_traj, np.zeros((ref_traj.shape[0], 1))), axis=1).reshape(-1, 1)

        self.opti.set_value(self.opt_xs, ref_traj.reshape(-1, 1))
        u0 = np.zeros((self.N, 2)) if self.last_opt_u_controls is None else self.last_opt_u_controls
        x00 = np.zeros((self.N + 1, 3)) if self.last_opt_x_states is None else self.last_opt_x_states

        self.opti.set_value(self.opt_x0, x0)
        self.opti.set_initial(self.opt_controls, u0)
        self.opti.set_initial(self.opt_states, x00)

        sol = self.opti.solve()

        self.last_opt_u_controls = sol.value(self.opt_controls)
        self.last_opt_x_states = sol.value(self.opt_states)

        return self.last_opt_u_controls, self.last_opt_x_states

    def reset(self):
        self.last_opt_x_states = None
        self.last_opt_u_controls = None

    def find_reference_traj(self, x0, global_planed_traj):
        # 不直接用整条全局轨迹做优化，而是只截取机器人前方一小段参考轨迹。
        # 这样优化问题更局部，也更符合“当前只需要跟踪眼前这段路”的需求。
        ref_traj_pts = []
        # find the nearest point in global_planed_traj
        nearest_idx = np.argmin(np.linalg.norm(global_planed_traj - x0[:2].reshape((1, 2)), axis=1))
        desire_arc_length = self.desired_v * self.ref_gap * self.T
        cum_dist = np.cumsum(np.linalg.norm(np.diff(global_planed_traj, axis=0), axis=1))

        # select the reference points from the nearest point to the end of global_planed_traj
        for i in range(nearest_idx, len(global_planed_traj) - 1):
            if cum_dist[i] - cum_dist[nearest_idx] >= desire_arc_length * len(ref_traj_pts):
                ref_traj_pts.append(global_planed_traj[i, :])
                if len(ref_traj_pts) == self.ref_traj_len:
                    break
        # if the target is reached before the reference trajectory is complete, add the last point of global_planed_traj
        while len(ref_traj_pts) < self.ref_traj_len:
            ref_traj_pts.append(global_planed_traj[-1, :])
        return np.array(ref_traj_pts)


class PID_controller:
    def __init__(self, Kp_trans=1.0, Kd_trans=0.1, Kp_yaw=1.0, Kd_yaw=1.0, max_v=1.0, max_w=1.2):
        # 当策略网络返回的是离散动作，而不是连续轨迹时，使用这个控制器。
        # 客户端会先把“前进 / 左转 / 右转”这类动作转换成一个短程目标位姿，
        # 再由这个控制器驱动机器人朝目标位姿靠近。
        #
        # 参考资料：
        # - PID 介绍：https://www.mathworks.com/discovery/pid-control.html
        # - ROS2 Twist 消息说明：https://docs.ros.org/en/ros2_packages/jazzy/api/geometry_msgs/msg/Twist.html
        """Initialize the PID controller.

        Args:
            Kp_trans (float): Proportional gain for translational error.
            Kd_trans (float): Derivative gain for translational error.
            Kp_yaw (float): Proportional gain for yaw error.
            Kd_yaw (float): Derivative gain for yaw error.
            max_v (float): Maximum linear velocity.
            max_w (float): Maximum angular velocity.
        """
        self.Kp_trans = Kp_trans
        self.Kd_trans = Kd_trans
        self.Kp_yaw = Kp_yaw
        self.Kd_yaw = Kd_yaw
        self.max_v = max_v
        self.max_w = max_w

    def solve(self, odom, target, vel=np.zeros(2)):
        # 这个控制器主要根据两类误差工作：
        # - 平移误差：目标在机器人前向方向上还有多远
        # - 偏航误差：机器人还需要再转多少角度
        translation_error, yaw_error = self.calculate_errors(odom, target)
        v, w = self.pd_step(translation_error, yaw_error, vel[0], vel[1])
        return v, w, translation_error, yaw_error

    def pd_step(self, translation_error, yaw_error, linear_vel, angular_vel):
        # 严格来说，这里更像 PD，而不是完整 PID：
        # output = Kp * error - Kd * measured_velocity
        # 当前实现里没有累积积分项。
        #
        # 下面的限幅在真机上很重要，用来避免速度指令过猛。
        translation_error = max(-1.0, min(1.0, translation_error))
        yaw_error = max(-1.0, min(1.0, yaw_error))

        linear_velocity = self.Kp_trans * translation_error - self.Kd_trans * linear_vel
        angular_velocity = self.Kp_yaw * yaw_error - self.Kd_yaw * angular_vel

        linear_velocity = max(-self.max_v, min(self.max_v, linear_velocity))
        angular_velocity = max(-self.max_w, min(self.max_w, angular_velocity))

        return linear_velocity, angular_velocity

    def calculate_errors(self, odom, target):
        # odom 和 target 都是 4x4 齐次变换矩阵。
        # 这里把它们转成：
        # - 机器人自身前向坐标系下的平移误差
        # - 归一化到 [-pi, pi] 的偏航角误差
        #
        # 为什么使用“前向方向误差”而不是直接用全局 dx, dy？
        # 因为下游发送给机器人的是底盘速度命令 (vx, wz)，
        # 不是直接设置世界坐标位置。
        # 所以这里更关心两个问题：
        # “我还需要向前走多少？”
        # “我还需要转多少？”

        dx = target[0, 3] - odom[0, 3]
        dy = target[1, 3] - odom[1, 3]

        odom_yaw = math.atan2(odom[1, 0], odom[0, 0])
        target_yaw = math.atan2(target[1, 0], target[0, 0])

        translation_error = dx * np.cos(odom_yaw) + dy * np.sin(odom_yaw)

        yaw_error = target_yaw - odom_yaw
        yaw_error = (yaw_error + math.pi) % (2 * math.pi) - math.pi

        return translation_error, yaw_error
