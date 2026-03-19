import copy
import io
import json
import math
import threading
import time
from collections import deque
from enum import Enum

import numpy as np
import rclpy
import requests
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from PIL import Image as PIL_Image
from sensor_msgs.msg import Image

frame_data = {}
frame_idx = 0
# user-specific
from controllers import Mpc_controller, PID_controller
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from thread_utils import ReadWriteLock


class ControlMode(Enum):
    # 两种控制模式：
    # - PID_Mode：策略返回离散动作时使用
    # - MPC_Mode：策略返回连续轨迹时使用
    PID_Mode = 1
    MPC_Mode = 2


# 全局运行状态
policy_init = True
mpc = None
pid = PID_controller(Kp_trans=2.0, Kd_trans=0.0, Kp_yaw=1.5, Kd_yaw=0.0, max_v=0.6, max_w=0.5)
# HTTP 请求编号。
# 每向服务器发一次推理请求就会自增 1。
# 用途：
# - 标记当前是第几次推理
# - 可用于日志、调试、结果对齐
# 初始化为 -1，所以第一次请求完成后会变成 0。
http_idx = -1
first_running_time = 0.0
# 这两个变量目前在本文件里基本没有真正参与后续逻辑，
# 更像是为调试/扩展预留的状态位。
#
# last_pixel_goal:
# - 原本可以用来记录“上一轮 System 2 输出的像素目标”
# - 便于做可视化、稳定性分析或判断高层目标是否频繁跳变
# - 当前代码里没有被真正更新/消费
# Python 里的 None 可以理解为“当前还没有值 / 空值”。
last_pixel_goal = None
#
# last_s2_step:
# - 原本可以用来记录“上一次调用 System 2 的步数”
# - 便于控制多久重新规划一次
# - 当前文件里也没有真正使用
last_s2_step = -1
manager = None
current_control_mode = ControlMode.MPC_Mode
trajs_in_world = None

desired_v, desired_w = 0.0, 0.0
rgb_depth_rw_lock = ReadWriteLock()
odom_rw_lock = ReadWriteLock()
mpc_rw_lock = ReadWriteLock()


def dual_sys_eval(image_bytes, depth_bytes, front_image_bytes, url='http://127.0.0.1:5801/eval_dual'):
    # 调用远端推理服务：
    # - 上传 RGB / Depth
    # - 接收离散动作或局部轨迹
    # InternNav-deploy README 里要求把这里的 127.0.0.1 改成实际推理服务器 IP。
    global policy_init, http_idx, first_running_time
    data = {"reset": policy_init, "idx": http_idx}
    json_data = json.dumps(data)

    policy_init = False
    files = {
        'image': ('rgb_image', image_bytes, 'image/jpeg'),
        'depth': ('depth_image', depth_bytes, 'image/png'),
    }
    start = time.time()
    response = requests.post(url, files=files, data={'json': json_data}, timeout=100)
    print(f"response {response.text}")
    # 每成功发送一次请求后，请求编号自增。
    # 例如：
    # - 初始 http_idx = -1
    # - 第一次请求返回后变成 0
    # - 第二次请求返回后变成 1
    http_idx += 1
    if http_idx == 0:
        first_running_time = time.time()
    print(f"idx: {http_idx} after http {time.time() - start}")

    return json.loads(response.text)


def control_thread():
    # 控制线程只负责“执行”：
    # - 如果当前是 MPC 模式，就连续跟踪最近一次的参考轨迹
    # - 如果当前是 PID 模式，就朝最近一次的离散动作目标位姿前进
    global desired_v, desired_w
    while True:
        global current_control_mode
        if current_control_mode == ControlMode.MPC_Mode:
            odom_rw_lock.acquire_read()
            odom = manager.odom.copy() if manager.odom else None
            odom_rw_lock.release_read()
            if mpc is not None and manager is not None and odom is not None:
                local_mpc = mpc
                opt_u_controls, opt_x_states = local_mpc.solve(np.array(odom))
                v, w = opt_u_controls[0, 0], opt_u_controls[0, 1]

                desired_v, desired_w = v, w
                # 这里调用的是同一个 move() 接口。
                # 区别不在 move() 本身，而在传进去的 v/w 是谁算出来的：
                # - 当前分支里，v/w 是 MPC 根据“连续轨迹”算出来的
                # - 下面 PID 分支里，v/w 是 PID 根据“局部目标位姿”算出来的
                # 也就是说：
                # 两次调用看起来一样，但控制来源不同。
                manager.move(v, 0.0, w)
        elif current_control_mode == ControlMode.PID_Mode:
            odom_rw_lock.acquire_read()
            odom = manager.odom.copy() if manager.odom else None
            odom_rw_lock.release_read()
            homo_odom = manager.homo_odom.copy() if manager.homo_odom is not None else None
            vel = manager.vel.copy() if manager.vel is not None else None
            homo_goal = manager.homo_goal.copy() if manager.homo_goal is not None else None

            if homo_odom is not None and vel is not None and homo_goal is not None:
                v, w, e_p, e_r = pid.solve(homo_odom, homo_goal, vel)
                if v < 0.0:
                    v = 0.0
                desired_v, desired_w = v, w
                # 这里同样调用同一个 move() 接口，
                # 只是这次的 v/w 来自 PID/PD 控制器，而不是 MPC。
                manager.move(v, 0.0, w)

        time.sleep(0.1)


def planning_thread():
    # 规划线程负责“感知 + 推理 + 更新控制目标”：
    # 1. 取最新 RGB-D
    # 2. 取最接近该图像时间戳的 odom
    # 3. 发给服务器推理
    # 4. 根据返回结果切换到 MPC 或 PID 模式
    global trajs_in_world

    while True: #! 整份代码最核心的部分
        start_time = time.time()
        DESIRED_TIME = 0.3
        time.sleep(0.05)

        if not manager.new_image_arrived:
            time.sleep(0.01)
            continue
        manager.new_image_arrived = False
        rgb_depth_rw_lock.acquire_read()
        # 下面这几个量虽然都和“当前图像”有关，但用途不同：
        #
        # rgb_bytes / depth_bytes:
        # - 是已经编码好的 JPEG / PNG 字节流
        # - 主要用于通过 HTTP 发给远程推理服务器
        #
        # infer_rgb / infer_depth:
        # - 是原始 numpy 图像数组
        # - 主要用于本地调试、日志记录、可视化，或后续本地计算
        #
        # rgb_time:
        # - 是这帧 RGB 图像在 ROS 消息里的时间戳
        # - 主要用来和 odom 做时间对齐，找“最接近这张图像时刻”的机器人位姿
        rgb_bytes = copy.deepcopy(manager.rgb_bytes)
        depth_bytes = copy.deepcopy(manager.depth_bytes)
        infer_rgb = copy.deepcopy(manager.rgb_image)
        infer_depth = copy.deepcopy(manager.depth_image)
        rgb_time = manager.rgb_time
        # 释放图像读锁，表示“我已经把当前图像相关数据拷贝出来了”。
        # 后面别的线程就可以继续安全地更新最新图像。
        rgb_depth_rw_lock.release_read()
        # 开始读取 odom 相关共享数据
        odom_rw_lock.acquire_read()
        min_diff = 1e10
        # 从 odom 队列里找一个和当前图像时间最接近的位姿，尽量减少感知-控制错位
        odom_infer = None
        for odom in manager.odom_queue:
            diff = abs(odom[0] - rgb_time)
            if diff < min_diff:
                min_diff = diff
                odom_infer = copy.deepcopy(odom[1])
        odom_rw_lock.release_read()

        if odom_infer is not None and rgb_bytes is not None and depth_bytes is not None:
            global frame_data
            frame_data[http_idx] = {
                'infer_rgb': copy.deepcopy(infer_rgb),
                'infer_depth': copy.deepcopy(infer_depth),
                'infer_odom': copy.deepcopy(odom_infer),
            }
            if len(frame_data) > 100:
                del frame_data[min(frame_data.keys())]
            response = dual_sys_eval(rgb_bytes, depth_bytes, None)

            global current_control_mode
            traj_len = 0.0
            if 'trajectory' in response:
                # 如果服务器返回的是局部轨迹：
                # - 先把轨迹从机器人局部坐标系变换到世界坐标系
                # - 再交给 MPC 跟踪
                trajectory = response['trajectory']
                trajs_in_world = []
                odom = odom_infer
                traj_len = np.linalg.norm(trajectory[-1][:2])
                print(f"traj len {traj_len}")
                for i, traj in enumerate(trajectory):
                    if i < 3:
                        continue
                    x_, y_, yaw_ = odom[0], odom[1], odom[2]

                    w_T_b = np.array(
                        [
                            [np.cos(yaw_), -np.sin(yaw_), 0, x_],
                            [np.sin(yaw_), np.cos(yaw_), 0, y_],
                            [0.0, 0.0, 1.0, 0],
                            [0.0, 0.0, 0.0, 1.0],
                        ]
                    )
                    w_P = (w_T_b @ (np.array([traj[0], traj[1], 0.0, 1.0])).T)[:2]
                    trajs_in_world.append(w_P)
                trajs_in_world = np.array(trajs_in_world)
                print(f"{time.time()} update traj")

                manager.last_trajs_in_world = trajs_in_world
                mpc_rw_lock.acquire_write()
                global mpc
                if mpc is None:
                    mpc = Mpc_controller(np.array(trajs_in_world))
                else:
                    mpc.update_ref_traj(np.array(trajs_in_world))
                manager.request_cnt += 1
                mpc_rw_lock.release_write()
                current_control_mode = ControlMode.MPC_Mode
            elif 'discrete_action' in response:
                # 如果服务器返回的是离散动作：
                # - 先把动作累积成一个局部目标位姿
                # - 再交给 PID/PD 控制器去靠近这个目标
                actions = response['discrete_action']
                if actions != [5] and actions != [9]:
                    manager.incremental_change_goal(actions)
                    current_control_mode = ControlMode.PID_Mode
        else:
            print(
                f"skip planning. odom_infer: {odom_infer is not None} rgb_bytes: {rgb_bytes is not None} depth_bytes: {depth_bytes is not None}"
            )
            time.sleep(0.1)

        time.sleep(max(0, DESIRED_TIME - (time.time() - start_time)))


class Go2Manager(Node):
    def __init__(self):
        super().__init__('go2_manager')

        # 下视 RGB-D 相机话题
        rgb_down_sub = Subscriber(self, Image, "/camera/camera/color/image_raw")
        depth_down_sub = Subscriber(self, Image, "/camera/camera/aligned_depth_to_color/image_raw")

        # QoSProfile 是 ROS2 里的通信服务质量配置。
        # 这里的含义可以简单理解为：
        # - reliability=BEST_EFFORT:
        #   尽力传输，允许偶尔丢包，优先保证实时性。
        #   图像和 odom 这类高频数据常用这种模式。
        # - history=KEEP_LAST:
        #   只保留最近若干条消息，不追求把所有旧消息都存下来。
        # - depth=10:
        #   最多缓存最近 10 条消息。
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)

        # 用近似时间同步器把 RGB 和 Depth 对齐
        self.syncronizer = ApproximateTimeSynchronizer([rgb_down_sub, depth_down_sub], 1, 0.1)
        self.syncronizer.registerCallback(self.rgb_depth_down_callback)
        # 机器人位姿/速度
        self.odom_sub = self.create_subscription(Odometry, "/odom_bridge", self.odom_callback, qos_profile)

        # 底盘速度命令输出
        self.control_pub = self.create_publisher(Twist, '/cmd_vel_bridge', 5)

        # 运行时缓存
        self.cv_bridge = CvBridge()
        self.rgb_image = None
        self.rgb_bytes = None
        self.depth_image = None
        self.depth_bytes = None
        self.rgb_forward_image = None
        self.rgb_forward_bytes = None
        self.new_image_arrived = False
        self.new_vis_image_arrived = False
        self.rgb_time = 0.0

        self.odom = None
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.request_cnt = 0
        self.odom_cnt = 0
        self.odom_queue = deque(maxlen=50)
        self.odom_timestamp = 0.0

        self.last_s2_step = -1
        self.last_trajs_in_world = None
        self.last_all_trajs_in_world = None
        self.homo_odom = None
        self.homo_goal = None
        self.vel = None

    def rgb_forward_callback(self, rgb_msg):
        # 预留的前视相机回调，目前主流程没有真正用到
        raw_image = self.cv_bridge.imgmsg_to_cv2(rgb_msg, 'rgb8')[:, :, :]
        self.rgb_forward_image = raw_image
        image = PIL_Image.fromarray(self.rgb_forward_image)
        image_bytes = io.BytesIO()
        image.save(image_bytes, format='JPEG')
        image_bytes.seek(0)
        self.rgb_forward_bytes = image_bytes
        self.new_vis_image_arrived = True
        self.new_image_arrived = True

    def rgb_depth_down_callback(self, rgb_msg, depth_msg):
        # 把 ROS2 图像消息转成：
        # - numpy 数组，供本地可视化/调试使用
        # - JPEG/PNG 字节流，供 HTTP 上传推理服务器使用
        raw_image = self.cv_bridge.imgmsg_to_cv2(rgb_msg, 'rgb8')[:, :, :]
        self.rgb_image = raw_image
        image = PIL_Image.fromarray(self.rgb_image)
        image_bytes = io.BytesIO()
        image.save(image_bytes, format='JPEG')
        image_bytes.seek(0)

        raw_depth = self.cv_bridge.imgmsg_to_cv2(depth_msg, '16UC1')
        raw_depth[np.isnan(raw_depth)] = 0
        raw_depth[np.isinf(raw_depth)] = 0
        self.depth_image = raw_depth / 1000.0
        self.depth_image -= 0.0
        self.depth_image[np.where(self.depth_image < 0)] = 0
        depth = (np.clip(self.depth_image * 10000.0, 0, 65535)).astype(np.uint16)
        depth = PIL_Image.fromarray(depth)
        depth_bytes = io.BytesIO()
        depth.save(depth_bytes, format='PNG')
        depth_bytes.seek(0)

        rgb_depth_rw_lock.acquire_write()
        self.rgb_bytes = image_bytes

        self.rgb_time = rgb_msg.header.stamp.sec + rgb_msg.header.stamp.nanosec / 1.0e9
        self.last_rgb_time = self.rgb_time

        self.depth_bytes = depth_bytes
        self.depth_time = depth_msg.header.stamp.sec + depth_msg.header.stamp.nanosec / 1.0e9
        self.last_depth_time = self.depth_time

        rgb_depth_rw_lock.release_write()

        self.new_vis_image_arrived = True
        self.new_image_arrived = True

    def odom_callback(self, msg):
        # 把 ROS2 odometry 转成项目里更方便使用的形式：
        # - [x, y, yaw]
        # - 4x4 齐次位姿矩阵
        # - 当前线速度/角速度
        self.odom_cnt += 1
        odom_rw_lock.acquire_write()
        zz = msg.pose.pose.orientation.z
        ww = msg.pose.pose.orientation.w
        yaw = math.atan2(2 * zz * ww, 1 - 2 * zz * zz)
        self.odom = [msg.pose.pose.position.x, msg.pose.pose.position.y, yaw]
        self.odom_queue.append((time.time(), copy.deepcopy(self.odom)))
        self.odom_timestamp = time.time()
        self.linear_vel = msg.twist.twist.linear.x
        self.angular_vel = msg.twist.twist.angular.z
        odom_rw_lock.release_write()

        R0 = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        self.homo_odom = np.eye(4)
        self.homo_odom[:2, :2] = R0
        self.homo_odom[:2, 3] = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        self.vel = [msg.twist.twist.linear.x, msg.twist.twist.angular.z]

        if self.odom_cnt == 1:
            self.homo_goal = self.homo_odom.copy()

    def incremental_change_goal(self, actions):
        # 把离散动作序列转换成一个短程目标位姿：
        # 1 -> 前进 0.25m
        # 2 -> 左转 15 度
        # 3 -> 右转 15 度
        if self.homo_goal is None:
            raise ValueError("Please initialize homo_goal before change it!")
        homo_goal = self.homo_odom.copy()
        for each_action in actions:
            if each_action == 0:
                pass
            elif each_action == 1:
                yaw = math.atan2(homo_goal[1, 0], homo_goal[0, 0])
                homo_goal[0, 3] += 0.25 * np.cos(yaw)
                homo_goal[1, 3] += 0.25 * np.sin(yaw)
            elif each_action == 2:
                angle = math.radians(15)
                rotation_matrix = np.array(
                    [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
                )
                homo_goal[:3, :3] = np.dot(rotation_matrix, homo_goal[:3, :3])
            elif each_action == 3:
                angle = -math.radians(15.0)
                rotation_matrix = np.array(
                    [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
                )
                homo_goal[:3, :3] = np.dot(rotation_matrix, homo_goal[:3, :3])
        self.homo_goal = homo_goal

    def move(self, vx, vy, vyaw):
        # 最终发给机器人的是标准 ROS2 Twist：
        # - linear.x: 前向速度
        # - angular.z: 偏航角速度
        # 注意：
        # 这个 move() 不区分“轨迹模式”还是“离散动作模式”；
        # 它只是一个统一的底层发命令接口。
        # 真正的区别发生在上层：
        # - MPC 模式先算出一组更平滑的 v/w
        # - PID 模式先算出朝局部目标前进的 v/w
        # 最后都通过同一个 Twist 接口发给机器人。
        request = Twist()
        request.linear.x = vx
        request.linear.y = 0.0
        request.angular.z = vyaw

        self.control_pub.publish(request)


if __name__ == '__main__':
    # Thread(...) 只是“创建线程对象”，这时线程还没有真正开始执行。
    control_thread_instance = threading.Thread(target=control_thread)
    planning_thread_instance = threading.Thread(target=planning_thread)
    # daemon=True 表示把线程设为守护线程：
    # 当主程序退出时，这些线程也会跟着结束，不会单独把进程挂住。
    control_thread_instance.daemon = True
    planning_thread_instance.daemon = True
    # 初始化 ROS2 Python 运行环境。
    rclpy.init()

    try:
        # 创建 ROS2 节点对象。此时会完成话题订阅、发布器创建等初始化操作。
        manager = Go2Manager()

        # start() 才会真正启动线程，让线程开始执行 target 对应的函数。
        control_thread_instance.start()
        planning_thread_instance.start()

        # spin(manager) 会让主线程一直运行 ROS2 事件循环：
        # 有新消息到来时，就调用对应的回调函数。
        rclpy.spin(manager)
    except KeyboardInterrupt:
        # 用户按 Ctrl+C 时，程序会进入这里，随后执行 finally 做清理。
        pass
    finally:
        # 无论是正常退出还是被 Ctrl+C 打断，都会执行这里的资源释放逻辑。
        manager.destroy_node()
        rclpy.shutdown()
