import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image

from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent

# 这是算法服务端：
# - 接收机器人端上传的 RGB / Depth
# - 调用 InternVLA-N1 真机 agent 做推理
# - 返回离散动作或局部轨迹
app = Flask(__name__)
idx = 0
start_time = time.time()
output_dir = ''


@app.route("/eval_dual", methods=['POST'])
def eval_dual():
    global idx, output_dir, start_time
    start_time = time.time()

    # 机器人端通过 multipart/form-data 上传图像和 json 元信息
    image_file = request.files['image']
    depth_file = request.files['depth']
    json_data = request.form['json']
    data = json.loads(json_data)

    # RGB 图像
    image = Image.open(image_file.stream)
    image = image.convert('RGB')
    image = np.asarray(image)

    # 深度图在客户端会先编码为 uint16 PNG，这里再恢复成以米为单位的浮点深度
    depth = Image.open(depth_file.stream)
    depth = depth.convert('I')
    depth = np.asarray(depth)
    depth = depth.astype(np.float32) / 10000.0
    print(f"read http data cost {time.time() - start_time}")

    # 当前真机服务端没有真正使用外部位姿，先用单位阵占位
    camera_pose = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    # TODO: 这里目前是写死指令，后续部署时最好改成从客户端/上层任务接口传入
    instruction = "Turn around and walk out of this office. Turn towards your slight right at the chair. Move forward to the walkway and go near the red bin. You can see an open door on your right side, go inside the open door. Stop at the computer monitor"
    policy_init = data['reset']
    if policy_init:
        start_time = time.time()
        idx = 0
        output_dir = 'output/runs' + datetime.now().strftime('%m-%d-%H%M')
        os.makedirs(output_dir, exist_ok=True)
        print("init reset model!!!")
        agent.reset()

    idx += 1

    look_down = False
    t0 = time.time()
    dual_sys_output = {}

    # 主推理入口：可能返回离散动作，也可能返回一段局部轨迹
    dual_sys_output = agent.step(
        image, depth, camera_pose, instruction, intrinsic=args.camera_intrinsic, look_down=look_down
    )
    #! 如果高层输出“向下看lookdown”，说明信息不足, 则立刻再次推理一次
    if dual_sys_output.output_action is not None and dual_sys_output.output_action == [5]:
        look_down = True
        dual_sys_output = agent.step(
            image, depth, camera_pose, instruction, intrinsic=args.camera_intrinsic, look_down=look_down
        )

    # 返回给机器人端的结果格式：
    # - discrete_action: 离散动作序列
    # - trajectory: 局部连续轨迹
    json_output = {}
    if dual_sys_output.output_action is not None:
        json_output['discrete_action'] = dual_sys_output.output_action
    else:
        json_output['trajectory'] = dual_sys_output.output_trajectory.tolist()
        if dual_sys_output.output_pixel is not None:
            json_output['pixel_goal'] = dual_sys_output.output_pixel

    t1 = time.time()
    generate_time = t1 - t0
    print(f"dual sys step {generate_time}")
    print(f"json_output {json_output}")
    return jsonify(json_output)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--model_path", type=str, default="checkpoints/InternVLA-N1")
    parser.add_argument("--resize_w", type=int, default=384)
    parser.add_argument("--resize_h", type=int, default=384)
    parser.add_argument("--num_history", type=int, default=8)
    # InternVLAN1AsyncAgent 内部会读取这个参数，用于控制隔多少步重新做一次高层规划
    parser.add_argument("--plan_step_gap", type=int, default=1)
    # 只做一次本地 warmup/debug，不启动 Flask 服务
    parser.add_argument("--debug_once", action="store_true")
    args = parser.parse_args()

    #todo 真机相机内参；部署时应替换成你自己的相机标定结果
    args.camera_intrinsic = np.array(
        [[386.5, 0.0, 328.9, 0.0], [0.0, 386.5, 244, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    agent = InternVLAN1AsyncAgent(args)
    # 先做一次空跑，提前完成模型初始化，减少首次真机请求延迟
    agent.step(
        np.zeros((480, 640, 3), dtype=np.uint8),
        np.zeros((480, 640), dtype=np.float32),
        np.eye(4, dtype=np.float32),
        "hello",
        intrinsic=args.camera_intrinsic,
        look_down=False,
    )
    agent.reset()

    if args.debug_once:
        print("debug_once finished, exit without starting flask server.")
        raise SystemExit(0)

    app.run(host='0.0.0.0', port=5801)
