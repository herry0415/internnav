# InternNav Reproduction Notes

这是我基于官方 [InternNav](https://github.com/InternRobotics/InternNav) 做的复现与部署整理版 README，主要面向：

- `InternVLA-N1 / DualVLN` 环境配置
- `ROS 2 + RealSense` 数据采集与回放
- `scripts/realworld` 真机部署链路理解
- `Unitree Go2 / Go2W / B2` 边缘部署调试

这份文档更偏实践记录，目标是把从环境搭建到模型 warmup 跑通的关键步骤串起来。

## Related Links

- Official repo: https://github.com/InternRobotics/InternNav
- Official docs: https://internrobotics.github.io/user_guide/internnav/tutorials/index.html
- Go2 deployment repo: https://github.com/cmjang/InternNav-deploy
- InternVLA-N1 DualVLN weights: https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN
- DualVLN paper: https://arxiv.org/abs/2512.08186

## Repository Notes

本仓库里和复现相关的几个重点脚本：

- `scripts/realworld/http_internvla_server.py`
  真机侧模型服务端，负责加载 `InternVLAN1AsyncAgent`
- `scripts/realworld/http_internvla_client.py`
  ROS 2 客户端，订阅 RGB / depth / odom，并与服务端通信
- `scripts/realworld/download_internvla_weights.py`
  下载 `InternVLA-N1-DualVLN` 权重的辅助脚本
- `scripts/realworld/debug_real_image_internvla.py`
  离线真实图片调试脚本，支持只传 RGB，depth 可选

## 1. ROS 2 RealSense Workflow

标准的 ROS 2 传感器数据采集与回放流程如下。

### 1.1 启动相机驱动

```bash
cd realsense_ws/
source install/setup.bash
ros2 launch realsense2_camera rs_launch.py enable_pointcloud:=true device_type:=d435
```

### 1.2 检查话题

```bash
ros2 topic list
ros2 topic echo /camera/color/image_raw
```

### 1.3 录制与回放

```bash
mkdir -p bags
cd bags

ros2 bag record /camera/color/image_raw
ros2 bag record /camera/color/image_raw /camera/depth/image_rect_raw

ls
ros2 bag play <your_bag_dir>
```

### 1.4 RViz2 可视化

在另一终端启动：

```bash
rviz2
```

然后订阅：

- RGB topic
- depth topic
- point cloud topic

## 2. Conda Environment

### 2.1 Create env

```bash
conda create -n internnav python=3.10 libxcb=1.14 -y
conda activate internnav
```

### 2.2 Install PyTorch

```bash
pip install --upgrade pip setuptools wheel
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu118
```

### 2.3 Core dependencies

```bash
cd $PROJECT_ROOT

pip install -U pip setuptools wheel ninja psutil packaging setuptools_scm
pip install -r requirements/core_requirements.txt
pip install flask numpy-quaternion
pip install accelerate==1.4.0 diffusers==0.32.2 ftfy==6.3.1 \
  transformers==4.51.0 safetensors einops
pip install flash_attn==2.7.4.post1 --no-build-isolation
```

### 2.4 Check torch / cuda

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## 3. Model Weights

`InternVLA-N1-DualVLN` 主模型权重需要放到：

```bash
$WEIGHTS_ROOT/internnav
```

如果网络能直接访问 Hugging Face：

```bash
python scripts/realworld/download_internvla_weights.py
```

如果服务器网络不稳定，建议：

1. 本地下载权重
2. 再用 `scp` 同步到服务器

例如：

```bash
scp -P <port> -r /local/path/internnav user@server:$WEIGHTS_ROOT/
```

## 4. Extra Checkpoints

除了主模型权重，还需要 `Depth Anything V2` 的附加权重：

```bash
checkpoints/depth_anything_v2_metric_hypersim_vits.pth
```

这个文件会被 `internnav/model/basemodel/internvla_n1/internvla_n1_arch.py` 加载。

如果服务器下不动，建议本地下载后再上传：

```bash
curl -L \
  https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/depth_anything_v2_metric_hypersim_vits.pth \
  -o checkpoints/depth_anything_v2_metric_hypersim_vits.pth
```

## 5. Git Submodules

以下子模块需要初始化：

```bash
cd $PROJECT_ROOT
git submodule update --init internnav/model/basemodel/LongCLIP
git submodule update --init third_party/diffusion-policy
```

否则容易遇到：

```text
ModuleNotFoundError: No module named 'internnav.model.basemodel.LongCLIP.model'
```

## 6. Common Issues During Reproduction

### 6.1 `diffusers` version mismatch

报错：

```text
TypeError: LuminaNextDiT2DModel._set_gradient_checkpointing() got an unexpected keyword argument 'enable'
```

处理：

```bash
pip uninstall -y diffusers
pip install diffusers==0.32.2
```

### 6.2 `pkg_resources` missing

报错：

```text
ModuleNotFoundError: No module named 'pkg_resources'
```

处理：

```bash
/home/ldq/anaconda3/envs/internnav/bin/pip install "setuptools==80.9.0"
```

### 6.3 `test_data/...` directory missing

报错：

```text
FileNotFoundError: test_data/<timestamp>/debug_raw_xxx.jpg
```

原因：

- `reset()` 会创建 `self.save_dir`
- 第一次 warmup 前如果没先 `reset()`，目录不会生成

### 6.4 `depth_camera_filtering` warning

```text
Warning: (No module named 'depth_camera_filtering'), Habitat Evaluation is not loaded in this runtime.
```

这个在不使用 Habitat 的情况下可以先忽略，不是当前真机链的主阻塞项。

## 7. Warmup Success Signal

当你看到类似输出时，说明主模型和推理链已经基本跑通：

```text
Loading checkpoint shards: 100% ... 4/4
output 1  ←←←← cost: 2.285...
```

这里的 `←←←←` 表示模型输出了一串高层动作，含义接近“连续左转”。

注意：如果你使用的是默认 warmup，这一步输入的通常是：

- 一张全黑 RGB 假图
- 一张全 0 depth 假图
- 文本 `"hello"`

所以它的意义是**链路跑通**，不是导航效果验证。

## 8. InternVLA-N1 Dual-System Logic

InternVLA-N1 是典型的双系统结构：

- **System 2**
  - 负责高层理解与决策
  - 输入：当前图像 + 历史图像 + 指令
  - 输出：离散动作，或像素目标 + latent
- **System 1**
  - 负责低层轨迹生成
  - 输入：latent + 当前视觉输入
  - 输出：短轨迹，再转成可执行动作

`partial_async` 模式下：

- `System 2` 低频规划
- `System 1` 高频执行

这也是 `InternVLA-N1` 和普通单模型导航链路的主要区别。

## 9. RGB-Only vs RGB-D

官方 README 里：

- `InternVLA-N1 (Dual System) DualVLN` 标成 `RGB`
- `InternVLA-N1 (Dual System) w/ NavDP*` 标成 `RGB-D`

但当前 `scripts/realworld` 这条实现仍保留了 `depth` 输入，并且在 `System 1` 分支里实际会用到 depth。

所以当前实践建议是：

- 高层测试：可以只传真实 RGB
- 没有真实 depth 时：先补一张全 0 假 depth
- 真机执行验证：最好还是准备真实 depth

## 10. Offline Real Image Test

新增脚本：

```bash
scripts/realworld/debug_real_image_internvla.py
```

用法示例：

```bash
python scripts/realworld/debug_real_image_internvla.py \
  --device cuda:0 \
  --model_path $WEIGHTS_ROOT/internnav \
  --rgb_path /path/to/rgb.jpg \
  --instruction "Go to the chair"
```

如果你有深度图，也可以额外传：

```bash
--depth_path /path/to/depth.png
```

如果不传 `depth_path`，脚本会自动补一张同尺寸的全 0 depth。

输出会是：

- `discrete_action`
- `pixel_goal`
- `trajectory`

之一或组合的 JSON 结果。

## 11. Real-World Deployment Chain

当前真机部署链主要是这条：

```text
RGB / Depth / Odom
-> http_internvla_client.py
-> HTTP request
-> http_internvla_server.py
-> InternVLAN1AsyncAgent
-> action / trajectory
-> controller
-> robot
```

其中：

- `http_internvla_client.py`
  负责 ROS 2 订阅与请求发送
- `http_internvla_server.py`
  负责加载模型与推理

## 12. Unitree Go2 / Go2W / B2 Notes

如果目标平台是 Go2 系列，建议重点确认：

- 相机内参
- 相机分辨率
- depth 话题是否对齐
- odom 是否稳定
- `cmd_vel` 与底盘控制接口是否对应

建议先完成：

1. ROS 2 话题打通
2. `http_internvla_server.py --debug_once` 跑通
3. 再接真实客户端与机器狗

## 13. Suggested Debug Order

推荐的排查顺序：

1. conda 环境创建
2. torch / cuda 检查
3. core requirements 安装
4. submodule 初始化
5. 主模型权重放好
6. Depth Anything 附加权重放好
7. `http_internvla_server.py --debug_once`
8. `debug_real_image_internvla.py` 测真实图片
9. 再接 ROS 2 client 和 Go2

## 14. Acknowledgement

本仓库复现与整理基于以下项目与文档：

- InternNav
- InternVLA-N1 / DualVLN
- InternNav official docs
- InternNav-deploy
- ShanghaiTech related deployment tutorial notes
