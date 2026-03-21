<div align="center">

# InternNav Reproduction & Deployment Notes

**InternVLA-N1 / DualVLN / ROS 2 / Go2 deployment notes**

[Official Repo](https://github.com/InternRobotics/InternNav) ·
[Official Docs](https://internrobotics.github.io/user_guide/internnav/tutorials/index.html) ·
[Go2 Deploy Repo](https://github.com/cmjang/InternNav-deploy) ·
[DualVLN Weights](https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN) ·
[DualVLN Paper](https://arxiv.org/abs/2512.08186)

</div>

这是我基于官方 **InternNav / InternVLA-N1** 做的复现与部署整理版 README，主要面向：

- **InternVLA-N1 / DualVLN 环境配置**
- **模型权重与附加 checkpoint 准备**
- **`scripts/realworld` 真机部署链路理解**
- **Unitree Go2 / Go2W / B2 边缘部署调试**



## Current Status

- **Environment build**: done
- **DualVLN main weights**: done
- **LongCLIP / diffusion-policy submodules**: done
- **`http_internvla_server.py --debug_once` warmup**: done
- **Offline real image test**: todo
- **Go2 end-to-end deployment**: todo

## Quick Start

如果你只是想快速复现到 **warmup 跑通**，可以先按这 4 步：

1. **创建 conda 环境并安装 PyTorch**
2. **安装 `requirements/core_requirements.txt` 与 `InternVLA-N1` 关键依赖**
3. **准备主模型权重 + `Depth Anything V2` 附加权重**
4. **运行 `http_internvla_server.py --debug_once`**

对应最小命令：

```bash
conda create -n internnav python=3.10 libxcb=1.14 -y
conda activate internnav

pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu118

cd $PROJECT_ROOT
pip install -r requirements/core_requirements.txt
pip install flask numpy-quaternion
pip install accelerate==1.4.0 diffusers==0.32.2 ftfy==6.3.1 \
  transformers==4.51.0 safetensors einops
pip install flash_attn==2.7.4.post1 --no-build-isolation
```

## Related Links

- **Official repo**: https://github.com/InternRobotics/InternNav
- **Official docs**: https://internrobotics.github.io/user_guide/internnav/tutorials/index.html
- **Go2 deployment repo**: https://github.com/cmjang/InternNav-deploy
- **DualVLN weights**: https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN
- **DualVLN paper**: https://arxiv.org/abs/2512.08186

## Repository Focus

本仓库里和复现最相关的几个文件：

- `scripts/realworld/http_internvla_server.py`
  - 真机侧模型服务端
- `scripts/realworld/http_internvla_client.py`
  - ROS 2 客户端，负责 RGB / depth / odom 订阅与 HTTP 请求发送
- `scripts/realworld/download_internvla_weights.py`
  - 下载 `InternVLA-N1-DualVLN` 权重
- `scripts/realworld/debug_real_image_internvla.py`
  - 离线真实图片调试脚本

## InternVLA-N1 Dual-System Logic

**InternVLA-N1** 的核心不是两个完全独立的模型顺序调用，而是一个**双系统链路**：

- **System 2**
  - 负责**高层理解与决策**
  - 输入：**当前图像 + 历史图像 + 指令**
  - 输出：
    - **离散动作序列**
    - 或 **像素目标 + latent**

- **System 1**
  - 负责**低层轨迹生成与执行**
  - 输入：**latent + 当前视觉输入**
  - 输出：**短轨迹**，再转成可执行动作

### 关键理解

- **System 2 是“高层规划器”**
- **System 1 是“低层执行器”**
- 两者之间最重要的桥梁不是文本，而是 **latent**

### 运行时大致流程

1. `Evaluator / Client` 把观测交给 agent
2. agent 决定当前是否需要跑 **System 2**
3. **System 2** 输出：
   - 离散动作，直接执行
   - 或 `pixel_goal + latent`
4. 如果输出 `latent`，进入 **System 1**
5. **System 1** 用 `latent` 生成短轨迹，再离散化为动作

### partial_async 的含义

`partial_async` 是这套工程实现里最关键的调度方式：

- **System 2 低频规划**
- **System 1 高频执行**

直观理解：

- `System 2` 先给一个中短期意图
- `System 1` 连续执行若干步
- 达到阈值后，再重新触发一次 `System 2`

这也是 `InternVLA-N1` 和很多普通单模型导航方法最大的区别之一。

## Suggested Debug Order

建议按下面的顺序往前推进，这样最不容易卡死在细枝末节上：

1. **创建 conda 环境**
2. **安装 PyTorch / CUDA**
3. **安装 core requirements**
4. **安装 InternVLA-N1 关键依赖**
5. **初始化 git submodule**
6. **准备主模型权重**
7. **准备 `Depth Anything V2` 附加权重**
8. **先跑 `http_internvla_server.py --debug_once`**
9. **看到 warmup 成功输出后，再接真实客户端**
10. **最后再接 Go2 / Go2W / B2 真机链路**

### Warmup 跑通的标志

当看到类似输出时，说明主模型和推理链路已经基本跑通：

```text
Loading checkpoint shards: 100% ... 4/4
output 1  ←←←← cost: 2.285...
```

这里的 `←←←←` 表示模型生成了一串高层动作，含义接近“连续左转”。

注意：如果你跑的是默认 warmup，这一步通常输入的是：

- 一张**全黑 RGB 假图**
- 一张**全 0 depth 假图**
- 文本 `"hello"`

所以它的意义是：**模型推理链已经打通**，不代表导航效果本身已经验证完成。

## Conda Environment

### 1. Create env

```bash
conda create -n internnav python=3.10 libxcb=1.14 -y
conda activate internnav
```

### 2. Install PyTorch

```bash
pip install --upgrade pip setuptools wheel
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu118
```

### 3. Core dependencies

```bash
cd $PROJECT_ROOT

pip install -U pip setuptools wheel ninja psutil packaging setuptools_scm
pip install -r requirements/core_requirements.txt
pip install flask numpy-quaternion
pip install accelerate==1.4.0 diffusers==0.32.2 ftfy==6.3.1 \
  transformers==4.51.0 safetensors einops
pip install flash_attn==2.7.4.post1 --no-build-isolation
```

### 4. Check torch / cuda

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## Model Weights

主模型权重建议放到：

```bash
$WEIGHTS_ROOT/internnav
```

如果网络可以直接访问 Hugging Face：

```bash
python scripts/realworld/download_internvla_weights.py
```

如果服务器网络不稳定，建议：

1. **本地下载**
2. **再用 `scp` 传到服务器**

示例：

```bash
scp -P <port> -r /local/path/internnav user@server:$WEIGHTS_ROOT/
```

## Extra Checkpoints

除了主模型权重，还需要这个附加文件：

```bash
checkpoints/depth_anything_v2_metric_hypersim_vits.pth
```

它会被：

- `internnav/model/basemodel/internvla_n1/internvla_n1_arch.py`

在初始化 `Depth Anything V2` 时加载。

如果服务器下不动，建议本地下载再上传：

```bash
curl -L \
  https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/depth_anything_v2_metric_hypersim_vits.pth \
  -o checkpoints/depth_anything_v2_metric_hypersim_vits.pth
```

## Git Submodules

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

## Common Issues

### 1. `diffusers` version mismatch

报错：

```text
TypeError: LuminaNextDiT2DModel._set_gradient_checkpointing() got an unexpected keyword argument 'enable'
```

处理：

```bash
pip uninstall -y diffusers
pip install diffusers==0.32.2
```

### 2. `pkg_resources` missing

报错：

```text
ModuleNotFoundError: No module named 'pkg_resources'
```

处理：

```bash
/home/ldq/anaconda3/envs/internnav/bin/pip install "setuptools==80.9.0"
```

### 3. `test_data/...` directory missing

报错：

```text
FileNotFoundError: test_data/<timestamp>/debug_raw_xxx.jpg
```

原因：

- `reset()` 会创建 `self.save_dir`
- 第一次 warmup 前如果没先 `reset()`，目录不会生成

### 4. `depth_camera_filtering` warning

```text
Warning: (No module named 'depth_camera_filtering'), Habitat Evaluation is not loaded in this runtime.
```

如果当前不使用 Habitat，这条 warning 可以先忽略。

## Real-World Deployment Chain

当前真机部署链主流程如下：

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

- **`http_internvla_client.py`**
  - 负责 ROS 2 订阅与请求发送
- **`http_internvla_server.py`**
  - 负责模型加载与推理

## ROS 2 RealSense Workflow

这部分放在后面，主要作为**真机数据采集与回放**的标准操作记录。

### 1. Launch RealSense

```bash
cd realsense_ws/
source install/setup.bash
ros2 launch realsense2_camera rs_launch.py enable_pointcloud:=true device_type:=d435
```

### 2. Check topics

```bash
ros2 topic list
ros2 topic echo /camera/color/image_raw
```

### 3. Record and replay

```bash
mkdir -p bags
cd bags

ros2 bag record /camera/color/image_raw
ros2 bag record /camera/color/image_raw /camera/depth/image_rect_raw

ls
ros2 bag play <your_bag_dir>
```

### 4. Visualize in RViz2

```bash
rviz2
```

订阅并显示：

- RGB topic
- depth topic
- point cloud topic

## Offline Real Image Test

**TODO**

当前仓库里已经增加了离线图片调试脚本：

```bash
scripts/realworld/debug_real_image_internvla.py
```

后续可继续补：

- 真实 RGB 单图测试流程
- depth 可选输入的测试流程
- 输出结果保存与批量测试说明

## Unitree Go2 / Go2W / B2 Notes

如果目标平台是 Go2 系列，建议重点确认：

- **相机内参**
- **相机分辨率**
- **depth 话题是否对齐**
- **odom 是否稳定**
- **`cmd_vel` 与底盘控制接口是否匹配**

建议按以下顺序推进：

1. **ROS 2 话题打通**
2. **`http_internvla_server.py --debug_once` 跑通**
3. **真实图片离线测试**
4. **再接真实客户端**
5. **最后接机器狗**

## Acknowledgement

本仓库复现与整理基于以下项目与文档：

- InternNav
- InternVLA-N1 / DualVLN
- InternNav official docs
- InternNav-deploy
- ShanghaiTech related deployment tutorial notes
