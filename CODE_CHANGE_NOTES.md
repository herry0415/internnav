# Code Change Notes

本仓库当前做过的主要代码改动如下。

## 1. `scripts/realworld/http_internvla_server.py`
- 增加 `--plan_step_gap`
- 增加 `--debug_once`
- warmup 的 `agent.step(...)` 补齐了 `intrinsic` 和 `look_down`
- 支持只做本地 warmup/debug，不启动 Flask

## 2. `scripts/realworld/download_internvla_weights.py`
- 下载逻辑简化为固定下载 `InternRobotics/InternVLA-N1-DualVLN`
- 默认下载目录写死为：
  `/Users/herry/Desktop/python_files/project/weights/test`
- 删除了当前不用的额外参数

## 3. `scripts/realworld/debug_real_image_internvla.py`
- 新增离线测试脚本
- 支持直接读取真实 `RGB`
- `depth` 改为可选；不传时自动补全 0 深度图
- 输出 `discrete_action` / `pixel_goal` / `trajectory` 的 JSON 结果

## 4. `.gitignore`
- 补充忽略项：
  - `*.pyo`
  - `*.o`
  - `conda-env/`
  - `datasets/`
  - `runs/`
  - `tensorboard/`
  - `*.pt`

## 5. 说明
- 本说明只记录当前实际保留在仓库里的代码改动
- 运行环境、依赖安装、服务器调试过程不写入此文件
