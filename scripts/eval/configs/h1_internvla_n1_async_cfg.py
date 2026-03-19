# from scripts.eval.configs.agent import *
from internnav.configs.agent import AgentCfg
from internnav.configs.evaluator import (
    EnvCfg,
    EvalCfg,
    EvalDatasetCfg,
    SceneCfg,
    TaskCfg,
)

eval_cfg = EvalCfg(
    agent=AgentCfg(
        server_port=8023,
        model_name='internvla_n1',
        ckpt_path='',
        model_settings={
            'env_num': 1,  # 并行环境数；真机或单实例推理一般设为 1
            'sim_num': 1,  # 并行仿真实例数；这里主要是占位配置，真机通常保持 1
            'model_path': "/Users/herry/Desktop/python_files/project/weights/internnav",  # 模型权重目录
            'camera_intrinsic': [[585.0, 0.0, 320.0], [0.0, 585.0, 240.0], [0.0, 0.0, 1.0]],  # 相机内参矩阵
            'width': 640,  # 输入图像原始宽度
            'height': 480,  # 输入图像原始高度
            'hfov': 79,  # 相机水平视场角，单位为度
            'resize_w': 384,  # 输入大模型前的图像缩放宽度
            'resize_h': 384,  # 输入大模型前的图像缩放高度
            'max_new_tokens': 1024,  # System 2 单次生成的最大 token 数
            'num_frames': 32,  # 时序/视频分支预留帧数配置
            'num_history': 8,  # 提供给 System 2 的历史观测帧数
            'num_future_steps': 4,  # 希望低层执行的短期未来步数
            'device': 'cuda:0',  # 推理设备
            'predict_step_nums': 32,  # System 1 轨迹生成时的预测长度
            'continuous_traj': True,  # True: 输出连续轨迹；False: 更偏离散动作
            'infer_mode': 'partial_async',  # 双系统推理模式：sync 或 partial_async；通常 partial_async 更快
            # debug
            'vis_debug': True,  # 是否保存调试可视化结果
            'vis_debug_path': './logs/test_n1/vis_debug',  # 调试可视化输出目录
        },
    ),
    env=EnvCfg(
        env_type='internutopia',
        env_settings={
            'use_fabric': False,  # Please set use_fabric=False due to the render delay;
            'headless': True,
        },
    ),
    task=TaskCfg(
        task_name='test_n1',
        task_settings={
            'env_num': 1,
            'use_distributed': False,  # If the others setting in task_settings, please set use_distributed = False.
            'proc_num': 1,
            'max_step': 1000,  # If use flash mode，default 1000; descrete mode, set 50000
        },
        scene=SceneCfg(
            scene_type='mp3d',
            scene_data_dir='data/scene_data/mp3d_pe',
        ),
        robot_name='h1',
        robot_flash=True,  # If robot_flash is True, the mode is flash (set world_pose directly); else you choose physical mode.
        flash_collision=False,  # If flash_collision is True, the robot will stop when collision detected.
        robot_usd_path='data/Embodiments/vln-pe/h1/h1_internvla.usd',
        camera_resolution=[640, 480],  # (W,H)
        camera_prim_path='torso_link/h1_1_25_down_30',
        one_step_stand_still=True,  # For dual-system, please keep this param True.
    ),
    dataset=EvalDatasetCfg(
        dataset_type="mp3d",
        dataset_settings={
            'base_data_dir': 'data/vln_pe/raw_data/r2r',
            'split_data_types': ['val_unseen'],  # 'val_seen'
            'filter_stairs': True,  # For iros challenge, this is False; For results in the paper, this is True.
            # 'selected_scans': ['zsNo4HB9uLZ'],
            # 'selected_scans': ['8194nk5LbLH', 'pLe4wQe7qrG'],
        },
    ),
    eval_type='vln_distributed',
    eval_settings={
        'save_to_json': True,
        'vis_output': True,
        'use_agent_server': False,  # If use_agent_server=True, please start the agent server first.
    },
)
