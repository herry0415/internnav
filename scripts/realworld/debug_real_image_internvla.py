import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent


def load_rgb(rgb_path: str) -> np.ndarray:
    image = Image.open(rgb_path).convert("RGB")
    return np.asarray(image)


def load_depth(depth_path: str) -> np.ndarray:
    path = Path(depth_path)
    if path.suffix.lower() == ".npy":
        depth = np.load(path).astype(np.float32)
        return depth

    depth = Image.open(path).convert("I")
    depth = np.asarray(depth).astype(np.float32)
    return depth / 10000.0


def build_zero_depth_like(rgb: np.ndarray) -> np.ndarray:
    return np.zeros(rgb.shape[:2], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--model_path", type=str, default="checkpoints/InternVLA-N1")
    parser.add_argument("--resize_w", type=int, default=384)
    parser.add_argument("--resize_h", type=int, default=384)
    parser.add_argument("--num_history", type=int, default=8)
    parser.add_argument("--plan_step_gap", type=int, default=1)
    parser.add_argument("--rgb_path", type=str, required=True)
    parser.add_argument("--depth_path", type=str, default=None)
    parser.add_argument("--instruction", type=str, required=True)
    parser.add_argument("--skip_warmup", action="store_true")
    args = parser.parse_args()

    args.camera_intrinsic = np.array(
        [[386.5, 0.0, 328.9, 0.0], [0.0, 386.5, 244, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )

    rgb = load_rgb(args.rgb_path)
    depth = load_depth(args.depth_path) if args.depth_path else build_zero_depth_like(rgb)
    pose = np.eye(4, dtype=np.float32)

    agent = InternVLAN1AsyncAgent(args)
    agent.reset()

    if not args.skip_warmup:
        agent.step(
            np.zeros((480, 640, 3), dtype=np.uint8),
            np.zeros((480, 640), dtype=np.float32),
            np.eye(4, dtype=np.float32),
            "hello",
            intrinsic=args.camera_intrinsic,
            look_down=False,
        )
        agent.reset()

    output = agent.step(
        rgb,
        depth,
        pose,
        args.instruction,
        intrinsic=args.camera_intrinsic,
        look_down=False,
    )

    result = {}
    if output.output_action is not None:
        result["discrete_action"] = output.output_action
    if output.output_pixel is not None:
        result["pixel_goal"] = output.output_pixel
    if output.output_trajectory is not None:
        result["trajectory"] = output.output_trajectory.tolist()
    if not args.depth_path:
        result["depth_mode"] = "zero_depth_fallback"

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
