import os
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = "InternRobotics/InternVLA-N1-DualVLN"
DEFAULT_LOCAL_DIR = Path("/Users/herry/Desktop/python_files/project/weights/test")


def main():
    DEFAULT_LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    # 若你服务器网络一般，可以打开更稳定的断点续传体验
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    print(f"开始下载模型仓库: {REPO_ID}")
    print(f"保存目录: {DEFAULT_LOCAL_DIR}")

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="model",
        local_dir=str(DEFAULT_LOCAL_DIR),
    )

    print("下载完成。")
    print(f"你现在可以把 --model_path 指向: {DEFAULT_LOCAL_DIR}")


if __name__ == "__main__":
    main()
