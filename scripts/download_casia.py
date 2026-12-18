"""尝试下载 InsightFace 对齐版 CASIA-WebFace（Google Drive）。

说明：
- 原始 CASIA-WebFace 需学术申请，不能“官方直链一键 wget”。
- 社区常用 InsightFace 整理的 112x112 对齐版本（约数百 MB~数 GB），Google Drive ID：
  1KxNCrXzln0lal3N4JiYl9cFOIhT78y1l
- 国内网络可能失败；失败时请改用百度网盘手动下载，或运行 prepare_demo_data.py。
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.config import CASIA_DIR, CASIA_GDRIVE_ID, CASIA_ZIP_NAME


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(CASIA_DIR))
    parser.add_argument("--file-id", type=str, default=CASIA_GDRIVE_ID)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / CASIA_ZIP_NAME

    print("=" * 60)
    print("CASIA-WebFace 下载说明")
    print("- 不可从官网无认证直接下载完整原始集")
    print("- 本脚本尝试通过 gdown 拉取 InsightFace 对齐镜像")
    print(f"- Google Drive file id: {args.file_id}")
    print("=" * 60)

    try:
        import gdown
    except ImportError:
        print("正在安装 gdown ...")
        import subprocess

        subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown", "-q"])
        import gdown

    url = f"https://drive.google.com/uc?id={args.file_id}"
    print(f"下载到: {zip_path}")
    try:
        gdown.download(url, str(zip_path), quiet=False)
    except Exception as e:
        print("\n[失败] 自动下载不可用：", e)
        print("备选方案：")
        print("1) 浏览器打开 https://drive.google.com/file/d/%s/view" % args.file_id)
        print("2) 下载后放到:", zip_path)
        print("3) 或运行: python scripts/prepare_demo_data.py  先用演示集跑通")
        raise SystemExit(2)

    if not zip_path.exists() or zip_path.stat().st_size < 1024 * 1024:
        print("[失败] 文件过小或不存在，可能被网盘拦截。请手动下载。")
        raise SystemExit(2)

    print("解压中...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out)
    print("完成。数据目录:", out)
    print("若得到 train.rec/train.idx，需再转为 ImageFolder 才可直接用当前 train.py。")
    print("演示训练可先: python scripts/prepare_demo_data.py && python train/train.py --data data/demo")


if __name__ == "__main__":
    main()
