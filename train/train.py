"""ECA-ResNet18 + ArcFace 在 CASIA/本地人脸目录上微调。"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, random_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.config import (
    CASIA_DIR,
    CASIA_WEBFACE_DIR,
    CHECKPOINT_DIR,
    DEMO_DIR,
    LFW_DIR,
    TRAIN,
)
from dataset.face_folder import FaceFolderDataset, FaceSamplesView, build_transform
from models.arcface import ArcMarginProduct
from models.eca_resnet import build_model


def resolve_data_root(explicit: str = "") -> Path:
    if explicit:
        return Path(explicit)
    for cand in (
        CASIA_WEBFACE_DIR,
        CASIA_DIR / "images",
        CASIA_DIR,
        LFW_DIR,
        DEMO_DIR,
    ):
        if not cand.exists():
            continue
        subdirs = [p for p in cand.iterdir() if p.is_dir()]
        if not subdirs:
            continue
        if list(cand.glob("*.rec")) and not any(
            any(f.suffix.lower() in {".jpg", ".jpeg", ".png"} for f in p.glob("*") if f.is_file())
            for p in subdirs[:5]
        ):
            continue
        return cand
    raise FileNotFoundError(
        "未找到可用数据集。请放入 CASIA-WebFace / lfw_funneled，或运行 prepare_demo_data"
    )


def build_optimizer(model, args):
    wd = TRAIN.get("weight_decay", 5e-4)
    if args.optim == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=TRAIN.get("momentum", 0.9),
            weight_decay=wd,
            nesterov=True,
        )
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=wd)


def build_scheduler(optim, args, start_epoch: int):
    """按全局 epoch 编号做 warmup + cosine；续训时快进到 start_epoch。"""
    warmup = max(0, int(args.warmup_epochs))
    total = max(1, int(args.epochs))

    def lr_lambda(epoch_idx: int):
        # epoch_idx: 已完成的 epoch 数（step 之后），训练第 1 个 epoch 前为 -1→0
        if epoch_idx < 0:
            epoch_idx = 0
        if warmup > 0 and epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        progress = (epoch_idx - warmup) / float(max(1, total - warmup))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    for group in optim.param_groups:
        group.setdefault("initial_lr", group["lr"])
    # start_epoch=1 时 last_epoch=-1；续训则对齐到上一轮
    last_epoch = -1 if start_epoch <= 1 else start_epoch - 1
    return torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda, last_epoch=last_epoch)


def build_payload(model, optim, sched, num_classes, classes, epoch, val_acc, best_acc, best_loss, subset, meta):
    return {
        "model": model.state_dict(),
        "optimizer": optim.state_dict(),
        "scheduler": sched.state_dict(),
        "num_classes": num_classes,
        "classes": classes,
        "epoch": epoch,
        "val_acc": val_acc,
        "best_acc": best_acc,
        "best_loss": best_loss,
        "subset": subset,
        **meta,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    parser.add_argument("--batch-size", type=int, default=TRAIN["batch_size"])
    parser.add_argument("--lr", type=float, default=TRAIN["lr"])
    parser.add_argument("--workers", type=int, default=TRAIN.get("num_workers", 0))
    parser.add_argument("--min-images", type=int, default=TRAIN.get("min_images", 5))
    parser.add_argument("--max-classes", type=int, default=TRAIN.get("max_classes", 1000))
    parser.add_argument("--max-images", type=int, default=TRAIN.get("max_images", 30000))
    parser.add_argument("--seed", type=int, default=TRAIN.get("seed", 42))
    parser.add_argument("--head", type=str, default=TRAIN.get("head", "arcface"), choices=["arcface", "linear"])
    parser.add_argument("--arcface-s", type=float, default=TRAIN.get("arcface_s", 30.0))
    parser.add_argument("--arcface-m", type=float, default=TRAIN.get("arcface_m", 0.50))
    parser.add_argument("--optim", type=str, default=TRAIN.get("optim", "sgd"), choices=["sgd", "adamw"])
    parser.add_argument("--warmup-epochs", type=int, default=TRAIN.get("warmup_epochs", 3))
    parser.add_argument("--label-smoothing", type=float, default=TRAIN.get("label_smoothing", 0.1))
    parser.add_argument("--grad-clip", type=float, default=TRAIN.get("grad_clip", 5.0))
    parser.add_argument("--amp", action="store_true", default=TRAIN.get("amp", True))
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--tag", type=str, default=TRAIN.get("tag", ""), help="权重文件名标签，如 2000")
    parser.add_argument("--fresh-optim", action="store_true", default=True, help="续训时重置优化器（换 SGD 时必需）")
    parser.add_argument("--keep-optim", action="store_true", help="续训时保留旧优化器状态")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--resume",
        type=str,
        nargs="?",
        const="auto",
        default="",
        help="断点续训：不传路径则用带 tag 的 last / eca_resnet18_last.pth",
    )
    args = parser.parse_args()
    if args.no_amp:
        args.amp = False
    if args.keep_optim:
        args.fresh_optim = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = resolve_data_root(args.data)
    print(f"Device: {device}")
    print(f"Data: {data_root}")
    print(
        f"Head: {args.head} s={args.arcface_s} m={args.arcface_m} | "
        f"optim={args.optim} lr={args.lr} amp={args.amp} smooth={args.label_smoothing}"
    )

    subset = {
        "min_images": args.min_images,
        "max_classes": args.max_classes,
        "max_images": args.max_images,
        "seed": args.seed,
        "data_root": str(data_root),
    }
    meta = {
        "head": args.head,
        "arcface_s": args.arcface_s,
        "arcface_m": args.arcface_m,
        "optim": args.optim,
    }

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.tag.strip()
    if tag:
        best_path = CHECKPOINT_DIR / f"eca_resnet18_{tag}_best.pth"
        last_path = CHECKPOINT_DIR / f"eca_resnet18_{tag}_last.pth"
    else:
        best_path = CHECKPOINT_DIR / "eca_resnet18_best.pth"
        last_path = CHECKPOINT_DIR / "eca_resnet18_last.pth"

    resume_path = None
    ckpt = None
    if args.resume:
        if args.resume == "auto":
            resume_path = last_path if last_path.exists() else CHECKPOINT_DIR / "eca_resnet18_last.pth"
        else:
            resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"续训权重不存在: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu")
        old_sub = ckpt.get("subset") or {}
        if old_sub:
            print(f"Resume subset from ckpt: {old_sub}")
            args.min_images = int(old_sub.get("min_images", args.min_images))
            args.max_classes = int(old_sub.get("max_classes", args.max_classes))
            args.max_images = int(old_sub.get("max_images", args.max_images))
            args.seed = int(old_sub.get("seed", args.seed))
            subset = {
                "min_images": args.min_images,
                "max_classes": args.max_classes,
                "max_images": args.max_images,
                "seed": args.seed,
                "data_root": str(data_root),
            }
        if ckpt.get("head"):
            args.head = ckpt["head"]
            meta["head"] = args.head
        if "arcface_s" in ckpt:
            args.arcface_s = float(ckpt["arcface_s"])
            meta["arcface_s"] = args.arcface_s
        if "arcface_m" in ckpt:
            args.arcface_m = float(ckpt["arcface_m"])
            meta["arcface_m"] = args.arcface_m

    # 索引阶段不需要增强；样本视图再分别挂 train/val transform
    full = FaceFolderDataset(
        data_root,
        transform=build_transform(False),
        min_images=args.min_images,
        max_classes=args.max_classes,
        max_images=args.max_images,
        seed=args.seed,
    )
    print(
        f"classes={len(full.classes)} images={len(full)} "
        f"min_images={args.min_images} max_classes={args.max_classes} max_images={args.max_images}"
    )
    n_val = max(1, int(len(full) * 0.1))
    n_train = len(full) - n_val
    train_subset, val_subset = random_split(
        full, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed)
    )
    train_set = FaceSamplesView(full, train_subset.indices, build_transform(True))
    val_set = FaceSamplesView(full, val_subset.indices, build_transform(False))
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    num_classes = len(full.classes)
    start_epoch = 1
    best_acc = -1.0
    best_loss = float("inf")
    model_kwargs = dict(
        num_classes=num_classes,
        head=args.head,
        arcface_s=args.arcface_s,
        arcface_m=args.arcface_m,
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=max(0.0, float(args.label_smoothing)))
    use_amp = bool(args.amp) and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    if ckpt is not None:
        ckpt_head = ckpt.get("head", "linear")
        if ckpt_head != args.head:
            raise RuntimeError(
                f"续训 head 不一致: ckpt={ckpt_head} 当前={args.head}。请去掉 --resume 重新开训。"
            )
        ckpt_classes = int(ckpt.get("num_classes", -1))
        if ckpt_classes != num_classes:
            raise RuntimeError(
                f"续训类别数不一致: ckpt={ckpt_classes} dataset={num_classes}。"
                f"请去掉 --resume 重新开训。"
            )
        if ckpt.get("classes") and list(ckpt["classes"]) != list(full.classes):
            raise RuntimeError("续训类别列表不一致，请用相同 subset 参数或去掉 --resume 重训。")
        model = build_model(pretrained=False, **model_kwargs)
        model.load_state_dict(ckpt["model"])
        model.to(device)
        optim = build_optimizer(model, args)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_acc = float(ckpt.get("best_acc", ckpt.get("val_acc", -1.0)))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        if (not args.fresh_optim) and "optimizer" in ckpt:
            try:
                optim.load_state_dict(ckpt["optimizer"])
                print("Loaded optimizer state from ckpt")
            except Exception as e:
                print(f"Optimizer state mismatch, fresh optim: {e}")
                optim = build_optimizer(model, args)
        else:
            print("Using fresh optimizer (recommended when switching AdamW->SGD)")
        sched = build_scheduler(optim, args, start_epoch)
        print(f"Resume from {resume_path} epoch={start_epoch}/{args.epochs} best_acc={best_acc:.4f}")
        if start_epoch > args.epochs:
            print("已达到目标 epoch，无需继续训练")
            return
    else:
        model = build_model(pretrained=not args.no_pretrained, **model_kwargs)
        model.to(device)
        optim = build_optimizer(model, args)
        sched = build_scheduler(optim, args, start_epoch=1)

    use_arc = args.head == "arcface"
    print(f"train_batches={len(train_loader)} val_batches={len(val_loader)} tag={tag or '-'}", flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        t0 = time.time()
        for step, (images, labels) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                feat, logits = model(images, labels=labels if use_arc else None, return_feat=True)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            if args.grad_clip and args.grad_clip > 0:
                scaler.unscale_(optim)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optim)
            scaler.update()

            loss_sum += float(loss.item()) * labels.size(0)
            # 用同一 feat 做无 margin 余弦准确率，避免 ArcFace 训练 logits 虚低
            with torch.no_grad():
                if isinstance(model.classifier, ArcMarginProduct):
                    pred = model.classifier(feat.float(), None).argmax(1)
                else:
                    pred = logits.argmax(1)
                correct += int((pred == labels).sum().item())
            total += labels.size(0)
            if step % 20 == 0 or step == len(train_loader):
                lr_now = optim.param_groups[0]["lr"]
                print(
                    f"Epoch [{epoch}] Iter [{step}/{len(train_loader)}] "
                    f"loss={loss_sum/max(total,1):.4f} acc={correct/max(total,1):.4f} lr={lr_now:.6f}",
                    flush=True,
                )
        train_loss = loss_sum / max(total, 1)
        train_acc = correct / max(total, 1)

        model.eval()
        v_total, v_correct, v_loss = 0, 0, 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with autocast(enabled=use_amp):
                    feat, logits = model(images, labels=None, return_feat=True)
                    loss = criterion(logits, labels)
                v_loss += float(loss.item()) * labels.size(0)
                v_correct += int((logits.argmax(1) == labels).sum().item())
                v_total += labels.size(0)
        val_loss = v_loss / max(v_total, 1)
        val_acc = v_correct / max(v_total, 1)
        sched.step()

        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f} "
            f"time={time.time()-t0:.1f}s"
        )

        # 欠拟合阶段 val_loss 比闭集 acc 更稳；两者任一刷新都存 best
        improved = val_loss < best_loss - 1e-4 or val_acc >= best_acc
        if val_loss < best_loss:
            best_loss = val_loss
        payload = build_payload(
            model,
            optim,
            sched,
            num_classes,
            full.classes,
            epoch,
            val_acc,
            best_acc,
            best_loss,
            subset,
            meta,
        )
        if improved:
            if val_acc >= best_acc:
                best_acc = val_acc
            payload["best_acc"] = best_acc
            payload["best_loss"] = best_loss
            torch.save(payload, best_path)
            print(f"  [*] best -> {best_path} (acc={best_acc:.4f} loss={best_loss:.4f})")
        torch.save(payload, last_path)

    print("训练完成", best_path, f"best_acc={best_acc:.4f} best_loss={best_loss:.4f}")


if __name__ == "__main__":
    main()
