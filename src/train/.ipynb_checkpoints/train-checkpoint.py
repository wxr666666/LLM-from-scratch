import argparse
import json
import os
import random
import time
from dataclasses import asdict

import numpy as np
import torch
import yaml

from src.model.transformer import TransformerConfig, TransformerLM
from src.train.checkpoint import load_checkpoint, save_checkpoint
from src.train.dataset import PackedTokenDataset, read_bin_meta
from src.train.eval import evaluate
from src.train.optimizer import build_optimizer
from src.train.scheduler import build_cosine_scheduler


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device_str: str) -> torch.device:
    if device_str == "cuda" and not torch.cuda.is_available():
        print("[Warn] CUDA not available, falling back to CPU")
        return torch.device("cpu")
    return torch.device(device_str)


def get_amp_dtype(precision: str):
    precision = precision.lower()
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(*paths: str):
    for p in paths:
        os.makedirs(p, exist_ok=True)


def append_log(log_path: str, payload: dict):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def train(config: dict, resume: str | None = None):
    seed = int(config["seed"])
    set_seed(seed)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    paths = config["paths"]
    train_cfg = config["train"]
    model_cfg = TransformerConfig(**config["model"])

    ensure_dirs(paths["checkpoint_dir"], paths["log_dir"])
    device = get_device(train_cfg.get("device", "cuda"))
    amp_dtype = get_amp_dtype(train_cfg.get("precision", "bf16"))

    train_data = PackedTokenDataset(paths["train_bin"], seq_len=model_cfg.max_seq_len)
    valid_data = PackedTokenDataset(paths["valid_bin"], seq_len=model_cfg.max_seq_len)

    train_meta = read_bin_meta(paths["train_bin"])
    valid_meta = read_bin_meta(paths["valid_bin"])
    if train_meta:
        print("[Train tokens]", train_meta.get("total_tokens", "unknown"))
    if valid_meta:
        print("[Valid tokens]", valid_meta.get("total_tokens", "unknown"))

    model = TransformerLM(model_cfg).to(device)
    if train_cfg.get("compile", False) and hasattr(torch, "compile"):
        model = torch.compile(model)

    optimizer = build_optimizer(
        model=model,
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
        beta1=float(train_cfg["beta1"]),
        beta2=float(train_cfg["beta2"]),
    )
    scheduler = build_cosine_scheduler(
        optimizer=optimizer,
        warmup_steps=int(train_cfg["warmup_steps"]),
        total_steps=int(train_cfg["total_steps"]),
        min_lr_ratio=float(train_cfg["min_lr_ratio"]),
    )

    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    best_val_loss = float("inf")
    if resume is not None:
        ckpt = load_checkpoint(resume, model=model, optimizer=optimizer, scheduler=scheduler, map_location="cpu")
        start_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[Resume] loaded {resume} from step={start_step}")

    total_steps = int(train_cfg["total_steps"])
    micro_batch_size = int(train_cfg["micro_batch_size"])
    grad_accum_steps = int(train_cfg["grad_accum_steps"])
    log_interval = int(train_cfg["log_interval"])
    eval_interval = int(train_cfg["eval_interval"])
    save_interval = int(train_cfg["save_interval"])
    eval_batches = int(train_cfg["eval_batches"])
    max_grad_norm = float(train_cfg["max_grad_norm"])

    log_path = os.path.join(paths["log_dir"], "train_log.jsonl")
    print(f"[Device] {device}")
    print(f"[Params] {sum(p.numel() for p in model.parameters()):,}")

    running_loss = 0.0
    running_tokens = 0
    wall_start = time.time()

    for step in range(start_step, total_steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum_steps):
            batch = train_data.sample_batch(micro_batch_size, device=device)
            use_amp = device.type == "cuda" and amp_dtype is not None
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(batch.input_ids, batch.targets)
                loss = loss / grad_accum_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += loss.item()
            running_tokens += batch.input_ids.numel()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()

        running_loss += step_loss
        global_step = step + 1

        if global_step % log_interval == 0:
            elapsed = time.time() - wall_start
            toks_per_sec = running_tokens / max(elapsed, 1e-6)
            lr = optimizer.param_groups[0]["lr"]
            payload = {
                "step": global_step,
                "train_loss": running_loss / log_interval,
                "lr": lr,
                "tokens_seen_window": running_tokens,
                "tokens_per_sec": toks_per_sec,
            }
            print(json.dumps(payload, ensure_ascii=False))
            append_log(log_path, payload)
            running_loss = 0.0
            running_tokens = 0
            wall_start = time.time()

        if global_step % eval_interval == 0 or global_step == total_steps:
            metrics = evaluate(
                model=model,
                dataset=valid_data,
                batch_size=micro_batch_size,
                max_batches=eval_batches,
                device=device,
                amp_dtype=amp_dtype,
            )
            payload = {"step": global_step, "val_loss": metrics["loss"], "val_ppl": metrics["ppl"]}
            print(json.dumps(payload, ensure_ascii=False))
            append_log(log_path, payload)

            if metrics["loss"] < best_val_loss:
                best_val_loss = metrics["loss"]
                save_checkpoint(
                    path=os.path.join(paths["checkpoint_dir"], "best.pt"),
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=global_step,
                    best_val_loss=best_val_loss,
                    config=config,
                )

        if global_step % save_interval == 0 or global_step == total_steps:
            save_checkpoint(
                path=os.path.join(paths["checkpoint_dir"], "last.pt"),
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=global_step,
                best_val_loss=best_val_loss,
                config=config,
            )

    print("Training finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    train(config, resume=args.resume)
