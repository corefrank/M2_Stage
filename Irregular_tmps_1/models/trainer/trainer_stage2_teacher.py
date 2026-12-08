# trainer_stage2_teacher.py
import os
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


# -----------------------------
# 指标
# -----------------------------
def rel_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    归一化 L2：||pred-target||2 / (||target||2 + eps)
    返回标量（batch 全局平均）
    """
    B = pred.shape[0]
    diff = (pred - target).reshape(B, -1)
    tgt  = target.reshape(B, -1)
    num = torch.linalg.norm(diff, dim=1)
    den = torch.linalg.norm(tgt,  dim=1) + eps
    return (num / den).mean()


def mse_per_timestep(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    逐时间步 MSE（不在 batch 上归一）：shape = [T]
    """
    # pred,target: [B, T, C, H, W]
    return ((pred - target) ** 2).mean(dim=(0, 2, 3, 4))


# -----------------------------
# 训练器（Teacher Forcing）
# -----------------------------
class Stage2TeacherTrainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,                          # 只接受 torch.device
        ckpt_dir: str = "checkpoints",
        model_name: str = "stage2_contiformer_tf",
        use_amp: bool = True,
        grad_clip: Optional[float] = 1.0,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        log_fn: Optional[Any] = None,  # e.g., lambda d: wandb.log(d)
    ):
        self.device = device
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.use_amp = use_amp
        self.scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        self.grad_clip = grad_clip
        self.ckpt_dir = ckpt_dir
        self.model_name = model_name
        self.log = (lambda d: None) if log_fn is None else log_fn
        os.makedirs(self.ckpt_dir, exist_ok=True)

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader, timing_batches: int = 1) -> Dict[str, torch.Tensor]:
        """
        timing_batches: 为了稳定起见，你也可以设为 2 或 3，代表前多少个 batch 统计时间并取平均
        """
        self.model.eval()
        mse_sum, rel_sum, count = 0.0, 0.0, 0
        mse_t_sum = None

        # 与模型 time key 对齐
        time_sum = {"fno_encode": 0.0, "fft_pack": 0.0, "conti": 0.0, "unpack_ifft": 0.0, "decode": 0.0}
        time_cnt = 0

        for i, batch in enumerate(tqdm(loader, desc="[Val]", leave=False, dynamic_ncols=True)):
            x = batch["x_seq"].to(self.device)  # [B,T,C,H,W]
            t = batch["t_seq"].to(self.device)  # [B,T]
            y = batch["y_seq"].to(self.device)  # [B,T,1,H,W]

            # 前 timing_batches 个 batch 打开计时
            want_timing = (i < timing_batches)
            out = self.model(x, t, return_timings=want_timing)
            if isinstance(out, tuple):
                y_hat, timings = out
                if want_timing:
                    for k in time_sum:
                        if k in timings:
                            time_sum[k] += float(timings[k])
                    time_cnt += 1
            else:
                y_hat = out

            Bsz = x.size(0)
            mse = F.mse_loss(y_hat, y, reduction="mean")
            rel = rel_l2(y_hat, y)
            mse_sum += mse.item() * Bsz
            rel_sum += rel.item() * Bsz
            count   += Bsz

            m_t = mse_per_timestep(y_hat, y)  # [T]
            if mse_t_sum is None:
                mse_t_sum = m_t.detach().cpu()
            else:
                mse_t_sum += m_t.detach().cpu()

        out = {
            "val/mse": mse_sum / max(count, 1),
            "val/relL2": rel_sum / max(count, 1)
        }
        if mse_t_sum is not None and count > 0:
            out["val/mse_per_timestep"] = (mse_t_sum / count)  # Tensor[T]

        # 验证计时均值
        if time_cnt > 0:
            for k, v in time_sum.items():
                out[f"val/time_{k}"] = v / time_cnt

        return out

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 50,
        save_best_on: str = "val/mse",   # 根据哪个指标挑 best
        train_timing_every: int = 8,     # 训练阶段每隔多少个 batch 采样一次计时
        val_timing_batches: int = 1,     # 验证阶段统计前多少个 batch 的计时
    ):
        best_metric = float("inf")
        best_epoch  = -1

        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss = 0.0
            n_samples = 0

            # 训练计时累积器
            tr_time_sum = {"fno_encode": 0.0, "fft_pack": 0.0, "conti": 0.0, "unpack_ifft": 0.0, "decode": 0.0}
            tr_time_cnt = 0

            pbar = tqdm(
                train_loader,
                desc=f"[Train] Epoch {epoch}/{epochs}",
                leave=True,
                dynamic_ncols=True
            )

            for b_idx, batch in enumerate(pbar):
                x = batch["x_seq"].to(self.device)     # [B,T,C_in,H,W]
                t = batch["t_seq"].to(self.device)     # [B,T]
                y = batch["y_seq"].to(self.device)     # [B,T,1,H,W]

                self.optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    # 每 train_timing_every 个 batch 采样一次计时
                    want_timing = (b_idx % train_timing_every == 0)
                    out = self.model(x, t, return_timings=want_timing)
                    if isinstance(out, tuple):
                        y_hat, timings = out
                        if want_timing:
                            for k in tr_time_sum:
                                if k in timings:
                                    tr_time_sum[k] += float(timings[k])
                            tr_time_cnt += 1
                            # 同步日志（可选）
                            try:
                                pack = {f"train/time_{k}": float(v) for k, v in timings.items()}
                                pack["epoch"] = epoch
                                self.log(pack)
                            except Exception:
                                pass
                    else:
                        y_hat = out

                    loss  = F.mse_loss(y_hat, y, reduction="mean")

                # 反传 & 更新
                self.scaler.scale(loss).backward()
                if self.grad_clip is not None and self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                running_loss += loss.item() * x.size(0)
                n_samples    += x.size(0)

                # 进度条右侧显示当前 loss 和 lr
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=self.optimizer.param_groups[0]['lr'])

            train_loss = running_loss / max(n_samples, 1)

            # ---- 验证 ----
            metrics = {"epoch": epoch, "train/mse": train_loss}

            # 训练计时均值
            if tr_time_cnt > 0:
                for k, v in tr_time_sum.items():
                    metrics[f"train/time_{k}"] = v / tr_time_cnt

            if val_loader is not None:
                val_stats = self._evaluate(val_loader, timing_batches=val_timing_batches)
                metrics.update(val_stats)

                # 保存 best
                metric_to_watch = metrics.get(save_best_on, None)
                if metric_to_watch is not None and metric_to_watch < best_metric:
                    best_metric = metric_to_watch
                    best_epoch  = epoch
                    ckpt_path = os.path.join(self.ckpt_dir, f"{self.model_name}_best.pt")
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "best_metric": best_metric,
                        "save_best_on": save_best_on
                    }, ckpt_path)

            # ---- 学习率调度 ----
            if self.scheduler is not None:
                self.scheduler.step()

            # ---- 日志 ----
            try:
                self.log(metrics)
            except Exception:
                pass

            # ---- 控制台汇总 ----
            if val_loader is not None:
                print(f"[Epoch {epoch}] train/mse={metrics['train/mse']:.6f} | "
                      f"val/mse={metrics['val/mse']:.6f} | val/relL2={metrics['val/relL2']:.6f}")

                # 打印训练计时
                tr_keys = [k for k in metrics if k.startswith("train/time_")]
                if tr_keys:
                    human_tr = " | ".join([f"{k}={metrics[k]:.4f}s" for k in sorted(tr_keys)])
                    print(f"   train timings: {human_tr}")

                # 打印验证计时
                va_keys = [k for k in metrics if k.startswith("val/time_")]
                if va_keys:
                    human_va = " | ".join([f"{k}={metrics[k]:.4f}s" for k in sorted(va_keys)])
                    print(f"     val timings: {human_va}")
            else:
                print(f"[Epoch {epoch}] train/mse={metrics['train/mse']:.6f}")

        print(f"[Done] Best epoch={best_epoch} ({save_best_on}={best_metric:.6f})")


# -----------------------------
# 便捷封装：一键训练函数
# -----------------------------
def train_stage2_teacher(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: int = 50,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    device: torch.device = torch.device("cuda:0"),
    ckpt_dir: str = "checkpoints",
    model_name: str = "stage2_contiformer_tf",
    use_amp: bool = True,
    grad_clip: float = 1.0,
    use_cosine: bool = True,
    log_to_wandb: bool = True,
    train_timing_every: int = 8,
    val_timing_batches: int = 1,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = None
    if use_cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    log_fn = None
    if log_to_wandb:
        try:
            import wandb
            log_fn = lambda d: wandb.log(d)
        except Exception:
            print("[WARN] wandb 未可用，已禁用日志。")
            log_fn = None

    trainer = Stage2TeacherTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        ckpt_dir=ckpt_dir,
        model_name=model_name,
        use_amp=use_amp,
        grad_clip=grad_clip,
        scheduler=scheduler,
        log_fn=log_fn
    )
    trainer.fit(
        train_loader,
        val_loader,
        epochs=epochs,
        save_best_on="val/mse",
        train_timing_every=train_timing_every,
        val_timing_batches=val_timing_batches,
    )
