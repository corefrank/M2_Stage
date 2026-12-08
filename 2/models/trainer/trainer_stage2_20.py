# trainer_stage2_20.py
import os
from typing import Optional, Dict, Any, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


# -----------------------------
# 指标
# -----------------------------
def rel_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    B = pred.shape[0]
    diff = (pred - target).reshape(B, -1)
    tgt  = target.reshape(B, -1)
    num = torch.linalg.norm(diff, dim=1)
    den = torch.linalg.norm(tgt,  dim=1) + eps
    return (num / den).mean()

def mse_per_timestep(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # pred,target: [B, T, C, H, W]
    return ((pred - target) ** 2).mean(dim=(0, 2, 3, 4))


# -----------------------------
# 参数分组工具
# -----------------------------
def split_param_groups(model: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """
    返回 (main_params, fno_params)
    依据: 名字前缀 'fno.' 判断是否属于 FNO。
    """
    main_params, fno_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            # 初始若模型内部冻结了部分参数，这里也会被跳过
            continue
        if name.startswith("fno."):
            fno_params.append(p)
        else:
            main_params.append(p)
    return main_params, fno_params


# -----------------------------
# 训练器（Teacher Forcing，全序列重建）
# -----------------------------
class Stage2TeacherTrainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        ckpt_dir: str = "checkpoints",
        model_name: str = "stage2_contiformer_tf",
        use_amp: bool = True,
        grad_clip: Optional[float] = 1.0,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        log_fn: Optional[Any] = None,
        # 新增：解冻配置
        unfreeze_epoch: int = 11,            # 第 11 个 epoch 开始解冻 (前 10 个 epoch 冻结)
        fno_lr_factor: float = 1/3,          # FNO lr = main_lr * fno_lr_factor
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

        # 解冻策略
        self.unfreeze_epoch = unfreeze_epoch
        self.fno_lr_factor = fno_lr_factor
        self._fno_unfrozen = False

    def _maybe_unfreeze_fno(self, epoch: int):
        """
        在指定 epoch 解冻 FNO，并把 FNO 组 lr 设为 main_lr * fno_lr_factor，
        同时关闭 AMP（避免 complex 参数触发 AMP 的 unscale 错误）。
        """
        if self._fno_unfrozen:
            return

        if epoch >= self.unfreeze_epoch:
            # 1) 解冻 FNO 参数
            if hasattr(self.model, "unfreeze_fno"):
                self.model.unfreeze_fno(last_only=False)
            else:
                for name, p in self.model.named_parameters():
                    if name.startswith("fno."):
                        p.requires_grad_(True)

            # 2) 关闭 AMP（关键！）
            #    - 让后续 forward 不再进入 autocast
            #    - GradScaler 变为 no-op，避免 complex 参数报错
            self.use_amp = False
            self.scaler = torch.cuda.amp.GradScaler(enabled=False)
            print(f"[Unfreeze] FNO unfrozen at epoch {epoch}. AMP disabled to support complex params.")

            # 3) 调整 FNO 组学习率
            if len(self.optimizer.param_groups) >= 2:
                main_lr = self.optimizer.param_groups[0]['lr']
                self.optimizer.param_groups[1]['lr'] = max(1e-8, main_lr * self.fno_lr_factor)

            self._fno_unfrozen = True


    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> Dict[str, torch.Tensor]:
        self.model.eval()
        mse_sum, rel_sum, count = 0.0, 0.0, 0
        mse_t_sum = None

        for batch in tqdm(loader, desc="[Val]", leave=False, dynamic_ncols=True):
            x = batch["x_seq"].to(self.device, non_blocking=True)     # [B,T,C_in,H,W]
            t = batch["t_seq"].to(self.device, non_blocking=True)     # [B,T]
            y = batch["y_seq"].to(self.device, non_blocking=True)     # [B,T,1,H,W]

            y_hat = self.model(x, t)

            B = x.size(0)
            mse = F.mse_loss(y_hat, y, reduction="mean")
            rel = rel_l2(y_hat, y)
            mse_sum += mse.item() * B
            rel_sum += rel.item() * B
            count   += B

            m_t = mse_per_timestep(y_hat, y)  # [T]
            if mse_t_sum is None:
                mse_t_sum = m_t.detach().cpu()
            else:
                mse_t_sum += m_t.detach().cpu()

        out = {"val/mse": mse_sum / max(count, 1), "val/relL2": rel_sum / max(count, 1)}
        if mse_t_sum is not None and count > 0:
            out["val/mse_per_timestep"] = (mse_t_sum / count)  # Tensor[T]
        return out

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 50,
        save_best_on: str = "val/mse",
    ):
        best_metric = float("inf")
        best_epoch  = -1

        for epoch in range(1, epochs + 1):
            # 在每个 epoch 开始时，检查是否需要解冻 FNO
            self._maybe_unfreeze_fno(epoch)

            self.model.train()
            running_loss = 0.0
            n_samples = 0

            pbar = tqdm(
                train_loader,
                desc=f"[Train] Epoch {epoch}/{epochs}",
                leave=True,
                dynamic_ncols=True
            )
            for batch in pbar:
                x = batch["x_seq"].to(self.device, non_blocking=True)
                t = batch["t_seq"].to(self.device, non_blocking=True)
                y = batch["y_seq"].to(self.device, non_blocking=True)

                self.optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    y_hat = self.model(x, t)
                    loss  = F.mse_loss(y_hat, y, reduction="mean")

                self.scaler.scale(loss).backward()
                if self.grad_clip is not None and self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                running_loss += loss.item() * x.size(0)
                n_samples    += x.size(0)

                # 展示两组 lr（如果存在）
                lr_main = self.optimizer.param_groups[0]['lr']
                lr_fno  = self.optimizer.param_groups[1]['lr'] if len(self.optimizer.param_groups) >= 2 else 0.0
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr_main=lr_main, lr_fno=lr_fno)

            train_loss = running_loss / max(n_samples, 1)

            # 验证
            metrics = {"epoch": epoch, "train/mse": train_loss}
            if val_loader is not None:
                val_stats = self._evaluate(val_loader)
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

            # 调度器
            if self.scheduler is not None:
                self.scheduler.step()

            # 日志
            self.log(metrics)

            # 控制台打印
            if val_loader is not None:
                print(f"[Epoch {epoch}] train/mse={metrics['train/mse']:.6f} | "
                      f"val/mse={metrics['val/mse']:.6f} | val/relL2={metrics['val/relL2']:.6f}")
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
    # 新增：分层 LR + 解冻设置
    unfreeze_epoch: int = 11,
    fno_lr_factor: float = 1/3,
):
    """
    - 初始：FNO 冻结（model 内部一般已 freeze_fno=True），优化器含两组 param_groups：
        * group 0: main（ContiFormer/decoder/...），lr=lr
        * group 1: fno，lr=0.0（冻结期间不会产生梯度）
    - 第 unfreeze_epoch 起：调用 model.unfreeze_fno()，并将 fno 组 lr 设为 lr * fno_lr_factor
    """
    # 拆分参数（此时若模型内部把 fno 冻结了，named_parameters 里 fno 可能是 requires_grad=False；
    # 但我们仍然把它们放进 param_groups[1]，lr 先设为 0）
    main_params, fno_params = [], []
    for name, p in model.named_parameters():
        if name.startswith("fno."):
            fno_params.append(p)
        else:
            main_params.append(p)

    param_groups = [
        {"params": [p for p in main_params if p.requires_grad], "lr": lr, "weight_decay": weight_decay},
        {"params": [p for p in fno_params],                      "lr": 0.0, "weight_decay": weight_decay},  # 初始 0
    ]
    optimizer = torch.optim.AdamW(param_groups)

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
        log_fn=log_fn,
        unfreeze_epoch=unfreeze_epoch,
        fno_lr_factor=fno_lr_factor
    )
    trainer.fit(train_loader, val_loader, epochs=epochs, save_best_on="val/mse")
