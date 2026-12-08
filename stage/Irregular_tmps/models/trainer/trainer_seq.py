# trainer_seq.py
import torch
from torch import nn
from typing import Optional
from tqdm import tqdm


class TrainerSeq:
    """
    Trainer for sequence batches:
      x:  [B, L, S, C]
      y:  [B, L, S]
      dt: [B, L]
    Works with Transformer_TimeRoPE_Mamba:
      - predict_last_only=True  -> model(x) -> [B, S]
      - predict_last_only=False -> model(x) -> [B, L, S]
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        test_loader,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: torch.device,
        predict_last_only: bool = True,
        log_wandb: bool = True,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.predict_last_only = predict_last_only
        self.log_wandb = log_wandb
        self._wandb_defined = False  # 只在第一次调用时定义度量

    def _maybe_define_wandb_metrics(self):
        if not self.log_wandb or self._wandb_defined:
            return
        try:
            import wandb
            # 让 epoch 成为横轴；所有以 loss_ 开头的指标都使用 epoch 作为步数
            wandb.define_metric("epoch")
            wandb.define_metric("loss_*", step_metric="epoch")
            self._wandb_defined = True
        except Exception:
            pass

    def _step_loss(self, y_pred, y_true):
        if self.predict_last_only:
            # y_pred: [B, S], y_true: [B, L, S] -> take last step
            loss = self.loss_fn(y_pred, y_true[:, -1, :])
        else:
            # y_pred: [B, L, S], y_true: [B, L, S]
            loss = self.loss_fn(y_pred, y_true)
        return loss

    def fit(self, epochs: int):
        # 确保 W&B 的度量定义（可选）
        self._maybe_define_wandb_metrics()

        for epoch in range(1, epochs + 1):
            # 与旧版一致的标题行（从 1 开始）
            print(f"Epoch {epoch}/{epochs}")

            train_loss = self._run_epoch(train=True, epoch=epoch)
            test_loss  = self._run_epoch(train=False, epoch=epoch)

            # 与旧版一致的汇总行
            print(f"Train Loss: {train_loss:.6f} | Test Loss: {test_loss:.6f}")

            if self.log_wandb:
                try:
                    import wandb
                    # 显式使用 step=epoch，使得曲线从 epoch=1 开始
                    wandb.log(
                        {"epoch": epoch, "train_loss": train_loss, "test_loss": test_loss},
                        step=epoch
                    )
                except Exception:
                    pass  # 若未启用 wandb，不影响训练

    @torch.no_grad()
    def evaluate(self):
        return self._run_epoch(train=False)

    def _run_epoch(self, train: bool, epoch: int = 0):
        self.model.train(train)
        loader = self.train_loader if train else self.test_loader

        phase = "Training" if train else "Evaluating"
        total_loss, n_batches = 0.0, 0

        # tqdm 进度条与旧版风格一致（显示当前阶段与平均损失）
        pbar = tqdm(loader, desc=f"{phase}", leave=False)
        for x, y, dt in pbar:
            x = x.to(self.device, non_blocking=True)   # [B, L, S, C]
            y = y.to(self.device, non_blocking=True)   # [B, L, S]
            dt = dt.to(self.device, non_blocking=True) # [B, L]

            # Forward
            y_pred = self.model(x)  # [B, S] if last-only; else [B, L, S]
            loss = self._step_loss(y_pred, y)

            if train:
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            total_loss += float(loss.detach().cpu())
            n_batches += 1

            # 在进度条上显示当前平均损失
            pbar.set_postfix({"avg_loss": f"{(total_loss / n_batches):.6f}"})

        return total_loss / max(1, n_batches)
