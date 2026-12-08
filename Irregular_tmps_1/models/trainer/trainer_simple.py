# trainer_simple.py
from __future__ import annotations
from typing import Optional, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import wandb
    _HAS_WANDB = True
except Exception:
    _HAS_WANDB = False


class Trainer:
    """
    极简 Trainer（无 semigroup、无 AMP）
    - 训练：在 t ∈ [0, T_in) 上做序列到序列的 MSE（插值）
    - 验证：可选做插值 + 外推（轻量），打印 MSE / RelL2
    - 训练循环内使用 tqdm 展示 batch 级别进度与即时 loss/rel
    """
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        do_extrap_eval: bool = True,
        save_best_to: Optional[str] = None,
        use_wandb: bool = False,
        project_name: Optional[str] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.criterion = nn.MSELoss(reduction="mean")
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        self.do_extrap_eval = do_extrap_eval
        self.save_best_to = save_best_to
        self._best_val_mse = float("inf")

        # wandb（可选，外部已 init 则不再 init）
        self.use_wandb = bool(use_wandb and _HAS_WANDB)
        if self.use_wandb and _HAS_WANDB and wandb.run is None:
            wandb.init(project=project_name or "FNOContiFormer",
                       config={"lr": lr,
                               "weight_decay": weight_decay,
                               "batch_size": getattr(train_loader, "batch_size", None),
                               "do_extrap_eval": do_extrap_eval})

    @staticmethod
    def _rel_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        num = torch.linalg.norm(pred - target)
        den = torch.linalg.norm(target) + eps
        return num / den

    def _to_device_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(self.device, non_blocking=True)
            else:
                out[k] = v
        return out

    # ======================= Train with tqdm =======================
    def _train_one_epoch(self, epoch: int):
        self.model.train()
        running_loss = 0.0
        running_rel = 0.0
        n_batches = 0

        # tqdm 进度条：展示该 epoch 内每个 batch 的训练进度
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:03d} [train]", ncols=100, leave=True)

        for batch in pbar:
            batch = self._to_device_batch(batch)
            x_seq = batch["x_seq"]      # [B, T_in, 3, H, W]
            t_in  = batch["t_in"]       # [B, T_in]
            u_all = batch["u_all"]      # [B, T_total, 1, H, W]

            target = u_all[:, : t_in.shape[1]]   # [B, T_in, 1, H, W]
            pred = self.model(x_seq, t_seq=t_in) # [B, T_in, 1, H, W]
            loss = self.criterion(pred, target)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            # 累计与展示
            rel = self._rel_l2(pred.detach(), target.detach()).item()
            running_loss += loss.item()
            running_rel  += rel
            n_batches += 1

            # tqdm 显示当前 batch 的即时指标
            pbar.set_postfix({"loss": f"{loss.item():.3e}", "rel": f"{rel:.3e}"})

        pbar.close()

        # 该 epoch 的平均 MSE 与 RelL2
        avg_loss = running_loss / max(1, n_batches)
        avg_rel  = running_rel  / max(1, n_batches)
        print(f"[Epoch {epoch:03d}] Train  MSE={avg_loss:.6e}  RelL2={avg_rel:.6e}")

        if self.use_wandb:
            wandb.log({"epoch": epoch, "train/MSE": avg_loss, "train/RelL2": avg_rel})

        return avg_loss, avg_rel

    @torch.no_grad()
    def _evaluate(self, epoch: int, loader: DataLoader):
        self.model.eval()
        mse_interp = 0.0
        rel_interp = 0.0
        n_batches = 0

        mse_extra = 0.0
        rel_extra = 0.0
        n_extra_batches = 0

        for batch in loader:
            batch = self._to_device_batch(batch)
            x_seq = batch["x_seq"]
            t_in  = batch["t_in"]
            u_all = batch["u_all"]
            t_all = batch["t_all"]

            T_in = t_in.shape[1]
            T_total = t_all.shape[1]

            # 插值段
            pred_interp = self.model(x_seq, t_seq=t_in)
            target_i    = u_all[:, :T_in]
            mse_i = self.criterion(pred_interp, target_i).item()
            rel_i = self._rel_l2(pred_interp, target_i).item()

            mse_interp += mse_i
            rel_interp += rel_i
            n_batches  += 1

            # 外推段（可选）
            if self.do_extrap_eval and (T_total > T_in):
                query_ts = t_all[:, T_in:]
                if query_ts.shape[1] > 0:
                    pred_extra = self.model(x_seq, t_seq=t_in, query_ts=query_ts)
                    target_e   = u_all[:, T_in:]
                    mse_e = self.criterion(pred_extra, target_e).item()
                    rel_e = self._rel_l2(pred_extra, target_e).item()
                    mse_extra += mse_e
                    rel_extra += rel_e
                    n_extra_batches += 1

        avg_mse_i = mse_interp / max(1, n_batches)
        avg_rel_i = rel_interp / max(1, n_batches)

        if self.do_extrap_eval and n_extra_batches > 0:
            avg_mse_e = mse_extra / n_extra_batches
            avg_rel_e = rel_extra / n_extra_batches
            print(f"[Epoch {epoch:03d}] Val    Interp MSE={avg_mse_i:.6e} RelL2={avg_rel_i:.6e} | "
                  f"Extrap MSE={avg_mse_e:.6e} RelL2={avg_rel_e:.6e}")

            if self.use_wandb:
                wandb.log({
                    "epoch": epoch,
                    "val/MSE_interp": avg_mse_i,
                    "val/RelL2_interp": avg_rel_i,
                    "val/MSE_extrap": avg_mse_e,
                    "val/RelL2_extrap": avg_rel_e
                })

            return {"interp_mse": avg_mse_i, "interp_rel": avg_rel_i,
                    "extra_mse": avg_mse_e, "extra_rel": avg_rel_e}
        else:
            print(f"[Epoch {epoch:03d}] Val    Interp MSE={avg_mse_i:.6e} RelL2={avg_rel_i:.6e}")

            if self.use_wandb:
                wandb.log({
                    "epoch": epoch,
                    "val/MSE_interp": avg_mse_i,
                    "val/RelL2_interp": avg_rel_i
                })

            return {"interp_mse": avg_mse_i, "interp_rel": avg_rel_i}

    def fit(self, epochs: int = 20):
        for epoch in range(1, epochs + 1):
            self._train_one_epoch(epoch)

            if self.val_loader is not None:
                metrics = self._evaluate(epoch, self.val_loader)

                if self.save_best_to is not None:
                    val_mse = metrics["interp_mse"]
                    if val_mse < self._best_val_mse:
                        self._best_val_mse = val_mse
                        torch.save({
                            "model": self.model.state_dict(),
                            "optimizer": self.optimizer.state_dict(),
                            "epoch": epoch
                        }, self.save_best_to)
                        print(f"  -> Saved best to {self.save_best_to} (interp MSE {val_mse:.6e})")

        print("Training done.")
