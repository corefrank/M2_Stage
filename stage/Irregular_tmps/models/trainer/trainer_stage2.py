# -*- coding: utf-8 -*-
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import wandb

def _mse_and_relL2(u_hat: torch.Tensor, u_true: torch.Tensor, eps: float = 1e-8):
    """返回 (mse, rel_l2) 的标量 float"""
    B = u_true.size(0)
    mse = torch.mean((u_hat - u_true) ** 2)
    diff = (u_hat - u_true).reshape(B, -1)
    tgt  = u_true.reshape(B, -1)
    rel  = (torch.linalg.norm(diff, dim=1) / (torch.linalg.norm(tgt, dim=1) + eps)).mean()
    return float(mse.item()), float(rel.item())

class Stage2Trainer:
    """
    适配 FNO+ContiFormer（obs/query）的训练器：
    - 训练：model.forward_query(x_obs, t_obs, t_query) -> u_hat
    - 同时可验证：one-step / 插值 / 外插（任意传入或跳过）
    - wandb 记录、tqdm 进度条、保存 best ckpt（默认以插值 MSE）
    """
    def __init__(self,
                 model: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 loss_fn: nn.Module,
                 device: torch.device | str = "cuda",
                 ckpt_dir: str = "checkpoints",
                 model_name: str = "stage2_conti"):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = torch.device(device)
        self.ckpt_dir = ckpt_dir
        self.model_name = model_name
        os.makedirs(self.ckpt_dir, exist_ok=True)

    def _train_one_epoch(self, train_loader, grad_clip: float | None = 1.0):
        self.model.train()
        total, n = 0.0, 0
        pbar = tqdm(train_loader, desc="[Train]", leave=False)
        for batch in pbar:
            # batch keys: x_obs [B,T_obs,C,H,W], t_obs [B,T_obs], t_query [B,T_q], u_query [B,T_q,1,H,W]
            x_obs   = batch["x_obs"].to(self.device)
            t_obs   = batch["t_obs"].to(self.device)
            t_query = batch["t_query"].to(self.device)
            u_query = batch["u_query"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            u_hat = self.model.forward_query(x_obs, t_obs, t_query)
            loss = self.loss_fn(u_hat, u_query)
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.optimizer.step()

            bs = x_obs.size(0)
            total += float(loss.item()) * bs
            n += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        return total / max(n, 1)

    @torch.no_grad()
    def _eval_one_loader(self, loader):
        if loader is None:
            return None, None
        self.model.eval()
        mse_sum, rel_sum, n = 0.0, 0.0, 0
        for batch in tqdm(loader, desc="[Eval]", leave=False):
            x_obs   = batch["x_obs"].to(self.device)
            t_obs   = batch["t_obs"].to(self.device)
            t_query = batch["t_query"].to(self.device)
            u_query = batch["u_query"].to(self.device)
            u_hat   = self.model.forward_query(x_obs, t_obs, t_query)
            mse, rel = _mse_and_relL2(u_hat, u_query)
            bs = u_query.size(0)
            mse_sum += mse * bs
            rel_sum += rel * bs
            n += bs
        return mse_sum / max(n, 1), rel_sum / max(n, 1)

    def _save_best(self, epoch: int, best_metric: float):
        path = os.path.join(self.ckpt_dir, f"{self.model_name}_best.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_metric": best_metric
        }, path)
        print(f"[✓] Best @ epoch {epoch}: metric={best_metric:.6f}  (saved -> {path})")

    def fit(self,
            train_loader,
            val_onestep_loader=None,
            val_interp_loader=None,
            val_extrap_loader=None,
            epochs: int = 30,
            log_to_wandb: bool = True,
            grad_clip: float | None = 1.0,
            best_by: str = "interp_mse"):
        """
        best_by: 'interp_mse' | 'onestep_mse' | 'extrap_mse'
        """
        best = float("inf")

        for epoch in range(1, epochs + 1):
            # ---- Train ----
            train_loss = self._train_one_epoch(train_loader, grad_clip=grad_clip)

            # ---- Eval ----
            one_mse, one_rel = self._eval_one_loader(val_onestep_loader)
            int_mse, int_rel = self._eval_one_loader(val_interp_loader)
            ext_mse, ext_rel = self._eval_one_loader(val_extrap_loader)

            # ---- wandb ----
            if log_to_wandb:
                log = {"epoch": epoch, "train/loss": train_loss}
                if one_mse is not None:
                    log.update({"val/onestep_mse": one_mse, "val/onestep_relL2": one_rel})
                if int_mse is not None:
                    log.update({"val/interp_mse": int_mse, "val/interp_relL2": int_rel})
                if ext_mse is not None:
                    log.update({"val/extrap_mse": ext_mse, "val/extrap_relL2": ext_rel})
                wandb.log(log)

            # ---- select best ----
            choose = {
                "interp_mse": int_mse,
                "onestep_mse": one_mse,
                "extrap_mse": ext_mse
            }.get(best_by, int_mse)

            if choose is not None and choose < best:
                best = choose
                self._save_best(epoch, best)

            # ---- console print ----
            msg = [f"[Epoch {epoch}] train={train_loss:.6f}"]
            if one_mse is not None: msg.append(f"1step MSE={one_mse:.6f} L2={one_rel:.6f}")
            if int_mse is not None: msg.append(f"interp MSE={int_mse:.6f} L2={int_rel:.6f}")
            if ext_mse is not None: msg.append(f"extrap MSE={ext_mse:.6f} L2={ext_rel:.6f}")
            print(" | ".join(msg))

        print(f"[Done] Best {best_by} = {best:.6f}")
