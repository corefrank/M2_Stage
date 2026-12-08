import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import wandb

# ---------- 指标 ----------
def batch_mse(pred, target):
    return F.mse_loss(pred, target, reduction="mean")

def batch_rel_l2(pred, target, eps=1e-8):
    # 逐样本 ||pred - target||_2 / (||target||_2 + eps)，再取平均
    B = pred.shape[0]
    diff = (pred - target).reshape(B, -1)
    tgt  = target.reshape(B, -1)
    num = torch.linalg.norm(diff, dim=1)
    den = torch.linalg.norm(tgt,  dim=1) + eps
    return (num / den).mean()

# ---------- 只保存 FNO 骨干的 Stage-1 Trainer ----------
class Stage1Trainer:
    """
    训练 FNOStage1(FNO→64 latent + head→1)，但 checkpoint 仅保存 FNO 骨干权重，
    以便后续 ContiFormer 直接复用（无 head、无额外前缀）。
    """
    def __init__(self, model, optimizer, loss_fn,
                 device="cuda", ckpt_dir="checkpoints", ckpt_name="stage1_fno_backbone.pt"):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = torch.device(device)
        self.ckpt_dir = ckpt_dir
        self.ckpt_name = ckpt_name
        os.makedirs(self.ckpt_dir, exist_ok=True)

    @torch.no_grad()
    def _evaluate_loader(self, loader):
        self.model.eval()
        mse_sum, rel_sum, count = 0.0, 0.0, 0
        for batch in tqdm(loader, desc="[Val]", leave=False):
            # 你的 DataLoader 若返回 (x,y) 元组，则保持这一行即可；
            # 若返回 dict，请改为 x=batch["x"]; y=batch["y"]
            if isinstance(batch, (list, tuple)):
                x, y = batch
            else:
                x, y = batch["x"], batch["y"]

            x = x.to(self.device)    # [B, C_in, H, W]
            y = y.to(self.device)    # [B, 1,    H, W]
            pred = self.model(x)     # [B, 1,    H, W]
            B = x.size(0)
            mse_sum += batch_mse(pred, y).item() * B
            rel_sum += batch_rel_l2(pred, y).item() * B
            count   += B
        return mse_sum / count, rel_sum / count

    def fit(self, train_loader, val_loader, epochs=20, log_to_wandb=True, grad_clip=1.0):
        best_val_mse = float("inf")
        best_epoch = -1

        for epoch in range(1, epochs + 1):
            self.model.train()
            pbar = tqdm(train_loader, desc=f"[Train] Epoch {epoch}/{epochs}", leave=False)
            running_loss = 0.0

            for batch in pbar:
                if isinstance(batch, (list, tuple)):
                    x, y = batch
                else:
                    x, y = batch["x"], batch["y"]

                x = x.to(self.device)     # [B, C_in, H, W]
                y = y.to(self.device)     # [B, 1,    H, W]

                self.optimizer.zero_grad(set_to_none=True)
                pred = self.model(x)      # one-step 预测 u_{t+1}
                loss = self.loss_fn(pred, y)
                loss.backward()

                if grad_clip is not None and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

                self.optimizer.step()
                running_loss += loss.item() * x.size(0)
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            train_loss = running_loss / len(train_loader.dataset)

            # ---- 验证：one-step 的 MSE & RelL2 ----
            val_mse, val_rel = self._evaluate_loader(val_loader)

            # ---- wandb 记录 ----
            if log_to_wandb:
                wandb.log({
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/mse": val_mse,
                    "val/rel_l2": val_rel
                })

            # ---- 保存 best checkpoint（仅 FNO 骨干）----
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_epoch = epoch

                # 关键：只保存 FNO（无 head，且无 'fno.' 前缀）
                fno_sd = self.model.fno.state_dict()  # lifting / fno_blocks / projection 全在这里
                ckpt = {
                    "epoch": epoch,
                    "best_val_mse": float(best_val_mse),
                    "model_state_dict": fno_sd,  # 只含 FNO，键名不带 'fno.'
                }
                path = os.path.join(self.ckpt_dir, self.ckpt_name)
                torch.save(ckpt, path)


            print(f"[Epoch {epoch}] train_loss={train_loss:.6f} | val_mse={val_mse:.6f} | val_relL2={val_rel:.6f}")

        print(f"[Done] Best epoch = {best_epoch} | best val MSE = {best_val_mse:.6f}")
