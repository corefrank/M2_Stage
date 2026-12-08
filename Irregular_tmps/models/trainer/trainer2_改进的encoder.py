import os
import torch
from tqdm import tqdm
import torch.nn.functional as F
import wandb



def spectral_aux_loss(u_pred: torch.Tensor, u_true: torch.Tensor,
                      w_low: float = 1.0, w_mid: float = 0.3, w_high: float = 0.05):
    """
    u_pred/u_true: [B, Nx] 或 [B, Q] 或 [B, Q, 1]
    在频域对误差加权：低频>中频>高频
    """
    if u_pred.dim() == 3 and u_pred.size(-1) == 1:
        u_pred = u_pred.squeeze(-1)
        u_true = u_true.squeeze(-1)

    e = (u_pred - u_true).float()          # [B, N]
    E = torch.fft.rfft(e, dim=1)           # [B, Nf]
    Nf = E.shape[1]
    k1 = int(Nf * 0.25)                    # 低频截止（25%）
    k2 = int(Nf * 0.50)                    # 中频截止（50%）

    w = torch.ones(Nf, device=e.device) * w_high
    if k1 > 0:       w[:k1]   = w_low
    if k2 > k1:      w[k1:k2] = w_mid

    spec = (torch.abs(E) ** 2) * w.unsqueeze(0)  # [B, Nf]
    return spec.mean()


class RelativeL2Loss(torch.nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        B = pred.shape[0]
        diff = (pred - target).reshape(B, -1)
        tgt  = target.reshape(B, -1)
        diff_norm = torch.linalg.norm(diff, ord=2, dim=1)    # [B]
        tgt_norm  = torch.linalg.norm(tgt,  ord=2, dim=1)    # [B]
        rel = diff_norm / (tgt_norm + self.eps)
        return rel.mean()

def _accumulate_batch_metrics(preds, targets, sum_mse, sum_rel, count, eps=1e-8):
    B = preds.shape[0]
    mse_batch = F.mse_loss(preds, targets, reduction='mean').item()
    sum_mse  += mse_batch * B
    diff = (preds - targets).reshape(B, -1)
    tgt  = targets.reshape(B, -1)
    diff_norm = torch.linalg.norm(diff, ord=2, dim=1)
    tgt_norm  = torch.linalg.norm(tgt,  ord=2, dim=1)
    rel_batch = (diff_norm / (tgt_norm + eps)).mean().item()
    sum_rel  += rel_batch * B
    count    += B
    return sum_mse, sum_rel, count

class Trainer:
    def __init__(self, model, train_loader, test_loader, dataset, optimizer, loss_fn,
                 device='cpu', ckpt_dir="checkpoints", use_spectral_loss: bool = True, spec_weight: float = 0.1,
                 use_residual_supervision: bool = True, res_weight: float = 0.2):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.test_loader  = test_loader
        self.dataset      = dataset
        self.optimizer    = optimizer
        self.loss_fn      = loss_fn
        self.device       = torch.device(device)
        self.window_size  = 1
        self.ckpt_dir     = ckpt_dir
        self.use_spectral_loss = use_spectral_loss
        self.spec_weight = spec_weight
        self.use_residual_supervision = use_residual_supervision
        self.res_weight = res_weight
        os.makedirs(ckpt_dir, exist_ok=True)

    # ---------------- Checkpoint methods ----------------
    def save_checkpoint(self, epoch, best=False):
        ckpt = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
            # 每隔 10 个 epoch 存一次
        if epoch % 10 == 0:
            fname = f"model_epoch{epoch}.pt"
            torch.save(ckpt, os.path.join(self.ckpt_dir, fname))
        if best:
            torch.save(self.model.state_dict(), os.path.join(self.ckpt_dir, "model_best.pt"))

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        print(f" Loaded checkpoint from {path} (epoch {ckpt['epoch']})")
        return ckpt['epoch']


    def _train_one_epoch(self):
        self.model.train()
        sum_mse = sum_rel = 0.0
        count = 0
        loop = tqdm(self.train_loader, desc='Training', leave=False)

        for x_batch, y_batch in loop:
            x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)

            # 1) 基础预测
            self.optimizer.zero_grad()
            preds = self.model(x_batch)              # [B, Nx] 或 [B, Nx, 1]

            # 2) MSE
            loss = self.loss_fn(preds, y_batch)

            # 3) 频谱损失（可选）
            if self.use_spectral_loss:
                loss_spec = spectral_aux_loss(preds, y_batch)
                loss = loss + self.spec_weight * loss_spec

            # 4) 残差监督（可选）：u_base = 输入最后一帧 u_t
            if self.use_residual_supervision:
                # x_batch 形状通常是 [B, W, Nx]；如果是 [B, Nx]，就直接当 u_base
                if x_batch.dim() == 3:
                    u_base = x_batch[:, -1, :]                      # [B, Nx]
                else:
                    u_base = x_batch                                # [B, Nx]
                res_pred = preds - u_base
                res_true = y_batch - u_base
                loss_res = F.mse_loss(res_pred, res_true)
                loss = loss + self.res_weight * loss_res

            # 5) 反传更新
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)  # 稳定点
            self.optimizer.step()

            # 6) 统计曲线（仍用原来的 MSE/RelL2）
            sum_mse, sum_rel, count = _accumulate_batch_metrics(preds, y_batch, sum_mse, sum_rel, count)
            loop.set_postfix(loss=float(loss.detach().cpu()))
        return sum_mse / count, sum_rel / count


    def evaluate(self):
        self.model.eval()
        sum_mse = sum_rel = 0.0
        count = 0
        loop = tqdm(self.test_loader, desc='Evaluating', leave=False)
        with torch.no_grad():
            for x_batch, y_batch in loop:
                x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                preds = self.model(x_batch)
                sum_mse, sum_rel, count = _accumulate_batch_metrics(preds, y_batch, sum_mse, sum_rel, count)
                loop.set_postfix(mse=sum_mse/max(count,1))
        return sum_mse / count, sum_rel / count

    # ---------------- Fit ----------------
    def fit(self, epochs: int):
        best_loss = float("inf")
        for epoch in range(1, epochs + 1):
            print(f"Epoch {epoch}/{epochs}")

            train_mse, train_rel = self._train_one_epoch()
            test_mse, test_rel   = self.evaluate()

            print(f"Train MSE: {train_mse:.6f} | Train RelL2: {train_rel:.6f} | "
                  f"Test MSE: {test_mse:.6f} | Test RelL2: {test_rel:.6f}")

            # 保存 checkpoint
            self.save_checkpoint(epoch, best=(test_mse < best_loss))
            if test_mse < best_loss:
                best_loss = test_mse

            # 记录到 wandb
            wandb.log({
                "epoch": epoch,
                "train/mse": train_mse,
                "train/rel_l2": train_rel,
                "test/mse": test_mse,
                "test/rel_l2": test_rel
            })
