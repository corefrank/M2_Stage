import os
import torch
from tqdm import tqdm
import torch.nn.functional as F
import wandb

class RelativeL2Loss(torch.nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        B = pred.shape[0]
        diff = (pred - target).reshape(B, -1)
        tgt  = target.reshape(B, -1)
        diff_norm = torch.linalg.norm(diff, ord=2, dim=1)
        tgt_norm  = torch.linalg.norm(tgt,  ord=2, dim=1)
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
                 device='cpu', ckpt_dir="checkpoints"):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.test_loader  = test_loader
        self.dataset      = dataset
        self.optimizer    = optimizer
        self.loss_fn      = loss_fn
        self.device       = torch.device(device)
        self.window_size  = 1
        self.ckpt_dir     = ckpt_dir
        os.makedirs(ckpt_dir, exist_ok=True)

    # ✨ NEW: 让 target 与 preds 对齐（按长度整除因子下采样）
    @torch.no_grad()
    def _align_target_len(self, preds: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        preds: [B, N_pred], y: [B, N_y]
        若 N_y != N_pred, 则用等间隔抽样把 y 下采样成 N_pred。
        假设 N_y 是 N_pred 的整数倍（比如 1024 -> 256）。
        """
        Ny = y.size(-1)
        Np = preds.size(-1)
        if Ny == Np:
            return y
        assert Ny % Np == 0, f"Target length {Ny} must be divisible by preds length {Np}"
        factor = Ny // Np
        return y[..., ::factor].contiguous()
    def _split_batch(self, batch):
        if isinstance(batch, (tuple, list)):
            if len(batch) == 3:
                x, y, time = batch
                return x, y, time
            elif len(batch) == 2:
                x, y = batch
                return x, y, None
        # 兜底：只给了 x
        return batch, None, None

    # NEW: 统一前向，能自动把 time 喂给 ScOT（use_conditioning=True）
    def _forward_model(self, x, time=None):
        # ScOT/Poseidon: forward(pixel_values=x, time=time)
        if time is not None:
            try:
                return self.model(x, time=time)  # ScOT
            except TypeError:
                # 模型不接受 time（比如 FNO）
                pass
        return self.model(x)  # FNO 或普通模型
    # ---------------- Checkpoint methods ----------------
    def save_checkpoint(self, epoch, best=False):
        ckpt = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        fname = f"model_epoch{epoch}.pt"
        torch.save(ckpt, os.path.join(self.ckpt_dir, fname))
        if best:
            torch.save(self.model.state_dict(), os.path.join(self.ckpt_dir, "model_best.pt"))

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        print(f"Loaded checkpoint from {path} (epoch {ckpt['epoch']})")
        return ckpt['epoch']

    def _unwrap_preds(self, out):
        """统一拿出预测张量：兼容 FNO(直接张量) 和 ScOT(ScOTOutput 或含 .output)。"""
        if hasattr(out, "output"):         # ScOTOutput / dataclass
            return out.output
        if isinstance(out, (tuple, list)): # 有些模型返回 (pred, ...)
            return out[0]
        return out                          # 直接是 tensor（FNO）

    def _train_one_epoch(self):
        self.model.train()
        sum_mse = sum_rel = 0.0
        count = 0
        loop = tqdm(self.train_loader, desc='Training', leave=False)
        for batch in loop:
            x_batch, y_batch, time_batch = self._split_batch(batch)
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            time_batch = (time_batch.to(self.device) if time_batch is not None else None)

            self.optimizer.zero_grad()
            out   = self._forward_model(x_batch, time=time_batch)
            preds = self._unwrap_preds(out)
            y_aligned = self._align_target_len(preds, y_batch)
            loss = self.loss_fn(preds, y_aligned)
            loss.backward()
            self.optimizer.step()

            sum_mse, sum_rel, count = _accumulate_batch_metrics(
                preds, y_aligned, sum_mse, sum_rel, count
            )
            loop.set_postfix(loss=loss.item())
        return sum_mse / count, sum_rel / count

    def evaluate(self):
        self.model.eval()
        sum_mse = sum_rel = 0.0
        count = 0
        loop = tqdm(self.test_loader, desc='Evaluating', leave=False)
        with torch.no_grad():
            for batch in loop:
                x_batch, y_batch, time_batch = self._split_batch(batch)
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                time_batch = (time_batch.to(self.device) if time_batch is not None else None)

                out   = self._forward_model(x_batch, time=time_batch)
                preds = self._unwrap_preds(out)
                y_aligned = self._align_target_len(preds, y_batch)

                sum_mse, sum_rel, count = _accumulate_batch_metrics(
                    preds, y_aligned, sum_mse, sum_rel, count
                )
                loop.set_postfix(mse=sum_mse / max(count, 1))
        return sum_mse / count, sum_rel / count


    def fit(self, epochs: int):
        best_loss = float("inf")
        for epoch in range(1, epochs + 1):
            print(f"Epoch {epoch}/{epochs}")

            train_mse, train_rel = self._train_one_epoch()
            test_mse, test_rel   = self.evaluate()

            print(f"Train MSE: {train_mse:.6f} | Train RelL2: {train_rel:.6f} | "
                  f"Test MSE: {test_mse:.6f} | Test RelL2: {test_rel:.6f}")

            self.save_checkpoint(epoch, best=(test_mse < best_loss))
            if test_mse < best_loss:
                best_loss = test_mse

            wandb.log({
                "epoch": epoch,
                "train/mse": train_mse,
                "train/rel_l2": train_rel,
                "test/mse": test_mse,
                "test/rel_l2": test_rel
            })
