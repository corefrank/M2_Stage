import os
import torch
from torch import nn
from tqdm import tqdm
import torch.nn.functional as F
import wandb
from torch.cuda.amp import autocast, GradScaler

class RelativeL2Loss(nn.Module):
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
    def __init__(
        self, model, train_loader, test_loader, dataset, optimizer, loss_fn,
        device='cpu', ckpt_dir="checkpoints", model_name="model", use_amp=False,
        use_semigroup=False, lambda_semigroup=0.1,

        semigroup_start_epoch: int = None,
        semigroup_ratio: float = 0.25,       # 只对该比例样本计算 semigroup（0~1]
        semigroup_every_k_steps: int = 2     # 每隔 k 个 step 才计算一次 semigroup（>=1）
    ):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.test_loader  = test_loader
        self.dataset      = dataset
        self.optimizer    = optimizer
        self.loss_fn      = loss_fn
        self.device       = torch.device(device)
        self.ckpt_dir     = ckpt_dir
        self.model_name   = model_name
        self.use_amp      = use_amp and torch.cuda.is_available()
        self.scaler       = GradScaler(enabled=self.use_amp)
        self.use_semigroup_base = use_semigroup
        self.lambda_semigroup   = float(lambda_semigroup)
        self.semigroup_start_epoch = semigroup_start_epoch
        self.semigroup_ratio       = float(max(0.0, min(1.0, semigroup_ratio)))
        self.semigroup_every_k_steps = max(1, int(semigroup_every_k_steps))
        os.makedirs(ckpt_dir, exist_ok=True)

        # 运行期开关（随 epoch 切换）
        self.use_semigroup_now = self.use_semigroup_base

    # ---------- 时间感知的辅助函数 ----------
    @torch.no_grad()
    def _roll_hist_with_pred(self, x_hist, t_hist, u_new, dt1):
        """
        用预测 u_new 替换历史窗的最后一帧（右侧），并把时间也滚动：
          x_hist: [B, W, 3, H, W]
          t_hist: [B, W]
          u_new : [B, 1, H, W]
          dt1   : [B, 1]  (与 x_hist 最后一帧的间隔)
        返回：
          x_next:  [B, W, 3, H, W]
          t_next:  [B, W]
        """
        B, W = t_hist.shape
        last = x_hist[:, -1].clone()       # [B,3,H,W]
        # 更新最后一帧的 u 通道
        last[:, 0:1] = u_new
        # 左移 + 追加
        x_next = torch.cat([x_hist[:, 1:], last.unsqueeze(1)], dim=1)

        t_last = t_hist[:, -1:].to(u_new.dtype)
        t_new  = t_last + dt1.to(u_new.dtype)      # [B,1]
        t_next = torch.cat([t_hist[:, 1:], t_new], dim=1)
        return x_next, t_next

    def _unpack_batch(self, batch):
        """
        支持 (x, dt, y, t_hist) 为主；兼容旧格式：
          - (x, dt, y) → 自动构造递增 t_hist（不建议，尽量从 Dataset 返回）
          - (x, y)     → 假设 dt=1 并构造递增 t_hist（仅兜底）
        """
        if isinstance(batch, (list, tuple)):
            if len(batch) == 4:
                x, dt, y, t_hist = batch
                return x, dt, y, t_hist
            elif len(batch) == 3:
                x, dt, y = batch
                B, W = x.shape[0], x.shape[1] if x.dim() == 5 else 1
                # 构造一个“假定顺序”的 t_hist（不建议长期使用）
                t0 = torch.arange(W, device=x.device, dtype=x.dtype).unsqueeze(0).repeat(B, 1)
                return x, dt, y, t0
            elif len(batch) == 2:
                x, y = batch
                B, W = x.shape[0], x.shape[1] if x.dim() == 5 else 1
                dt = torch.ones(B, 1, dtype=x.dtype, device=x.device)
                t0 = torch.arange(W, device=x.device, dtype=x.dtype).unsqueeze(0).repeat(B, 1)
                return x, dt, y, t0
        raise RuntimeError("Batch format not supported. Expect (x,dt,y,t_hist).")
    
    def _save_ckpt_pair(self, tag: str, epoch: int, best_val_loss: float = None):
        ckpt_full = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': best_val_loss
        }
        if self.use_amp:
            ckpt_full['scaler_state_dict'] = self.scaler.state_dict()
        base = f"{self.model_name}_{tag}"
        torch.save(ckpt_full, os.path.join(self.ckpt_dir, f"{base}.pt"))    
    

    # ---- Semigroup（时间一致性） ----
    def _semigroup_loss_timeaware(self, x_hist, t_hist, dt1, dt2, u1_pred=None):
        """
        连续时间半群一致性：
          Φ_{dt1+dt2}(x_hist) ≈ Φ_{dt2}( roll(x_hist, u1=Φ_{dt1}(x_hist)) )
        """
        # Step 1: u1 = Φ_{dt1}(x_hist)
        if u1_pred is None:
            u1 = self.model(x_hist, t_hist=t_hist, dt=dt1, T_total=self.dataset.T)
        else:
            u1 = u1_pred

        # Step 2: 用 u1 滚动历史窗 + 时间，得到 (x2, t2)
        x2, t2 = self._roll_hist_with_pred(x_hist, t_hist, u1, dt1)

        # Step 3: 第二步预测（dt2）
        u12 = self.model(x2, t_hist=t2, dt=dt2, T_total=self.dataset.T)

        # 直接走大步：dt_big
        dt_big = dt1 + dt2
        u_big  = self.model(x_hist, t_hist=t_hist, dt=dt_big, T_total=self.dataset.T)

        return F.mse_loss(u12, u_big)

    def _train_one_epoch(self):
        self.model.train()
        sum_mse = sum_rel = 0.0
        count = 0
        semi_sum = 0.0
        semi_cnt = 0

        loop = tqdm(self.train_loader, desc='Training', leave=False)
        for step, batch in enumerate(loop, start=1):
            x_batch, dt_batch, y_batch, t_hist_batch = self._unpack_batch(batch)
            x_batch      = x_batch.to(self.device)        # [B,W,3,H,W]
            dt_batch     = dt_batch.to(self.device)       # [B,1]
            y_batch      = y_batch.to(self.device)        # [B,1,H,W]
            t_hist_batch = t_hist_batch.to(self.device)   # [B,W]

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.use_amp):
                preds = self.model(x_batch, t_hist=t_hist_batch, dt=dt_batch, T_total=self.dataset.T)
                loss  = self.loss_fn(preds, y_batch)

                # ---- Semigroup（后半程才开 + 限制频率/比例）----
                if self.use_semigroup_now and (x_batch.dim() == 5) and (step % self.semigroup_every_k_steps == 0) and (self.semigroup_ratio > 0):
                    B = x_batch.size(0)
                    k = max(1, int(B * self.semigroup_ratio))
                    idx = torch.randperm(B, device=self.device)[:k]
                    # 子样本
                    x_sg   = x_batch.index_select(0, idx)
                    t_sg   = t_hist_batch.index_select(0, idx)
                    dt1_s  = dt_batch.index_select(0, idx)
                    # 第二步的 dt2 乱序配对
                    idx2   = torch.randperm(k, device=self.device)
                    dt2_s  = dt1_s.index_select(0, idx2)
                    # 复用主前向的 u1（preds 对应 dt1）
                    u1_pred = preds.index_select(0, idx).detach()
                    L_semi  = self._semigroup_loss_timeaware(x_sg, t_sg, dt1_s, dt2_s, u1_pred=u1_pred)
                    loss    = loss + self.lambda_semigroup * L_semi
                else:
                    L_semi = None

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            sum_mse, sum_rel, count = _accumulate_batch_metrics(preds, y_batch, sum_mse, sum_rel, count)

            if L_semi is not None:
                semi_sum += float(L_semi.detach()) * (k if 'k' in locals() else x_batch.size(0))
                semi_cnt += (k if 'k' in locals() else x_batch.size(0))

            loop.set_postfix(loss=float(loss.detach()))
        avg_train_semi = (semi_sum / semi_cnt) if semi_cnt > 0 else None
        return (sum_mse / count, sum_rel / count, avg_train_semi)

    def _call_on_epoch_start(self, dataloader, epoch: int):
        ds = dataloader.dataset
        base = getattr(ds, 'dataset', ds)
        if hasattr(base, 'on_epoch_start'):
            base.on_epoch_start(epoch)

    def evaluate(self, log_semigroup=False):
        self.model.eval()
        sum_mse = sum_rel = 0.0
        count = 0
        semi_accum = 0.0
        semi_count = 0

        loop = tqdm(self.test_loader, desc='Evaluating', leave=False)
        with torch.no_grad():
            for batch in loop:
                x_batch, dt_batch, y_batch, t_hist_batch = self._unpack_batch(batch)
                x_batch      = x_batch.to(self.device)
                dt_batch     = dt_batch.to(self.device)
                y_batch      = y_batch.to(self.device)
                t_hist_batch = t_hist_batch.to(self.device)

                with autocast(enabled=self.use_amp):
                    preds = self.model(x_batch, t_hist=t_hist_batch, dt=dt_batch, T_total=self.dataset.T)

                sum_mse, sum_rel, count = _accumulate_batch_metrics(preds, y_batch, sum_mse, sum_rel, count)

                if log_semigroup and (x_batch.dim() == 5):
                    B = x_batch.size(0)
                    idx = torch.randperm(B, device=self.device)
                    dt2 = dt_batch.index_select(0, idx)
                    L_semi = self._semigroup_loss_timeaware(x_batch, t_hist_batch, dt_batch, dt2, u1_pred=preds)
                    semi_accum += float(L_semi) * B
                    semi_count += B

                loop.set_postfix(mse=sum_mse/max(count,1))

        avg_semi = (semi_accum / semi_count) if (log_semigroup and semi_count > 0) else None
        return (sum_mse / count, sum_rel / count) if avg_semi is None else (sum_mse / count, sum_rel / count, avg_semi)

    def fit(self, epochs: int):
        best_test_mse = float("inf")
        best_epoch    = -1

        for epoch in range(1, epochs + 1):
            print(f"Epoch {epoch}/{epochs}")

            # 让 Dataset 按 epoch 切换 Δt 采样策略（pre/post）
            self._call_on_epoch_start(self.train_loader, epoch)

            # 按 epoch 打开 semigroup
            if self.semigroup_start_epoch is None:
                self.use_semigroup_now = self.use_semigroup_base
            else:
                self.use_semigroup_now = self.use_semigroup_base and (epoch >= self.semigroup_start_epoch)

            train_out = self._train_one_epoch()
            if isinstance(train_out, tuple) and len(train_out) == 3:
                train_mse, train_rel, train_semi = train_out
            else:
                train_mse, train_rel = train_out
                train_semi = None

            # ---- 固定测试集评估 ----
            eval_out = self.evaluate(log_semigroup=False)
            if isinstance(eval_out, tuple) and len(eval_out) == 3:
                test_mse, test_rel, test_semi = eval_out
            else:
                test_mse, test_rel = eval_out
                test_semi = None

            msg = (f"Train MSE: {train_mse:.6f} | Train RelL2: {train_rel:.6f} | "
                   f"Test MSE: {test_mse:.6f} | Test RelL2: {test_rel:.6f}")
            if train_semi is not None:
                msg += f" | Train Semigroup: {train_semi:.6e}"
            if test_semi is not None:
                msg += f" | Test Semigroup: {test_semi:.6e}"
            print(msg)

            # --- wandb 记录 ---
            try:
                log_dict = {
                    "epoch": epoch,
                    "train/mse": train_mse,
                    "train/rel_l2": train_rel,
                    "test/mse": test_mse,
                    "test/rel_l2": test_rel,
                    "semigroup/enabled_now": float(self.use_semigroup_now),
                    "semigroup/lambda": self.lambda_semigroup,
                    "semigroup/ratio": self.semigroup_ratio,
                    "semigroup/every_k_steps": self.semigroup_every_k_steps,
                }
                if train_semi is not None:
                    log_dict["train/semigroup"] = train_semi
                if test_semi is not None:
                    log_dict["test/semigroup"] = test_semi
                wandb.log(log_dict)
            except Exception:
                pass

            if test_mse < best_test_mse:
                best_test_mse = test_mse
                best_epoch    = epoch
                self._save_ckpt_pair(tag="best", epoch=epoch, best_val_loss=best_test_mse)

        print(f"[✓] Best epoch: {best_epoch} (Test MSE={best_test_mse:.6f})")
