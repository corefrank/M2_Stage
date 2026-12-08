# trainer_fullseq.py
import os
import math
import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

try:
    import wandb
    _use_wandb = True
except Exception:
    _use_wandb = False


# --------- 序列版：相对 L2（对整段时间 + 空间一起计算）---------
class RelativeL2LossSeq(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred, target: [B, T, 1, H, W]
        先按 batch 逐条 flatten 到 [B, T*H*W]，再按样本计算相对 L2，最后取 batch 平均
        """
        B = pred.shape[0]
        diff = (pred - target).reshape(B, -1)
        tgt  = target.reshape(B, -1)
        diff_norm = torch.linalg.norm(diff, ord=2, dim=1)          # [B]
        tgt_norm  = torch.linalg.norm(tgt,  ord=2, dim=1)          # [B]
        rel = diff_norm / (tgt_norm + self.eps)                    # [B]
        return rel.mean()


def _accumulate_seq_metrics_weighted(preds, targets, sum_mse, sum_rel, count_mse_elems, count_rel_samples, eps=1e-8):
    """
    累积器（修复“批内样本权重”问题）：
    - 对序列 [B, T, 1, H, W] 的 MSE：按“真实元素数”加权（B*T*H*W）
    - 对 RelL2：仍按“样本数 B”做简单平均
    返回：
      sum_mse, sum_rel, count_mse_elems, count_rel_samples
    """
    B = preds.shape[0]
    # ---- MSE：对所有元素的均值；加权累计用“总元素数”
    mse_batch = F.mse_loss(preds, targets, reduction='mean').item()
    elems_per_sample = preds[0].numel()   # T*1*H*W
    sum_mse += mse_batch * (B * elems_per_sample)
    count_mse_elems += (B * elems_per_sample)

    # ---- RelL2：按样本平均
    diff = (preds - targets).reshape(B, -1)
    tgt  = targets.reshape(B, -1)
    diff_norm = torch.linalg.norm(diff, ord=2, dim=1)      # [B]
    tgt_norm  = torch.linalg.norm(tgt,  ord=2, dim=1)      # [B]
    rel_batch = (diff_norm / (tgt_norm + eps)).mean().item()
    sum_rel  += rel_batch * B
    count_rel_samples += B

    return sum_mse, sum_rel, count_mse_elems, count_rel_samples


class TrainerFullSeq:
    """
    整序列训练/评估（无“历史窗”、无 Δt，一次输入整条样本的前 T_in 帧）：
      - 训练监督：在 t_in 上做 seq2seq（pred: [B,T_in,1,H,W] 对齐 u_all[:,:T_in]）
      - 插值评估：同训练（t_in）
      - 外推评估：在 query_ts = t_all[:, T_in:] 上预测，对齐 u_all[:, T_in:]
      - 额外：test 阶段计算 Δt=1 的 one-step MSE（基于 test_loader）
    """
    def __init__(
        self,
        model,
        train_loader,
        test_loader,
        optimizer,
        device='cuda',
        loss_fn=None,                         # 默认 MSE（序列）
        ckpt_dir="checkpoints",
        model_name="fno_contiformer_fullseq",
        use_amp=True,
        save_best_by="extrap_mse",           # 'interp_mse' 或 'extrap_mse'
        lambda_last: float = 0.0,            # 可选：last-step 加权（对齐 one-step）
        eval_extrap_every: int = 1,          # 外推评估的频率（每 N 个 epoch 评一次）
    ):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.test_loader  = test_loader
        self.optimizer    = optimizer
        self.device       = torch.device(device)
        self.ckpt_dir     = ckpt_dir
        self.model_name   = model_name
        self.use_amp      = use_amp and torch.cuda.is_available()
        self.scaler       = GradScaler(enabled=self.use_amp)
        self.save_best_by = save_best_by
        self.lambda_last  = float(lambda_last)
        self.eval_extrap_every = max(1, int(eval_extrap_every))

        os.makedirs(self.ckpt_dir, exist_ok=True)

        # 损失函数（序列版 MSE 为默认；也可传 RelativeL2LossSeq 作为次要指标）
        self.loss_fn = loss_fn if loss_fn is not None else nn.MSELoss(reduction='mean')

    # ----------------- 训练一个 epoch（仅在 t_in 上监督） -----------------
    def _train_one_epoch(self):
        self.model.train()
        sum_mse = sum_rel = 0.0
        count_mse_elems = 0
        count_rel_samples = 0

        loop = tqdm(self.train_loader, desc="Training", leave=False)
        for batch in loop:
            # 批数据来自 Dataset_NS2D_FullSeq_NoWindow
            # x_seq: [B, T_in, 3, H, W]
            # t_in : [B, T_in]
            # u_all: [B, T_total, 1, H, W]
            x_seq = batch['x_seq'].to(self.device, non_blocking=True)
            t_in  = batch['t_in'].to(self.device, non_blocking=True)
            u_all = batch['u_all'].to(self.device, non_blocking=True)

            # 监督目标：前 T_in 段
            target = u_all[:, :t_in.size(1)]             # [B, T_in, 1, H, W]

            self.optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=self.use_amp):
                preds = self.model(x_seq, t_seq=t_in)    # [B, T_in, 1, H, W]
                loss_all  = self.loss_fn(preds, target)
                if self.lambda_last > 0:
                    loss_last = F.mse_loss(preds[:, -1], target[:, -1], reduction='mean')
                    loss = (1.0 - self.lambda_last) * loss_all + self.lambda_last * loss_last
                else:
                    loss = loss_all

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            # 统计训练指标（MSE + RelL2）——MSE 按真实元素数加权
            sum_mse, sum_rel, count_mse_elems, count_rel_samples = _accumulate_seq_metrics_weighted(
                preds, target, sum_mse, sum_rel, count_mse_elems, count_rel_samples
            )
            loop.set_postfix(loss=float(loss.detach()))

        avg_mse = sum_mse / max(count_mse_elems, 1)
        avg_rel = sum_rel / max(count_rel_samples, 1)
        return (avg_mse, avg_rel)

    # ----------------- 插值评估（在 t_in 上评） -----------------
    @torch.no_grad()
    def evaluate_interpolation(self, loader):
        self.model.eval()
        sum_mse = sum_rel = 0.0
        count_mse_elems = 0
        count_rel_samples = 0

        loop = tqdm(loader, desc="Eval-Interp", leave=False)
        for batch in loop:
            x_seq = batch['x_seq'].to(self.device, non_blocking=True)
            t_in  = batch['t_in'].to(self.device, non_blocking=True)
            u_all = batch['u_all'].to(self.device, non_blocking=True)

            target = u_all[:, :t_in.size(1)]             # [B, T_in, 1, H, W]
            with autocast(enabled=self.use_amp):
                preds = self.model(x_seq, t_seq=t_in)    # [B, T_in, 1, H, W]

            sum_mse, sum_rel, count_mse_elems, count_rel_samples = _accumulate_seq_metrics_weighted(
                preds, target, sum_mse, sum_rel, count_mse_elems, count_rel_samples
            )
            loop.set_postfix(mse=sum_mse/max(count_mse_elems,1))

        avg_mse = sum_mse / max(count_mse_elems, 1)
        avg_rel = sum_rel / max(count_rel_samples, 1)
        return (avg_mse, avg_rel)

    # ----------------- 外推评估（在 t_all[:, T_in:] 上评） -----------------
    @torch.no_grad()
    def evaluate_extrapolation(self, loader):
        self.model.eval()
        sum_mse = sum_rel = 0.0
        count_mse_elems = 0
        count_rel_samples = 0
        any_extrap = False

        loop = tqdm(loader, desc="Eval-Extrap", leave=False)
        for batch in loop:
            x_seq = batch['x_seq'].to(self.device, non_blocking=True)
            t_in  = batch['t_in'].to(self.device, non_blocking=True)
            u_all = batch['u_all'].to(self.device, non_blocking=True)
            t_all = batch['t_all'].to(self.device, non_blocking=True)

            B, Tin = t_in.shape
            Ttot   = t_all.shape[1]
            if Ttot <= Tin:
                continue

            query_ts = t_all[:, Tin:]                    # [B, T_out]
            target   = u_all[:, Tin:]                    # [B, T_out, 1, H, W]
            with autocast(enabled=self.use_amp):
                preds = self.model(x_seq, t_seq=t_in, query_ts=query_ts)  # [B, T_out, 1, H, W]

            sum_mse, sum_rel, count_mse_elems, count_rel_samples = _accumulate_seq_metrics_weighted(
                preds, target, sum_mse, sum_rel, count_mse_elems, count_rel_samples
            )
            any_extrap = True
            loop.set_postfix(mse=sum_mse/max(count_mse_elems,1))

        if not any_extrap:
            return float('nan'), float('nan')

        avg_mse = sum_mse / max(count_mse_elems, 1)
        avg_rel = sum_rel / max(count_rel_samples, 1)
        return (avg_mse, avg_rel)

    # ----------------- Δt=1 的 one-step 评估（基于 test/val loader） -----------------
    @torch.no_grad()
    def evaluate_onestep(self, loader):
        """
        基于每个 batch 的 t_in，取“单位时间步” Δt_unit（默认用相邻差值的均值/最后一个差值），
        在 t_last + Δt_unit 上预测一帧，与 u_all[:, T_in] 对齐。
        若某样本不存在该目标帧（T_total <= T_in），则跳过该样本。
        """
        self.model.eval()
        sum_mse = sum_rel = 0.0
        count_mse_elems = 0
        count_rel_samples = 0

        loop = tqdm(loader, desc="Eval-OneStep(dt=1)", leave=False)
        for batch in loop:
            x_seq = batch['x_seq'].to(self.device, non_blocking=True)   # [B,Tin,3,H,W]
            t_in  = batch['t_in'].to(self.device, non_blocking=True)    # [B,Tin]
            u_all = batch['u_all'].to(self.device, non_blocking=True)   # [B,Ttot,1,H,W]
            t_all = batch['t_all'].to(self.device, non_blocking=True)   # [B,Ttot]

            B, Tin = t_in.shape
            Ttot   = t_all.shape[1]
            # 目标索引帧：Tin（即 t_in 的“下一帧”）
            if Ttot <= Tin:
                continue  # 本 batch 全部没有 one-step 目标

            # 估计每个样本的单位步长（若等间隔，直接取 t_in[:,1]-t_in[:,0]；否则取最后一段）
            if Tin >= 2:
                dt_unit = (t_in[:, 1:] - t_in[:, :-1]).mean(dim=1, keepdim=True)  # [B,1]
            else:
                # 只有 1 帧的极端情况，回退成 t_all 的前两点差
                dt_unit = (t_all[:, 1:2] - t_all[:, 0:1])

            t_last = t_in[:, -1:].float()                # [B,1]
            query_ts = t_last + dt_unit                  # [B,1]

            with autocast(enabled=self.use_amp):
                preds_1 = self.model(x_seq, t_seq=t_in, query_ts=query_ts)  # [B,1,1,H,W]

            target_1 = u_all[:, Tin:Tin+1]               # [B,1,1,H,W]

            # 只累计“有效”的样本（Ttot > Tin）
            # 由于我们已在上面整体判断，本 batch 整体有效；如需逐样本过滤可进一步掩码。
            sum_mse, sum_rel, count_mse_elems, count_rel_samples = _accumulate_seq_metrics_weighted(
                preds_1, target_1, sum_mse, sum_rel, count_mse_elems, count_rel_samples
            )

            loop.set_postfix(mse=sum_mse/max(count_mse_elems,1))

        if count_mse_elems == 0:
            return float('nan'), float('nan')

        avg_mse = sum_mse / count_mse_elems
        avg_rel = sum_rel / count_rel_samples
        return (avg_mse, avg_rel)

    # ----------------- 保存/加载 -----------------
    def _save_ckpt(self, tag: str, epoch: int, **extras):
        ckpt_full = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        ckpt_full.update(extras)
        if self.use_amp:
            ckpt_full['scaler_state_dict'] = self.scaler.state_dict()
        path = os.path.join(self.ckpt_dir, f"{self.model_name}_{tag}.pt")
        torch.save(ckpt_full, path)

    # ----------------- 主训练循环 -----------------
    def fit(self, epochs: int):
        best_metric = float("inf")
        best_epoch  = -1

        for epoch in range(1, epochs + 1):
            print(f"Epoch {epoch}/{epochs}")

            train_mse, train_rel = self._train_one_epoch()
            interp_mse, interp_rel = self.evaluate_interpolation(self.test_loader)

            # 外推评估可降低频率
            if (epoch % self.eval_extrap_every) == 0:
                extra_mse,  extra_rel  = self.evaluate_extrapolation(self.test_loader)
            else:
                extra_mse, extra_rel = float('nan'), float('nan')

            # Δt=1 one-step 评估（在 test/val 上）
            one_mse, one_rel = self.evaluate_onestep(self.test_loader)

            # 选择用哪个指标当作“最佳”
            if self.save_best_by == "extrap_mse":
                key_metric = extra_mse if not math.isnan(extra_mse) else interp_mse
                select_tag = "extrap_mse" if not math.isnan(extra_mse) else "interp_mse(fallback)"
            else:  # "interp_mse"
                key_metric = interp_mse
                select_tag = "interp_mse"

            # 记录
            msg = (f"[Train] MSE={train_mse:.6f} RelL2={train_rel:.6f} | "
                   f"[Interp] MSE={interp_mse:.6f} RelL2={interp_rel:.6f} | "
                   f"[Extrap] MSE={extra_mse:.6f} RelL2={extra_rel:.6f} | "
                   f"[OneStep Δt=1] MSE={one_mse:.6f} RelL2={one_rel:.6f} | "
                   f"[Select best by] {select_tag}={key_metric:.6f}")
            print(msg)

            if _use_wandb:
                log_dict = {
                    "epoch": epoch,
                    "train/mse": train_mse, "train/rel_l2": train_rel,
                    "interp/mse": interp_mse, "interp/rel_l2": interp_rel,
                    "extrap/mse": extra_mse,  "extrap/rel_l2": extra_rel,
                    "onestep/mse": one_mse,   "onestep/rel_l2": one_rel,
                    "select_best_by": select_tag,
                }
                try:
                    wandb.log(log_dict)
                except Exception:
                    pass

            # 保存 best
            if key_metric < best_metric:
                best_metric = key_metric
                best_epoch  = epoch
                self._save_ckpt("best", epoch, best_metric=best_metric, save_best_by=self.save_best_by)

        # === 训练结束：总是保存“最后一个 epoch”的 checkpoint ===
        self._save_ckpt("last", epochs, best_metric=best_metric, best_epoch=best_epoch, save_best_by=self.save_best_by)
        print(f"[✓] Best epoch: {best_epoch} ({self.save_best_by}={best_metric:.6f}) | Saved last at epoch {epochs}")
