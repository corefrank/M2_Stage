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
        print(f"✅ Loaded checkpoint from {path} (epoch {ckpt['epoch']})")
        return ckpt['epoch']

    # ---------------- Training helpers ----------------
    def _train_one_epoch(self):
        self.model.train()
        sum_mse = sum_rel = 0.0
        count = 0
        loop = tqdm(self.train_loader, desc='Training', leave=False)
        for x_batch, y_batch in loop:
            x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
            self.optimizer.zero_grad()
            preds = self.model(x_batch)
            loss = self.loss_fn(preds, y_batch)
            loss.backward()
            self.optimizer.step()
            sum_mse, sum_rel, count = _accumulate_batch_metrics(preds, y_batch, sum_mse, sum_rel, count)
            loop.set_postfix(loss=loss.item())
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



# ========================
# Variable-horizon evaluation (Scenario A & B)
# ========================

@torch.no_grad()
def _build_input_from_state(dataset, u_t: torch.Tensor):
    """
    Given a raw state tensor u_t from dataset storage, build the model input tensor.
    Handles two common cases seen in this project:
      (A) 2D dataset with coords channels X,Y  -> input: [3, H, W] = [u_t, X, Y]
      (B) 1D dataset with window_size > 0     -> input: [window_size, Nx] using past frames
    For (B) we cannot reconstruct window from a single u_t; callers must pass a stacked window.
    So this helper only covers (A). For (B), build window outside and pass directly to the model.
    """
    # 2D case detected by presence of X and Y coordinate tensors
    if hasattr(dataset, 'X') and hasattr(dataset, 'Y'):
        X = dataset.X.squeeze(0).to(u_t.device)  # [H, W]
        Y = dataset.Y.squeeze(0).to(u_t.device)  # [H, W]
        x_in = torch.stack([u_t, X, Y], dim=0)   # [3, H, W]
        return x_in
    # otherwise, we assume caller already prepared correct input
    return u_t


class VariableHorizonEvaluator:
    """
    Plug-and-play evaluator for Scenario A and B.
    Works with datasets that expose a full trajectory tensor:
      - 2D: dataset.u  -> shape [N, T, H, W]
      - 1D: dataset.tensor or dataset.u -> shape [N, T, Nx]
    The model is assumed one-step: f(u_t, coords?) -> u_{t+1}.
    For jumps Δt>1 we do iterative rollout.
    """
    def __init__(self, model, dataset, device='cuda'):
        self.model = model
        self.dataset = dataset
        self.device = torch.device(device)

        # detect storage name
        if hasattr(dataset, 'u'):
            self.U = dataset.u            # [N, T, ...]
        elif hasattr(dataset, 'tensor'):
            self.U = dataset.tensor       # [N, T, ...]
        else:
            raise AttributeError("Dataset must expose full trajectories as `u` or `tensor`.")

        # meta
        self.N = self.U.shape[0]
        self.T = self.U.shape[1]

        # 2D or 1D flags
        self.is_2d = (self.U.dim() == 4)   # [N,T,H,W]
        self.is_1d = (self.U.dim() == 3)   # [N,T,Nx]

        # optional window_size for 1D
        self.window_size = getattr(dataset, 'window_size', 1)

    @staticmethod
    def rel_l2(pred, target, eps=1e-8):
        num = torch.linalg.vector_norm(pred - target).pow(2)
        den = torch.linalg.vector_norm(target).pow(2) + eps
        return (num / den).item()

    def _one_step_pred(self, u_t):
        """
        One-step prediction wrapper that adapts shapes to model's expected channel-first format.
        """
        if self.is_2d:
            x_in = _build_input_from_state(self.dataset, u_t)    # [3,H,W] or [1,H,W] if coords inside model
            x_in = x_in.unsqueeze(0)                             # [B=1, C, H, W]
            y_hat = self.model(x_in)                             # [1, 1, H, W] (ideally)
            return y_hat.squeeze(0).squeeze(0)                   # [H, W]
        else:
            # 1D: expect window input [window_size, Nx]; here we only have u_t (single frame),
            # so we treat it as window_size==1 rollout.
            x_in = u_t.unsqueeze(0).unsqueeze(0)                 # [1, 1, Nx]
            y_hat = self.model(x_in)                             # [1, 1, Nx] or [1, Nx]
            if y_hat.dim() == 3:
                return y_hat.squeeze(0).squeeze(0)               # [Nx]
            return y_hat.squeeze(0)                               # [Nx]

    def rollout(self, u_start, jump_dt: int):
        """
        Iterate one-step model for jump_dt steps.
        u_start: [H,W] for 2D or [Nx] for 1D
        return: predicted state after jump_dt
        """
        u = u_start.clone().to(self.device)
        for _ in range(int(jump_dt)):
            u = self._one_step_pred(u)
        return u

    @torch.no_grad()
    def scenario_a(self, allowed_dts=(1,2,5,10,20,200)):
        """
        Start at t=1 (index 0 if zero-based), evaluate jumps Δt in allowed_dts for all trajectories.
        Uses iterative rollout for Δt>1.
        Returns: dict {dt: {'rel_l2': mean, 'mse': mean}}
        """
        results = {}
        for dt in allowed_dts:
            rels, mses = [], []
            for i in range(self.N):
                # start from t=0
                u0 = self.U[i, 0].to(self.device)
                tgt_t = min(0 + dt, self.T - 1)
                u_target = self.U[i, tgt_t].to(self.device)

                u_pred = self.rollout(u0, dt)

                rel = self.rel_l2(u_pred, u_target)
                mse = F.mse_loss(u_pred, u_target).item()
                rels.append(rel); mses.append(mse)

            results[int(dt)] = {
                'rel_l2': float(sum(rels)/len(rels)),
                'mse': float(sum(mses)/len(mses)),
            }
        return results

    @torch.no_grad()
    def scenario_b(self, max_pairs_per_traj=None):
        """
        Evaluate on every pair (t, t+Δt) across the dataset (or a random subset per trajectory).
        Returns: dict mapping dt -> {'rel_l2': mean, 'mse': mean, 'count': K}
        """
        from collections import defaultdict
        sums = defaultdict(lambda: {'rel':0.0,'mse':0.0,'cnt':0})

        for i in range(self.N):
            # optional subsampling for speed
            if max_pairs_per_traj is None:
                t_indices = range(self.T-1)
            else:
                import random
                t_indices = sorted(random.sample(range(self.T-1), k=min(max_pairs_per_traj, self.T-1)))

            for t in t_indices:
                u_t = self.U[i, t].to(self.device)
                for t2 in range(t+1, self.T):
                    dt = t2 - t

                    # rollout dt steps
                    u_pred = self.rollout(u_t, dt)
                    u_target = self.U[i, t2].to(self.device)

                    rel = self.rel_l2(u_pred, u_target)
                    mse = F.mse_loss(u_pred, u_target).item()

                    entry = sums[int(dt)]
                    entry['rel'] += rel
                    entry['mse'] += mse
                    entry['cnt'] += 1

        # aggregate
        results = {}
        for dt, d in sums.items():
            if d['cnt'] == 0:
                continue
            results[int(dt)] = {
                'rel_l2': d['rel']/d['cnt'],
                'mse': d['mse']/d['cnt'],
                'count': d['cnt'],
            }
        return results


# ------------------------
# Optional plotting helpers
# ------------------------
def plot_scenario_curves(results_a: dict, results_b: dict=None, save_path=None):
    """
    Plot Δt vs RelL2 for Scenario A (and B if provided).
    """
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print("matplotlib not available:", e)
        return

    dts = sorted(results_a.keys())
    ya = [results_a[d]['rel_l2'] for d in dts]

    plt.figure()
    plt.plot(dts, ya, marker='o', label='Scenario A')
    if results_b is not None and len(results_b) > 0:
        dtsb = sorted(results_b.keys())
        yb = [results_b[d]['rel_l2'] for d in dtsb]
        plt.plot(dtsb, yb, marker='s', label='Scenario B')
    plt.xlabel('Δt')
    plt.ylabel('Relative L2')
    plt.xscale('log', base=10)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    plt.close()
