from tqdm import tqdm 
import wandb
import torch
import os
class Trainer:
    """
    Encapsulates model training and evaluation.

    Args:
        model (nn.Module): model to train
        train_loader (DataLoader): training data loader
        test_loader (DataLoader): test/validation data loader
        dataset (Dataset_NS): full dataset, needed for autoregressive eval
        optimizer (Optimizer): optimizer for training
        loss_fn (nn.Module): loss function
        device (torch.device or str): computation device
    """
    def __init__(self, model, train_loader, test_loader, dataset, optimizer, loss_fn, device='cpu'):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.test_loader  = test_loader
        self.dataset      = dataset
        self.optimizer    = optimizer
        self.loss_fn    = loss_fn
        self.device       = torch.device(device)
        self.window_size = 1
   

    def _train_one_epoch(
        self,
        is_last_epoch: bool = False,
        ckpt_dir: str | None = None,
        ckpt_name: str = "model_last.pt"
    ) -> float:
        self.model.train()
        total_loss = 0.0
        loop = tqdm(self.train_loader, desc='Training', leave=False)
        for x_batch, y_batch in loop:
            x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
            self.optimizer.zero_grad()

            preds = self.model(x_batch)
            loss = self.loss_fn(preds, y_batch)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item() * x_batch.size(0)
            loop.set_postfix(loss=loss.item())

        epoch_loss = total_loss / len(self.train_loader.dataset)
        if is_last_epoch and ckpt_dir is not None:
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(ckpt_dir, ckpt_name)
            torch.save(
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "loss": epoch_loss,
                },
                ckpt_path
            )
            # 你也可以在这里打印或用 wandb 记录 ckpt_path

        return epoch_loss

    def evaluate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        loop = tqdm(self.test_loader, desc='Evaluating', leave=False)
        with torch.no_grad():
            for x_batch, y_batch in loop:
                x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                preds = self.model(x_batch)
                loss = self.loss_fn(preds, y_batch)
                total_loss += loss.item() * x_batch.size(0)
                loop.set_postfix(loss=loss.item())
        return total_loss / len(self.test_loader.dataset)

    def evaluate_autoregressive(self, rollout_steps: int=1) -> float:
        """
        Perform autoregressive evaluation over the test dataset.
        For each simulation and valid start index, roll the model forward
        `rollout_steps` times, feeding its own predictions back as inputs.
        Returns the average MSE per element across all rollouts.
        """
        self.model.eval()
        total_loss = 0.0
        loop = tqdm(range(self.num_sims), desc='Evaluating autoregressively', leave=False)
        total_count = 0
        with torch.no_grad():
            num_sims, T, Nx = self.dataset.tensor.shape
            for sim in loop:
                for t0 in range(T - self.window_size - rollout_steps):
                    # initial window
                    input_seq = self.dataset.tensor[sim, t0:t0 + self.window_size]
                    input_seq = input_seq.unsqueeze(0).to(self.device)  # (1, window_size, Nx)
                    # ground truth for rollout
                    true_rollout = self.dataset.tensor[
                        sim, 
                        t0 + self.window_size : t0 + self.window_size + rollout_steps
                    ].to(self.device)  # (rollout_steps, Nx)

                    preds = []
                    for step in range(rollout_steps):
                        out = self.model(input_seq)  # (1, Nx)
                        preds.append(out.squeeze(0))  # (Nx,)
                        # slide window: drop oldest, append new
                        out_unsq = out.unsqueeze(1)  # (1,1,Nx)
                        input_seq = torch.cat([input_seq[:, 1:, :], out_unsq], dim=1)

                    preds = torch.stack(preds, dim=0)  # (rollout_steps, Nx)
                    # compute 
                    total_loss += self.loss_fn(preds, true_rollout).item()
                    total_count += rollout_steps * Nx
        return total_loss / total_count
    
    def fit(self, epochs: int, ckpt_dir: str | None = None, ckpt_name: str = "model_last.pt"):
        for epoch in range(1, epochs + 1):
            print(f"Epoch {epoch}/{epochs}")
            # 把“是否最后一个 epoch”的标记传入
            train_loss = self._train_one_epoch(
                is_last_epoch=(epoch == epochs),
                ckpt_dir=ckpt_dir,
                ckpt_name=ckpt_name
            )
            test_loss  = self.evaluate()
            print(f"Train Loss: {train_loss:.6f} | Test Loss: {test_loss:.6f}")

            wandb.log({
                "train_loss": train_loss,
                "test_loss": test_loss
            },step=epoch)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            return self.model(x)