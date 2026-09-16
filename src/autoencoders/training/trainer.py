import torch

from autoencoders.training.optimizers import build_optimizer


class Trainer:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device

    def _train_step(self, model, train_loader, optimizer):
        model.train()
        total_loss = 0.0
        # maybe add some bells and wistles here
        # also improve loss tracking and add eval metrics
        for x, _ in train_loader:
            optimizer.zero_grad()
            x = x.to(self.device)
            x_hat, _ = model(x)
            loss = model.loss(x_hat=x_hat, x=x)
            loss.backward()
            total_loss += loss.item()

            optimizer.step()

        return total_loss / len(train_loader)

    @torch.no_grad()
    def _val_step(self, model, val_loader):
        model.eval()
        total_loss = 0.0

        for x, _ in val_loader:
            x = x.to(self.device)
            x_hat, _ = model(x)
            total_loss += model.loss(x_hat=x_hat, x=x).item()

        return total_loss / len(val_loader)

    def fit(self, model, train_loader, val_loader):
        train_losses = []
        val_losses = []
        model = model.to(self.device)
        optimizer = build_optimizer(self.cfg, model)

        for epoch in range(self.cfg.training.epochs):
            train_loss = self._train_step(model, train_loader, optimizer)
            val_loss = self._val_step(model, val_loader)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(
                f"Epoch {epoch + 1}/{self.cfg.training.epochs} | train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f}"
            )

        return train_losses, val_losses
