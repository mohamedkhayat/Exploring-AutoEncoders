# import hydra conf w dict
# make main function
# instananciate data laoder + model then trainer
import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from autoencoders.data.dataloaders import get_dataloaders
from autoencoders.training.optimizers import build_optimizer
from autoencoders.models.modelfactory import get_model
from autoencoders.training.trainer import Trainer
from autoencoders.evaluation.visualization import plot_losses


@hydra.main(config_path="./conf", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = get_dataloaders(cfg)
    model = get_model(cfg)
    trainer = Trainer(cfg, device)
    train_loss, val_loss = trainer.fit(model, train_loader, val_loader)
    plot_losses(train_loss, val_loss)


if __name__ == "__main__":
    main()
