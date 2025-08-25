import os, argparse, yaml, torch, torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from t2e_mapper.model import MLPProjector, CosineLoss
from t2e_mapper.data import PersonaDataset
from tqdm import tqdm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    save_dir = Path(cfg["train"]["save_dir"]); save_dir.mkdir(parents=True, exist_ok=True)

    ds = PersonaDataset(cfg["data"]["voicebank"], cfg["model"]["text_encoder"], cfg["data"].get("min_seconds", 2.0))
    dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=2, drop_last=True)

    text_dim = cfg["model"]["text_dim"]
    spk_dim  = cfg["model"]["spk_dim"]
    model = MLPProjector(text_dim=text_dim, spk_dim=spk_dim, hidden=cfg["model"]["projector_hidden"],
                         layers=cfg["model"]["projector_layers"], dropout=cfg["model"]["dropout"])
    model.train()

    loss_type = cfg["loss"]["type"]
    loss_fn = torch.nn.MSELoss() if loss_type == "l2" else CosineLoss()

    opt = optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])

    step = 0
    best = 1e9
    for epoch in range(cfg["train"]["epochs"]):
        for text_vec, spk_vec in tqdm(dl, desc=f"epoch {epoch}"):
            pred = model(text_vec)          # [B, spk_dim]
            loss = loss_fn(pred, spk_vec)
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % cfg["train"]["val_every"] == 0:
                path = save_dir / f"mapper_step{step}.pt"
                torch.save(model.state_dict(), path)
                if loss.item() < best:
                    best = loss.item()
                    torch.save(model.state_dict(), save_dir / "mapper_best.pt")
        print(f"epoch {epoch} last_loss={loss.item():.4f}")

if __name__ == "__main__":
    main()
