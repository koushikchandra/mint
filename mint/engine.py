"""Training loop shared by train_intra.py and train_looo.py."""
import argparse
import json
import os
import random

import numpy as np
import torch

from .data import FEATURE_DIMS, load_sample
from .evaluation import expression_metrics, save_predictions
from .model import MINT, NEIGHBORHOODS, mint_loss


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def base_parser(description):
    """Arguments common to both trainers. Defaults are the paper's configuration."""
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--source_dataroot", default="data/hest-bench", help="expression (adata/)")
    p.add_argument("--embed_dataroot", default="data/embeddings", help="frozen patch features")
    p.add_argument("--feature_encoder", default="uni_conch", choices=sorted(FEATURE_DIMS))
    p.add_argument("--save_root", default="results/hvg50/mint")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    m = p.add_argument_group("model")
    m.add_argument("--neighborhood", default="mint", choices=NEIGHBORHOODS)
    m.add_argument("--k", type=int, default=6, help="spatial neighbors in the descriptor")
    m.add_argument("--k_sim", type=int, default=8, help="neighbors selected by similarity")
    m.add_argument("--no_slide", action="store_true", help="drop the slide summary")
    m.add_argument("--no_distance_bias", action="store_true", help="drop the RBF distance bias")
    m.add_argument("--dim", type=int, default=256)
    m.add_argument("--n_layers", type=int, default=4)
    m.add_argument("--n_heads", type=int, default=4)
    m.add_argument("--num_rbf", type=int, default=16)
    m.add_argument("--dropout", type=float, default=0.1)
    o = p.add_argument_group("optimization")
    o.add_argument("--corr_weight", type=float, default=1.0, help="lambda in the loss")
    o.add_argument("--lr", type=float, default=1e-3)
    o.add_argument("--weight_decay", type=float, default=0.01)
    o.add_argument("--epochs", type=int, default=100)
    o.add_argument("--patience", type=int, default=20, help="validations without improvement")
    o.add_argument("--eval_step", type=int, default=1, help="epochs between validations")
    o.add_argument("--max_spots", type=int, default=3000,
                   help="random spots per slide per training step; evaluation uses all spots")
    o.add_argument("--val_fraction", type=float, default=0.15)
    return p


def prepare_run_dir(args, name):
    """Create the run directory. Finished folds are reused, so refuse a changed configuration."""
    save_dir = os.path.join(args.save_root, name)
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "config.json")
    machine_specific = {"device", "source_dataroot", "embed_dataroot", "splits_root",
                        "meta_root", "save_root"}
    config = {k: v for k, v in vars(args).items() if k not in machine_specific}
    if os.path.isfile(path):
        with open(path) as f:
            old = json.load(f)
        if old != config:
            diff = sorted(k for k in old.keys() | config.keys() if old.get(k) != config.get(k))
            raise SystemExit(f"{save_dir} holds a run with different settings ({', '.join(diff)}). "
                             "Use another --save_root.")
    else:
        with open(path, "w") as f:
            json.dump(config, f, indent=2)
    return save_dir


@torch.no_grad()
def evaluate(model, rows, args, genes, cohort=None, prediction_path=None):
    model.eval()
    preds, targets, coords, slide_ids = [], [], [], []
    for _, row in rows.iterrows():
        feats, xy, expr = load_sample(row, args, genes, cohort)
        preds.append(model(feats, xy).cpu().numpy())
        targets.append(expr.cpu().numpy())
        coords.append(xy.cpu().numpy())
        slide_ids.extend([str(row["sample_id"])] * len(expr))
    pred, target = np.concatenate(preds), np.concatenate(targets)
    if prediction_path:
        save_predictions(prediction_path, pred, target, np.concatenate(coords), slide_ids, genes)
    return expression_metrics(pred, target, genes, slide_ids)


def train_fold(args, train_df, val_df, test_df, genes, fold_dir, shuffle, cohort=None):
    """Train with early stopping on validation PCC, then test the best checkpoint once."""
    os.makedirs(fold_dir, exist_ok=True)
    model = MINT(feat_dim=FEATURE_DIMS[args.feature_encoder], n_genes=len(genes), dim=args.dim,
                 n_layers=args.n_layers, n_heads=args.n_heads, k=args.k, k_sim=args.k_sim,
                 num_rbf=args.num_rbf, dropout=args.dropout,
                 use_distance_bias=not args.no_distance_bias, use_slide=not args.no_slide,
                 neighborhood=args.neighborhood).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rows = list(train_df.iterrows())
    best, best_state, bad = -1e9, None, 0
    history = {"train_loss": [], "val_epoch": [], "val_pcc": []}
    for ep in range(1, args.epochs + 1):
        model.train()
        shuffle(rows)
        total = 0.0
        for _, row in rows:
            feats, coords, expr = load_sample(row, args, genes, cohort)
            if args.max_spots and len(feats) > args.max_spots:
                idx = torch.randperm(len(feats), device=feats.device)[:args.max_spots]
                feats, coords, expr = feats[idx], coords[idx], expr[idx]
            loss = mint_loss(model(feats, coords), expr, args.corr_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        sched.step()
        history["train_loss"].append(total / len(rows))
        if ep % args.eval_step and ep != args.epochs:
            continue
        pcc = evaluate(model, val_df, args, genes, cohort)["pearson_mean"]
        history["val_epoch"].append(ep)
        history["val_pcc"].append(pcc)
        if pcc > best:
            best, bad = pcc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"  ep{ep:3d} loss {total / len(rows):.4f}  val_PCC {pcc:.4f}  (best {best:.4f})",
              flush=True)
        if bad >= args.patience:
            print(f"  early stop @ ep{ep}")
            break
    if best_state is None:
        raise RuntimeError("no validation checkpoint: validation PCC was never finite")
    model.load_state_dict(best_state)
    torch.save({"model": best_state, "args": vars(args), "genes": list(genes)},
               os.path.join(fold_dir, "best_model.pt"))
    res = evaluate(model, test_df, args, genes, cohort,
                   os.path.join(fold_dir, "test_predictions.npz"))
    res.update(history=history, n_train_slides=len(train_df), n_val_slides=len(val_df),
               n_test_slides=len(test_df))
    return res


def run_folds(save_dir, folds, run_one):
    """Run (or reuse) every fold and write results_kfold.json."""
    results = []
    for fold in folds:
        path = os.path.join(save_dir, f"fold_{fold}_results.json")
        if os.path.isfile(path):
            with open(path) as f:
                res = json.load(f)
            print(f"=== fold {fold} SKIP, already done ({res['pearson_mean']:.4f}) ===")
        else:
            print(f"\n=== {save_dir} fold {fold} ===", flush=True)
            res = dict(run_one(fold, os.path.join(save_dir, f"fold_{fold}")), fold=fold)
            with open(path, "w") as f:
                json.dump(res, f)
        results.append(res)
    pcc = [r["pearson_mean"] for r in results]
    summary = {"pearson_mean": float(np.mean(pcc)), "pearson_std": float(np.std(pcc)),
               "mse": float(np.mean([r["mse"] for r in results])),
               "mae": float(np.mean([r["mae"] for r in results])),
               "folds": list(folds), "mean_per_split": pcc}
    with open(os.path.join(save_dir, "results_kfold.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n{save_dir}: pearson_mean = {summary['pearson_mean']:.4f} "
          f"(per-fold {[round(x, 4) for x in pcc]})")
