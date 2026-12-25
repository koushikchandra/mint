import os
import subprocess
import sys

import pytest
import torch

from mint.model import MINT, NEIGHBORHOODS, knn, microenvironment_descriptor, mint_loss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def run(*cmd, ok=True):
    r = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    run("scripts/make_demo_data.py", "--out", d)
    return d


def data_args(d):
    return ["--source_dataroot", d / "source", "--embed_dataroot", d / "embed",
            "--device", "cpu", "--epochs", "1"]


def slide(n=60, d=12):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, d, generator=g), torch.rand(n, 2, generator=g) * 1e4


def test_descriptor_is_mean_of_spot_and_spatial_neighbors():
    feats, coords = slide()
    idx, _ = knn(coords, 6)
    assert not (idx == torch.arange(len(feats))[:, None]).any()
    expected = torch.cat([feats[3:4], feats[idx[3]]]).mean(0)
    assert torch.allclose(microenvironment_descriptor(feats, idx)[3], expected, atol=1e-6)


@pytest.mark.parametrize("neighborhood", NEIGHBORHOODS)
def test_forward(neighborhood):
    feats, coords = slide()
    out = MINT(feat_dim=12, n_genes=5, dim=32, n_layers=2, neighborhood=neighborhood)(feats, coords)
    assert out.shape == (60, 5) and torch.isfinite(out).all()


def test_invariant_to_rigid_motion():
    feats, coords = slide()
    model = MINT(feat_dim=12, n_genes=5, dim=32, n_layers=2).eval()
    c, s = torch.cos(torch.tensor(0.7)), torch.sin(torch.tensor(0.7))
    moved = coords @ torch.stack([torch.stack([c, -s]), torch.stack([s, c])]) + 500
    assert torch.allclose(model(feats, coords), model(feats, moved), atol=1e-4)


def test_loss_is_zero_only_for_exact_prediction():
    y = slide()[0]
    assert mint_loss(y, y).item() == pytest.approx(0, abs=1e-4)
    assert mint_loss(-y, y).item() > 2


def test_intra_pipeline_resume_and_analysis(demo, tmp_path):
    exp = tmp_path / "hvg50"
    cmd = ["train_intra.py", *data_args(demo), "--cohort", "DEMO", "--save_root", exp / "mint"]
    run(*cmd)
    assert "SKIP" in run(*cmd)
    assert "different settings (k_sim)" in run(*cmd, "--k_sim", 4, ok=False)
    out = run("analysis/summarize.py", exp)
    assert "MINT" in out
    run("analysis/spatial_structure.py", exp, "--k", 4, "--main_k", 6,
        "--out", tmp_path / "s.json", "--figure", tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size > 0


def test_looo_pipeline(demo, tmp_path):
    run("train_looo.py", *data_args(demo), "--splits_root", demo / "looo", "--folds", "demo",
        "--save_root", tmp_path)
    assert (tmp_path / "LOOO_seed1" / "results_kfold.json").exists()
