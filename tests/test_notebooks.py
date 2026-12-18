"""Static notebook checks (no Kaggle environment required)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from diffuzer.evaluation import compute_image_metrics
import torch


def _nb_code_cells() -> list[str]:
    nb_path = Path("notebooks/Diffuzer_Kaggle_Training.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return [
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]


def test_kaggle_notebook_code_cells_compile_and_import_os():
    streaming_src = None
    for src in _nb_code_cells():
        tree = ast.parse(src)
        assert tree.body, "code cell should not be comment-only"
        if "def run_streaming" in src and "os.environ" in src:
            streaming_src = src
    assert streaming_src is not None, "run_streaming cell not found"
    tree = ast.parse(streaming_src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported.add(alias.asname or alias.name)
    assert "os" in imported, "run_streaming cell uses os.environ without importing os"
    assert "PYTORCH_CUDA_ALLOC_CONF" in streaming_src


def test_kaggle_notebook_training_cell_launches_ddp_for_default_t4x2():
    cells = _nb_code_cells()
    train_cell = next(src for src in cells if "STOP_AT_STEP" in src)
    assert "torch.cuda.device_count()" in train_cell
    assert '"torch.distributed.run"' in train_cell
    assert '"--standalone"' in train_cell
    assert '"--nproc_per_node"' in train_cell
    # Single-GPU accelerators still run scripts/train.py directly.
    assert "else:" in train_cell and "run_streaming(cmd)" in train_cell
    assert "scripts" in train_cell and "train.py" in train_cell


def test_kaggle_notebook_ablation_cell_uses_ddp_on_multiple_gpus():
    cells = _nb_code_cells()
    ablation_cell = next(src for src in cells if "TRAIN_TEXT_ONLY_ABLATION" in src)
    assert "torch.cuda.device_count()" in ablation_cell
    assert '"torch.distributed.run"' in ablation_cell
    assert '"--standalone"' in ablation_cell
    assert '"--nproc_per_node"' in ablation_cell
    assert '"train.py"' in ablation_cell
    assert "model.use_scene=false" in ablation_cell


def test_evaluation_device_placement_cpu_smoke():
    images = torch.randn(4, 3, 16, 16)
    metrics = compute_image_metrics(images, ["a", "b", "c", "d"], ["p", "p", "q", "q"])
    assert metrics["num_images"] == 4
    assert isinstance(metrics["diversity"], float)
