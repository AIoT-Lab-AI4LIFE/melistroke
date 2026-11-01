"""Small CPU diagnostics on saved HACED parameters, without note inference."""

import ast
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/haced_research_audit_20261029"


def main():
    torch.set_num_threads(1)
    module = ast.parse((ROOT / "src/haced/encoders.py").read_text())
    wanted = {"_HiTANetTimeProjector", "_SinusoidalPositionalEncoding", "HiTANetStructuredEncoder"}
    namespace = {"torch": torch, "nn": nn, "F": F, "math": math}
    classes = [node for node in module.body if isinstance(node, ast.ClassDef) and node.name in wanted]
    exec(compile(ast.Module(body=classes, type_ignores=[]), "audited_encoder_classes", "exec"), namespace)
    report = []
    for task in ("stroke", "ami", "aki"):
        path = ROOT / f"results/sequence_{task}_v2_1_haced_rank/exp21_haced_rank_no_historical/models/carer_fold_1_best.pth"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        state = checkpoint["model"]
        encoder = namespace["HiTANetStructuredEncoder"](257, 15, 8, embed_dim=64, time_attn_dim=64, num_heads=4, num_layers=1, dropout=.3, max_visits=50)
        encoder.load_state_dict({key[len("struct_enc."):]: value for key, value in state.items() if key.startswith("struct_enc.")}, strict=True)
        encoder.eval()
        torch.manual_seed(20261029)
        icd = torch.zeros(1, 3, 257)
        icd[0, 0, 1], icd[0, 1, 2], icd[0, 2, 3] = 1, 1, 1
        labs = torch.zeros(1, 3, 15)
        lab_mask = torch.ones_like(labs)
        times = torch.tensor([[[90.], [30.], [0.]]])
        visit_mask = torch.ones(1, 3, dtype=torch.bool)
        demo = torch.tensor([[.65, 1., 0., 1., 0., 0., 0., 0.]])
        modified = icd.clone()
        modified[0, 2, 3], modified[0, 2, 17] = 0, 1
        with torch.no_grad():
            first = encoder(icd, labs, lab_mask, times, visit_mask, demo)["visit_states"]
            second = encoder(modified, labs, lab_mask, times, visit_mask, demo)["visit_states"]
            # Empty attention returns zero, but the subsequent projection has bias.
            absent_note_correction = F.relu(state["note_proj.0.bias"])
            # q is constant for the separately trained disease model and can be
            # absorbed exactly into the first prediction-layer bias.
            q = state["target_embedding.weight"][0]
            W, b = state["bce_head.0.weight"], state["bce_head.0.bias"]
            W2, b2 = state["bce_head.3.weight"], state["bce_head.3.bias"]
            x = torch.randn(11, W.shape[1] - len(q))
            complete = torch.cat([x, q.unsqueeze(0).expand(len(x), -1)], dim=1)
            original = F.linear(F.relu(F.linear(complete, W, b)), W2, b2)
            absorbed = F.linear(F.relu(F.linear(x, W[:, :-len(q)], b + W[:, -len(q):] @ q)), W2, b2)
        row = {
            "task": task, "checkpoint": str(path.relative_to(ROOT)), "best_checkpoint_epoch": checkpoint.get("epoch"),
            "changing_only_visit_3_changes_visit_1_state_max_abs": float((first[:, 0] - second[:, 0]).abs().max()),
            "changing_only_visit_3_changes_visit_2_state_max_abs": float((first[:, 1] - second[:, 1]).abs().max()),
            "no_note_additive_correction_l2": float(absent_note_correction.norm()),
            "no_note_additive_correction_nonzero_dimensions": int((absent_note_correction != 0).sum()),
            "constant_query_absorption_max_logit_difference": float((original - absorbed).abs().max()),
            "interpretation": [
                "All synthetic visits are pre-index: prefix noncausality is not post-index outcome leakage.",
                "Perturbing a later visit changes earlier contextual visit states; shifted GRU input is not a strictly past-only reference.",
                "Zero note-token attention does not yield the paper's exact structured-only path because the learned note projection adds a nonzero bias.",
                "The task query in a separately trained disease model is algebraically redundant with the first head bias.",
                "Synthetic perturbations diagnose the computation, not clinical feature effects or generalization.",
            ],
        }
        report.append(row)
        print(json.dumps({key: value for key, value in row.items() if key != "interpretation"}), flush=True)
        del checkpoint, state, encoder
    (OUT / "architecture_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
