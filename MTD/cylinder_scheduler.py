# mtd/cylinder_scheduler.py

import torch
import torch.nn as nn
from typing import List, Dict, Any, Tuple, Optional


def compute_confidence_scores(
    logits: torch.Tensor,
    key_class_ids: Optional[List[int]] = None,
    wg: float = 0.2,
    wk: float = 0.8,
) -> Tuple[float, float, float]:
    """
    Compute (Gi, Ki, Ci) for a single model on a single batch (B=1).

    Args:
        logits: Tensor of shape [B, C, ...], C = num_classes.
        key_class_ids: list of class ids considered as "core area".
        wg, wk: weights for global and key-area confidence.

    Returns:
        (Gi, Ki, Ci) as Python floats.
    """
    # B, C, * -> B, C, N
    B, C = logits.shape[:2]
    assert B == 1, "Scheduler is designed for batch_size=1 for simplicity."
    # probs defined as post-softmax class probabilities
    probs = torch.softmax(logits, dim=1)                      # [1, C, ...]
    probs = probs.view(1, C, -1)                              # [1, C, N]

    # max prob over classes for each voxel/point
    max_probs, pred_classes = probs.max(dim=1)                # [1, N], [1, N]

    # Global confidence: mean max prob over all points
    Gi = max_probs.mean().item()

    # Key-area confidence: mean max prob over points predicted as key classes
    if key_class_ids is None or len(key_class_ids) == 0:
        Ki = Gi
    else:
        # [N]
        pred_classes = pred_classes.view(-1)
        max_probs = max_probs.view(-1)

        # construction of key-area mask
        key_mask = torch.zeros_like(pred_classes, dtype=torch.bool)
        for cid in key_class_ids:
            key_mask |= (pred_classes == cid)

        if key_mask.any():
            Ki = max_probs[key_mask].mean().item()
        else:
            # no key-area voxels in this sample, fall back to global
            Ki = Gi

    Ci = wg * Gi + wk * Ki
    
    return Gi, Ki, Ci


class CylinderMTDScheduler(nn.Module):
    """
    A wrapper that holds multiple Cylinder3D child models and performs
    ATDE-MTD-style prediction scheduling: choose the child model with
    the highest confidence score C_i(x).

    Usage:
        scheduler = CylinderMTDScheduler(
            base_model_ctor=build_cylinder_model,
            ckpt_paths=[
                "checkpoints/cyl_clean.pth",
                "checkpoints/cyl_adv_pixel.pth",
                "checkpoints/cyl_adv_patch.pth",
                "checkpoints/cyl_hybrid.pth",
            ],
            device="cuda:0",
            key_class_ids=[0, 1, 10, 11],  # e.g. road, sidewalk, car, person
            wg=0.2,
            wk=0.8,
        )

        logits, best_idx, scores = scheduler(batch_dict)
    """

    def __init__(
        self,
        base_model_ctor,
        # checkpoint paths for child models
        ckpt_paths: List[str],
        device: str = "cuda",
        key_class_ids: Optional[List[int]] = None,
        wg: float = 0.2,
        wk: float = 0.8,
    ):
        super().__init__()
        self.device = device
        self.key_class_ids = key_class_ids or []
        self.wg = wg
        self.wk = wk

        models = []
        for path in ckpt_paths:
            model = base_model_ctor()  # user-provided factory, returns Cylinder3D
            ckpt = torch.load(path, map_location=device)

            # adapt this to your checkpoint format
            state_dict = ckpt.get("state_dict", ckpt)
            model.load_state_dict(state_dict, strict=True)

            model.to(device)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            models.append(model)

        self.models = nn.ModuleList(models)

    @torch.no_grad()
    def forward(
        self,
        *model_args,
        return_all: bool = False,
        **model_kwargs,
    ):
        """
        Args:
            batch_dict: whatever your Cylinder3D model expects
                        (e.g. {'xyz': ..., 'feat': ..., 'label': ...})
            return_all: if True, also return all (Gi, Ki, Ci) for analysis.

        Returns:
            best_logits: logits from the selected child model (same shape as model output)
            best_idx: index of the selected child model
            scores: dict with 'Gi', 'Ki', 'Ci' (per-model lists) if return_all=True,
                    otherwise only for the best model.
        """
        best_idx = -1
        best_score = -1.0
        best_logits = None

        all_G, all_K, all_C = [], [], []

        # 关键点：对同一个 batch 的输入，依次跑每个子模型，算其 Ci(x)
        for i, model in enumerate(self.models):
            # 注意：可能需要根据你的实现，把 batch_dict 拷贝到 device 上
            # 这里假设你在外面已经处理好 device。
            # logits = model(batch_dict)  # shape [1, C, ...] for segmentation
            # 这里就等价于：
            # logits = my_model(demo_pt_fea_ten, demo_grid_ten, demo_batch_size)
            logits = model(*model_args, **model_kwargs)

            Gi, Ki, Ci = compute_confidence_scores(
                logits,
                key_class_ids=self.key_class_ids,
                wg=self.wg,
                wk=self.wk,
            )
            print(f"  [Child Model{i + 1}] G{i + 1}={Gi:.4f}, K{i + 1}={Ki:.4f}, C{i + 1}={Ci:.4f}")

            all_G.append(Gi)
            all_K.append(Ki)
            all_C.append(Ci)

            if Ci > best_score:
                best_score = Ci
                best_idx = i
                best_logits = logits

        if return_all:
            scores = {"Gi": all_G, "Ki": all_K, "Ci": all_C}
        else:
            scores = {"Gi": all_G[best_idx], "Ki": all_K[best_idx], "Ci": all_C[best_idx]}

        return best_logits, best_idx, scores





