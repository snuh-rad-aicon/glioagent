"""Skull-strip detection and HD-BET brain extraction, in front of the pipeline.

Every imaging tool downstream assumes a skull-stripped, co-registered volume: HD-GLIO states it
as a precondition, and `seg_features` takes the non-zero union across sequences as the head mask.
Each cohort in the study was stripped before it reached the agent, so this step is a guard rather
than a stage: a study that is already stripped passes through untouched, and only a volume that
still has skull, scalp or neck in it is sent to HD-BET.

`is_skull_stripped` is the heuristic the demo uses, unchanged; `run_hdbet` is its HD-BET call,
with the vendored package under `third_party/HD-BET` put on the path here instead of by the app.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import nibabel as nib
import numpy as np

MODS = ["t1", "t1ce", "t2", "flair"]
MOD_LABEL = {"t1": "T1", "t1ce": "T1CE", "t2": "T2", "flair": "FLAIR"}
HDBET_ROOT = Path(__file__).resolve().parent.parent / "third_party" / "HD-BET"
CHECK_SEQUENCE = "t1ce"            # the sequence the check is made on


def _load(path: str) -> np.ndarray:
    volume = np.asarray(nib.load(path).dataobj).astype(np.float32)
    if volume.ndim == 4:
        volume = volume[..., 0]
    return volume


def is_skull_stripped(path: str) -> tuple[bool, dict[str, float]]:
    """Heuristic: stripped brains have near-zero signal at image corners and a
    lower nonzero fraction than a whole head (skull/scalp/neck present)."""
    v = _load(path)
    thr = 0.02 * float(v.max() + 1e-6)
    nz = v > thr
    nz_frac = float(nz.mean())
    c = max(4, min(v.shape) // 8)
    corner = []
    for xs in (slice(0, c), slice(-c, None)):
        for ys in (slice(0, c), slice(-c, None)):
            for zs in (slice(0, c), slice(-c, None)):
                corner.append(float(nz[xs, ys, zs].mean()))
    corner_frac = float(np.mean(corner))
    stripped = corner_frac < 0.02 and nz_frac < 0.45
    return stripped, {"nonzero_frac": round(nz_frac, 3), "corner_frac": round(corner_frac, 4)}


def run_hdbet(in_paths: dict[str, str], out_dir: Path, device: str = "cuda:0",
              log: Callable[[str], None] = lambda s: None) -> dict[str, str]:
    """Skull-strip each sequence with HD-BET; returns {sequence: stripped_path}."""
    import torch

    if str(HDBET_ROOT) not in sys.path:
        sys.path.insert(0, str(HDBET_ROOT))
    from HD_BET.hd_bet_prediction import get_hdbet_predictor, hdbet_predict

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    predictor = get_hdbet_predictor(use_tta=False, device=dev, verbose=False)
    out = {}
    for m, p in in_paths.items():
        dst = out_dir / f"{m}.nii.gz"
        log(f"HD-BET stripping {MOD_LABEL.get(m, m)} ...")
        hdbet_predict(str(p), str(dst), predictor, keep_brain_mask=False,
                      compute_brain_extracted_image=True)
        out[m] = str(dst)
    return out


def ensure_skull_stripped(mri_paths: dict[str, str], out_dir: str, device: str = "cuda:0",
                          log: Callable[[str], None] = lambda s: None) -> tuple[dict[str, str],
                                                                               dict[str, Any]]:
    """Return the paths the pipeline should read, stripping first only if it has to.

    The check is made on T1CE, the sequence HD-GLIO and the enhancement tools depend on; when it
    says the skull is still present all four sequences are stripped together, so the pipeline
    never sees a mixture of stripped and unstripped inputs.
    """
    check_path = mri_paths.get(CHECK_SEQUENCE) or next(iter(mri_paths.values()))
    stripped, metrics = is_skull_stripped(check_path)
    record: dict[str, Any] = {"checked_sequence": CHECK_SEQUENCE, "already_stripped": stripped,
                              "metrics": metrics, "hdbet_run": False}
    if stripped:
        log(f"{MOD_LABEL.get(CHECK_SEQUENCE, CHECK_SEQUENCE)} nonzero={metrics['nonzero_frac']}, "
            f"corners={metrics['corner_frac']} -> already stripped, HD-BET skipped")
        return dict(mri_paths), record

    log(f"{MOD_LABEL.get(CHECK_SEQUENCE, CHECK_SEQUENCE)} nonzero={metrics['nonzero_frac']}, "
        f"corners={metrics['corner_frac']} -> skull present, running HD-BET")
    out = run_hdbet(mri_paths, Path(out_dir) / "bet", device=device, log=log)
    record["hdbet_run"] = True
    record["output_dir"] = str(Path(out_dir) / "bet")
    return out, record


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="skull-strip check, and HD-BET when needed")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    for name in MODS:
        ap.add_argument(f"--{name}", metavar="NIFTI", required=True)
    args = ap.parse_args()
    paths = {name: getattr(args, name) for name in MODS}
    used, info = ensure_skull_stripped(paths, args.out_dir, device=args.device, log=print)
    print(json.dumps({"paths": used, "skull_strip": info}, indent=2))
