#!/usr/bin/env python
"""The split model's small parts as JSON for the browser, checked.

    python export_split_model.py <splitter dir> <model dir> <epoch> <out dir> \\
        --splitter <twigcapture>/scripts/splitter

The video network of the split model is exported like the merge model
(build_browser_model.sh: ONNX, Conv3d as Conv2d). Two things are left, both
small numeric tables:

  stage_a.json   the no-EM ranker (scikit-learn histogram gradient boosting)
                 as flat trees
  fusion.json    the geometry head of a fused checkpoint: its feature names
                 and statistics, its two boosted classifiers as flat trees,
                 and the weights of its three linear layers

A tree is a set of parallel arrays. Node i goes to l[i] when x[f[i]] <= t[i]
(or x is missing and m[i] is 1), else to r[i]; a leaf has f[i] = -1 and
value v[i]. A threshold of null is +infinity. The score of a row is
baseline + the sum of one leaf per tree, and its probability the sigmoid of
that. Python writes floats with the digits that read back exactly, so the
numbers in the browser are the same doubles.

Checks, printed and written to export_check.json: both tables evaluated in
plain numpy against scikit-learn / PyTorch on real rows (the L2 features of
scanned objects; the cuts of the fixed evaluation objects). Rows with the
expected values go to check_rows.json for the same test in TypeScript
(split_model_check.mjs). Neither the models nor those rows are for git.
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd


def trees_json(model):
    out = []
    for per_iter in model._predictors:
        n = per_iter[0].nodes
        assert not n["is_categorical"].any()
        leaf = n["is_leaf"].astype(bool)
        out.append(dict(
            f=[-1 if lf else int(x) for x, lf in zip(n["feature_idx"], leaf)],
            t=[0.0 if lf else (None if np.isinf(x) else float(x))
               for x, lf in zip(n["num_threshold"], leaf)],
            m=[int(x) for x in n["missing_go_to_left"]],
            l=[int(x) for x in n["left"]], r=[int(x) for x in n["right"]],
            v=[float(x) if lf else 0.0 for x, lf in zip(n["value"], leaf)]))
    base = float(np.asarray(model._baseline_prediction).ravel()[0])
    return dict(kind="hgb", n_features=int(model.n_features_in_), baseline=base, trees=out)


def raw_scores(doc, X):
    X = np.asarray(X, float)
    s = np.full(len(X), doc["baseline"])
    for t in doc["trees"]:
        f, th = np.array(t["f"]), np.array([np.inf if v is None else v for v in t["t"]])
        m, le, ri, v = np.array(t["m"], bool), np.array(t["l"]), np.array(t["r"]), np.array(t["v"])
        at = np.zeros(len(X), int)
        while (f[at] >= 0).any():
            x = X[np.arange(len(X)), np.maximum(f[at], 0)]
            left = np.where(np.isnan(x), m[at], x <= th[at])
            at = np.where(f[at] < 0, at, np.where(left, le[at], ri[at]))
        s = s + v[at]
    return s


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stat(v):
    """null for a non-finite value."""
    return [None if not np.isfinite(x) else float(x) for x in v]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splitter_out")
    ap.add_argument("model_dir")
    ap.add_argument("epoch", type=int)
    ap.add_argument("out")
    ap.add_argument("--splitter", required=True)
    ap.add_argument("--objects", type=int, default=20, help="objects per dataset in the stage A check")
    a = ap.parse_args()
    sys.path.insert(0, a.splitter)
    import joblib
    import torch
    from fusion import geom_feats, make_head, n_inputs
    from where_to_look import NAMES, features
    os.makedirs(a.out, exist_ok=True)

    rp = os.path.join(a.splitter_out, "stage_a", "ranker.joblib")
    ranker = joblib.load(rp)
    assert list(ranker["names"]) == NAMES
    A = dict(trees_json(ranker["model"]), name="hgb_joint_nofill", features=NAMES, sha256=sha256(rp))
    with open(os.path.join(a.out, "stage_a.json"), "w") as fh:
        json.dump(A, fh, separators=(",", ":"), allow_nan=False)

    hp = os.path.join(a.model_dir, f"geom_head_{a.epoch:04d}.pt")
    cp = os.path.join(a.model_dir, f"local_classifier_ckpt_{a.epoch:04d}.pth")
    st = torch.load(hp, map_location="cpu", weights_only=False)
    stats = st["stats"]
    head = make_head(n_inputs(stats))
    head.load_state_dict(st["head"])
    head.eval()
    layers = [dict(w=lay.weight.detach().numpy().astype(float).tolist(),
                   b=lay.bias.detach().numpy().astype(float).tolist())
              for lay in head if hasattr(lay, "weight")]
    B = dict(name=f"{os.path.basename(a.model_dir.rstrip('/'))}/{os.path.basename(cp)}",
             checkpoint_sha256=sha256(cp), head_sha256=sha256(hp), feats=list(stats["feats"]),
             mean=list(map(float, stats["mean"])), std=list(map(float, stats["std"])),
             mean_aff_fill=float(stats["mean_aff_fill"]),
             boost=[trees_json(m) for m in stats.get("boost") or []], layers=layers)
    with open(os.path.join(a.out, "fusion.json"), "w") as fh:
        json.dump(B, fh, separators=(",", ":"), allow_nan=False)

    # ---- checks, on what was written
    A = json.load(open(os.path.join(a.out, "stage_a.json")))
    B = json.load(open(os.path.join(a.out, "fusion.json")))
    Xs = []
    for ds in ("banc", "aedes", "crantb", "fanc"):
        d = os.path.join(a.splitter_out, "l2scan", ds)
        info = json.load(open(os.path.join(d, "graph_info.json")))
        chunk_nm = np.array(info["chunk_size"], float) * np.array(info["base_resolution"], float)
        for f in sorted(glob.glob(os.path.join(d, "*.npz")))[:a.objects]:
            z = np.load(f, allow_pickle=True)
            if str(z["status"]) == "ok":
                X, _, _ = features(z, chunk_nm, fill=False)
                F = z["feats"].astype(float)
                Xs.append(X[np.isfinite(F[:, 0]) & np.isfinite(F[:, 4:7]).all(1)])
    X = np.vstack(Xs)
    want = ranker["model"].predict_proba(X)[:, 1]
    res = dict(stage_a=dict(rows=len(X), max_abs_dp=float(np.abs(sigmoid(raw_scores(A, X)) - want).max()),
                            rows_with_a_missing_value=int(np.isnan(X).any(1).sum())))
    pick = np.random.default_rng(0).permutation(len(X))[:400]
    rows = dict(stage_a=dict(X=[stat(x) for x in X[pick]], p=want[pick].tolist()))

    cut_cols = ["vol_s", "vol_r", "cut_area", "flat_frac", "mean_aff", "cut_strength", "gen_rank",
                "n_cand", "n_target", "n_cand_vox"]
    D = []
    for ds in ("banc", "aedes", "crantb", "fanc"):
        d = pd.read_parquet(os.path.join(a.splitter_out, "suggest", f"objects_{ds}_splitter2_hard_fx.parquet"))
        D.append(d[d.scan_ok == True][cut_cols].sample(2000, random_state=0))      # noqa: E712
    D = pd.concat(D, ignore_index=True)
    Fw = geom_feats(D, stats)
    with torch.no_grad():
        zw = head(torch.from_numpy(Fw)).numpy()
    d = D.astype(float)
    vs, vr = d.vol_s, d.vol_r
    raw = np.column_stack([np.log(np.minimum(vs, vr) + 1), np.log(np.maximum(vs, vr) + 1),
                           np.log(d.cut_area + 1), d.flat_frac, d.mean_aff.fillna(B["mean_aff_fill"]),
                           np.log(d.cut_strength.clip(lower=0) + 1), d.gen_rank, d.n_cand, d.n_target,
                           d.n_cand_vox])
    f = (raw - np.array(B["mean"])) / np.array(B["std"])
    b = np.column_stack([np.clip(sigmoid(raw_scores(t, raw)), 1e-4, 1 - 1e-4) for t in B["boost"]])
    f = np.column_stack([f, np.log(b / (1 - b)) / 3])
    f = np.nan_to_num(np.clip(f, -8, 8))
    x = f
    for k, lay in enumerate(B["layers"]):
        x = x @ np.array(lay["w"]).T + np.array(lay["b"])
        if k < len(B["layers"]) - 1:
            x = np.maximum(x, 0)
    res["fusion"] = dict(rows=len(D), rows_without_affinity=int(D.mean_aff.isna().sum()),
                         max_abs_feature=float(np.abs(f - Fw).max()),
                         max_abs_logit=float(np.abs(x - zw).max()))
    pick = np.random.default_rng(1).permutation(len(D))[:400]
    rows["fusion"] = dict(cols=cut_cols, X=[stat(v) for v in D.iloc[pick].astype(float).to_numpy()],
                          feats=Fw[pick].astype(float).tolist(), logits=zw[pick].astype(float).tolist())
    with open(os.path.join(a.out, "check_rows.json"), "w") as fh:
        json.dump(rows, fh, allow_nan=False)
    res["bytes"] = {k: os.path.getsize(os.path.join(a.out, k)) for k in ("stage_a.json", "fusion.json")}
    with open(os.path.join(a.out, "export_check.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
