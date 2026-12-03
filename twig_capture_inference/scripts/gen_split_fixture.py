#!/usr/bin/env python
"""Fixtures for the split run's spec tests, made by the Python reference.

    NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL" \\
    python gen_split_fixture.py <splitter dir> --splitter <twigcapture>/scripts/splitter out.json

Windows are cached raw units of the fixed evaluation (no CAVE request). The
AVX-512 paths are switched off because numpy's argsort orders equal values
differently there (see numeric.ts). Ids are strings. Volumes are gzipped,
base64, x fastest.
"""
import argparse
import base64
import gzip
import json
import os
import sys

import numpy as np

WINDOWS = [("banc", 2), ("aedes", 1), ("fanc", 1)]


def b64(a):
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9, mtime=0)).decode()


def num(v):
    v = float(v)
    return None if np.isnan(v) else ("inf" if np.isposinf(v) else v)


def window(ds, f, M):
    from common import load_cfg
    from cuts import side_labels, tree_cuts
    import window as W
    import suggest
    z = np.load(f)
    cfg = W.dataset_cfg(ds)
    box = dict(lo=z["lo"], sv=z["sv"], obj=[z["obj"]], E=z["E"], A=z["A"], R=z["R"], roots=[0], n_inf=0, n_nan=0)
    win = W.window_in_box(ds, box, box["lo"], suggest.TIMER)
    rag = win["rag"]
    C = tree_cuts(rag, win["strength"], min_vox=suggest.MIN_VOX, graph_area=win["graph_area"], inner=W.INNER)
    # only edges between supervoxels of the window can matter
    keep = np.isin(z["E"], rag["ids"]).all(1)
    cuts = []
    for i in range(min(M, len(C["node"]))):
        S, R = side_labels(C, i)
        # patch() without its EM: the same code up to the EM read
        real, W.volumes = W.volumes, lambda *_: (Blank(), None)
        try:
            res, why = W.patch(ds, win, S, R, suggest.TIMER)
        finally:
            W.volumes = real
        d = dict(node=int(C["node"][i]), parent=int(C["parent"][i]), id=suggest.site_key(rag, C, i),
                 vol_s=num(C["vol_s"][i]), vol_r=num(C["vol_r"][i]), area=num(C["cut_area"][i]),
                 strength=num(C["cut_strength"][i]), mean_aff=num(C["mean_aff"][i]),
                 flat_frac=num(C["flat_frac"][i]), ctr=[num(v) for v in C["ctr"][i]],
                 score=num(C["score"][i]), n_s=len(S), n_r=len(R), why=why)
        if res is not None:
            d.update(centre_nm=res[2], site=W.site_sides(ds, win, C, i))
            if i < 3:
                d["mask"] = b64(res[1].transpose(2, 1, 0))
        cuts.append(d)
    ids = [str(int(v)) for v in rag["ids"]]
    return dict(dataset=ds, unit="/".join(f.split("/")[-2:]), sv_res=list(map(float, cfg["sv_res"])),
                chunk=[int(round(v)) for v in cfg["chunk"]], chunk_off=[int(round(v)) for v in cfg["chunk_off"]],
                lo=[int(v) for v in win["lo"]], shape=list(rag["L"].shape), ids=ids,
                labels=b64(rag["L"].astype(np.uint16).transpose(2, 1, 0)),
                edges=[[str(int(a)), str(int(b)), num(w), int(r)]
                       for (a, b), w, r in zip(z["E"][keep], z["A"][keep], z["R"][keep])],
                n_pairs=len(rag["pairs"]), pairs=[[int(a) - 1, int(b) - 1] for a, b in rag["pairs"][:400]],
                area=[num(v) for v in rag["area"][:400]], flat=[num(v) for v in rag["flat"][:400]],
                ctr=[[num(v) for v in c] for c in rag["ctr"][:400]],
                strength=[num(v) for v in win["strength"][:400]],
                graph_area=[num(v) for v in win["graph_area"][:400]],
                n_cand=len(C["node"]), order=[[int(a), int(b)] for a, b in zip(C["node"], C["parent"])],
                cuts=cuts)


class Blank:
    def __getitem__(self, key):
        return np.zeros([len(range(*s.indices(10 ** 9))) for s in key], np.uint8)


def stage_a_fixture(out, chunk_nm):
    """One small scanned object: its L2 table, edges and feature rows; and a
    small boosted model of its own (synthetic) with missing values."""
    import glob
    from where_to_look import features
    from export_split_model import raw_scores, sigmoid, trees_json
    from sklearn.ensemble import HistGradientBoostingClassifier
    for f in sorted(glob.glob(os.path.join(out, "l2scan", "fanc", "*.npz"))):
        z = np.load(f, allow_pickle=True)
        if str(z["status"]) == "ok" and 60 < len(z["nodes"]) < 110 and np.isnan(z["feats"][:, 0]).any():
            break
    X, _, _ = features(z, chunk_nm, fill=False)
    F = z["feats"].astype(float)
    valid = np.isfinite(F[:, 0]) & np.isfinite(F[:, 4:7]).all(1)
    rng = np.random.default_rng(0)
    A = np.vstack([X] * 4) * rng.normal(1, .05, (4 * len(X), X.shape[1]))
    m = HistGradientBoostingClassifier(max_iter=12, max_leaf_nodes=9, random_state=0).fit(
        A, rng.random(len(A)) < 1 / (1 + np.exp(-np.nan_to_num(A[:, 13]) * 4)))
    doc = trees_json(m)
    p = m.predict_proba(X)[:, 1]
    assert np.abs(sigmoid(raw_scores(doc, X)) - p).max() == 0
    p = np.where(valid, p, -1.0)
    return dict(nodes=[str(int(v)) for v in z["nodes"]],
                edges=[[str(int(a)), str(int(b))] for a, b in z["edges"]],
                table=[[num(v) for v in r[:25]] for r in z["feats"]],
                X=[[num(v) for v in r] for r in X], model=doc, p=p.tolist(),
                ranked=[int(i) for i in np.argsort(-p, kind="stable") if valid[i]])


def fusion_fixture():
    """A head of the real shape with random weights, over plausible cuts."""
    import pandas as pd
    import torch
    from export_split_model import trees_json
    from fusion import _raw, geom_feats, make_head, n_inputs, stats_of
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(1)
    n = 200
    D = pd.DataFrame(dict(vol_s=rng.integers(50, 9000, n), vol_r=rng.integers(50, 90000, n),
                          cut_area=rng.random(n) * 1e6, flat_frac=rng.random(n) / 2,
                          mean_aff=np.where(rng.random(n) < .2, np.nan, rng.random(n)),
                          cut_strength=rng.random(n) * 1e4, gen_rank=rng.integers(0, 20, n),
                          n_cand=rng.integers(1, 300, n), n_target=rng.integers(1, 9000, n),
                          n_cand_vox=rng.integers(1, 5000, n)))
    st = stats_of(D)
    y = (D.vol_s > 4000).to_numpy() ^ (rng.random(n) < .2)
    st["boost"] = [HistGradientBoostingClassifier(max_iter=8, max_leaf_nodes=7, random_state=k).fit(
        _raw(D, st), y) for k in range(2)]
    torch.manual_seed(0)
    h = make_head(n_inputs(st))
    torch.nn.init.normal_(h[-1].weight, std=.3)
    F = geom_feats(D, st)
    with torch.no_grad():
        z = h(torch.from_numpy(F)).numpy()
    k = 20
    return dict(
        fusion=dict(name="fixture", checkpoint_sha256="", head_sha256="", feats=list(st["feats"]),
                    mean=list(map(float, st["mean"])), std=list(map(float, st["std"])),
                    mean_aff_fill=st["mean_aff_fill"], boost=[trees_json(m) for m in st["boost"]],
                    layers=[dict(w=np.round(lay.weight.detach().numpy().astype(float), 9).tolist(),
                                 b=lay.bias.detach().numpy().astype(float).tolist())
                            for lay in h if hasattr(lay, "weight")]),
        cuts=[{c: num(v) for c, v in r.items()} for r in D.head(k).to_dict("records")],
        feats=F[:k].astype(float).tolist(), logits=z[:k].astype(float).tolist())


def argsort_fixture():
    rng = np.random.default_rng(2)
    out = []
    for n, k in ((5, 2), (17, 3), (40, 4), (200, 1), (500, 6), (1200, 40)):
        v = rng.integers(0, k, n).astype(float)
        out.append(dict(v=v.astype(int).tolist(), order=np.argsort(v).tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splitter_out")
    ap.add_argument("out")
    ap.add_argument("--splitter", required=True)
    a = ap.parse_args()
    sys.path[:0] = [a.splitter, os.path.dirname(os.path.abspath(__file__))]
    import glob
    info = json.load(open(os.path.join(a.splitter_out, "l2scan", "fanc", "graph_info.json")))
    chunk_nm = np.array(info["chunk_size"], float) * np.array(info["base_resolution"], float)
    doc = dict(generator="twig_capture_inference/scripts/gen_split_fixture.py", argsort=argsort_fixture(),
               stage_a=stage_a_fixture(a.splitter_out, chunk_nm), fusion=fusion_fixture(), windows=[])
    for ds, n in WINDOWS:
        got = 0
        # windows with more than a handful of cuts, and of different objects
        for obj in sorted(glob.glob(os.path.join(a.splitter_out, "scan_cache", ds, "*"))):
            if got == min(n, 2):
                break
            for f in sorted(glob.glob(os.path.join(obj, "*_c_raw.npz"))):
                with np.load(f) as z:
                    k = len(np.intersect1d(np.unique(z["sv"]), z["obj"]))
                    ok = 40 <= k <= 220 and np.isinf(z["A"]).any()
                if not ok:
                    continue
                w = window(ds, f, 8)
                if w["n_cand"] >= 8:
                    doc["windows"].append(w)
                    got += 1
                    print(w["unit"], len(w["ids"]), w["n_pairs"], w["n_cand"], len(w["edges"]), len(json.dumps(w)))
                    break
    with open(a.out, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"), allow_nan=False)
    print(os.path.getsize(a.out), "bytes")


if __name__ == "__main__":
    main()
