"""Choose experts to keep from routing dumps (AUDIOCPP_MOE_ROUTE_DUMP files).

usage: select_experts.py <out_keep.json> --coverage 0.98 [--min 64] [--full-layers 0,1,2,36]
                         [--decode-weight 1.0 --prefill-weight 0.5] dump1.json [dump2.json ...]

Per layer, each expert scores decode_share * Wd + prefill_share * Wp (shares = hits / all hits of
that layer in that phase). Experts are taken by score until `coverage` of the layer's score mass is
reached (never fewer than --min). Layers in --full-layers keep all experts."""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("dumps", nargs="+")
ap.add_argument("--coverage", type=float, default=0.98)
ap.add_argument("--min", type=int, default=64)
ap.add_argument("--experts", type=int, default=256)
ap.add_argument("--full-layers", default="")
ap.add_argument("--decode-weight", type=float, default=1.0)
ap.add_argument("--prefill-weight", type=float, default=0.5)
a = ap.parse_args()
full = {int(x) for x in a.full_layers.split(",") if x.strip()}

hits = None
tokens = np.zeros(2)
for path in a.dumps:
    d = json.load(open(path))
    tokens += d["tokens"]
    for ph, table in enumerate(d["phases"]):
        if hits is None:
            hits = np.zeros((2, len(table) or 40, a.experts))
        for l, row in enumerate(table):
            if l >= hits.shape[1]:
                hits = np.concatenate([hits, np.zeros((2, l + 1 - hits.shape[1], a.experts))], axis=1)
            hits[ph, l, :len(row)] += row
L = hits.shape[1]
keep, report = [], []
for l in range(L):
    share = [hits[ph, l] / max(1.0, hits[ph, l].sum()) for ph in (0, 1)]
    score = a.prefill_weight * share[0] + a.decode_weight * share[1]
    score = score / score.sum()
    order = np.argsort(-score)
    if l in full:
        k = a.experts
    else:
        k = int(np.searchsorted(np.cumsum(score[order]), a.coverage) + 1)
        k = min(a.experts, max(a.min, k))
    ids = sorted(int(i) for i in order[:k])
    keep.append(ids)
    unused = int((hits[:, l].sum(0) == 0).sum())
    report.append({"layer": l, "kept": k, "score_coverage": round(float(score[ids].sum()), 4),
                   "decode_hit_coverage": round(float(hits[1, l][ids].sum() / max(1, hits[1, l].sum())), 4),
                   "never_routed": unused})
json.dump({"keep": keep, "params": vars(a), "tokens": tokens.tolist(), "report": report}, open(a.out, "w"), indent=1)
kept = [r["kept"] for r in report]
print(json.dumps({"total_kept": sum(kept), "of": a.experts * L, "mean_per_layer": round(sum(kept) / L, 1),
                  "min_decode_cov": min(r["decode_hit_coverage"] for r in report),
                  "tokens_prefill_decode": tokens.tolist()}))
