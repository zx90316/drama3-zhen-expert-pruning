"""Rebuild results/results.json and results/results_table.md from the per-run files.
results/bench_runs.json: one entry per model with score_tags (seeds pooled), timing_tag and measured peaks.
results/runs/<tag>/score.jsonl: output of score.py; request_wall_ms.txt: audio.cpp per-request generation time."""
import json, re, unicodedata
from pathlib import Path

H = Path(__file__).resolve().parents[1]
R = H / "results"
runs = json.loads((R / "bench_runs.json").read_text(encoding="utf8"))
ecapa = {d["dir"]: d for d in map(json.loads, (R / "ecapa.jsonl").read_text(encoding="utf8").splitlines())}
texts = [l.strip() for l in (H / "data/testset30.txt").read_text(encoding="utf8").splitlines() if l.strip()]


def n_chars(t):  # characters CER is computed over (score.py strips punctuation, symbols and spaces)
    return sum(1 for c in t if not unicodedata.category(c).startswith(("P", "Z", "S")) and not c.isspace())


rows = []
for r in runs:
    per, sims = [], []
    for tag in r["score_tags"]:
        lines = [json.loads(l) for l in (R / "runs" / tag / "score.jsonl").read_text(encoding="utf8").splitlines()]
        per += [x for x in lines if "wav" in x]
        sims.append(lines[-1]["summary"]["sim_mean"])
    lens = [n_chars(t) for t in texts] * len(r["score_tags"])
    audio_s = sum(x["dur"] for x in per) / len(r["score_tags"])
    ecs = [ecapa[t]["ecapa_sim_mean"] for t in r["score_tags"] if t in ecapa]
    row = {k: r.get(k) for k in ("name", "size_gb", "experts", "routing_coverage", "peak_vram_gib", "peak_ram_gib")}
    row.update(seeds=len(r["score_tags"]), sentences=len(per),
               cer_pct=round(100 * sum(x["cer"] * n for x, n in zip(per, lens)) / sum(lens), 2),
               campplus_sim=round(sum(sims) / len(sims), 3), ecapa_sim=round(sum(ecs) / len(ecs), 3) if ecs else None,
               lines_cer_over_20pct=sum(1 for x in per if x["cer"] > 0.2))
    if r.get("timing_tag"):
        ms = [float(m) for m in re.findall(r"wall_ms ([0-9.]+)", (R / "runs" / r["timing_tag"] / "request_wall_ms.txt").read_text())]
        gen = sum(ms) / 1000
        row.update(rtf=round(gen / audio_s, 2), load_s=round(r["wall_s"] - gen, 1))
    else:
        row.update(rtf=round(r["gen_s_30"] / audio_s, 2), load_s=r.get("load_s"))
    rows.append(row)
(R / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf8")
cols = [("name", "Model"), ("size_gb", "File GB"), ("experts", "Experts kept"), ("routing_coverage", "Routing coverage"),
        ("peak_vram_gib", "Peak VRAM GiB"), ("peak_ram_gib", "Peak RAM GiB"), ("load_s", "Load s"), ("rtf", "RTF"),
        ("cer_pct", "CER %"), ("campplus_sim", "CAM++ sim"), ("ecapa_sim", "ECAPA sim"),
        ("lines_cer_over_20pct", "Lines CER>20%"), ("sentences", "Sentences")]
md = ["| " + " | ".join(c for _, c in cols) + " |", "|" + "---|" * len(cols)]
md += ["| " + " | ".join("—" if row.get(k) is None else str(row[k]) for k, _ in cols) + " |" for row in rows]
(R / "results_table.md").write_text("\n".join(md) + "\n", encoding="utf8")
print("\n".join(md))
