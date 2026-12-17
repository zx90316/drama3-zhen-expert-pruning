"""Speaker similarity with SpeechBrain ECAPA (VoxCeleb), independent of CAM++.
usage: ecapa_sim.py <ref.wav> <tag_dir> [<tag_dir> ...]   -> prints mean cosine per dir (line_*.wav)"""
import json, sys, warnings
from pathlib import Path
import numpy as np, soundfile as sf, torch, torchaudio
warnings.filterwarnings("ignore")
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

m = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                   savedir=str(Path(__file__).resolve().parents[1] / ".cache/ecapa"),
                                   run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)


def emb(p):
    x, sr = sf.read(str(p), dtype="float32", always_2d=True)
    w = torch.from_numpy(x.mean(axis=1))[None, :]
    if sr != 16000:
        w = torchaudio.functional.resample(w, sr, 16000)
    e = m.encode_batch(w).squeeze()
    return e / e.norm()


r = emb(sys.argv[1])
for d in sys.argv[2:]:
    wavs = sorted(Path(d).glob("line_*.wav"), key=lambda p: int(p.stem.split("_")[1]))
    sims = [float(emb(w) @ r) for w in wavs]
    print(json.dumps({"dir": Path(d).name, "n": len(sims), "ecapa_sim_mean": round(sum(sims) / len(sims), 4),
                      "ecapa_sim_min": round(min(sims), 4)}))
