"""Score TTS outputs: CER via Whisper (CPU) and CAM++ speaker similarity vs a reference.
usage: score.py <ref.wav> <testset.txt> <wav1> [wav2 ...]   (wav i <-> line i)"""
import sys, json, re, unicodedata
import numpy as np, torch, torchaudio, torchaudio.compliance.kaldi as kaldi
import onnxruntime as ort, whisper, opencc
from pathlib import Path
import os
CAMPP = os.environ["CAMPP_ONNX"]  # campplus.onnx, e.g. from the CosyVoice / BreezyVoice release
cc = opencc.OpenCC("s2twp")
sess = ort.InferenceSession(CAMPP, providers=["CPUExecutionProvider"])
def load16k(p):
    w, sr = torchaudio.load(p); w = w.mean(0, keepdim=True)
    return torchaudio.functional.resample(w, sr, 16000) if sr != 16000 else w
def emb(p):
    f = kaldi.fbank(load16k(p), num_mel_bins=80, dither=0, sample_frequency=16000)
    f = f - f.mean(0, keepdim=True)
    e = sess.run(None, {sess.get_inputs()[0].name: f.unsqueeze(0).numpy()})[0].flatten()
    return e / np.linalg.norm(e)
DIG = "零一二三四五六七八九"
def num2zh(m):
    n = int(m.group()); s = m.group()
    if len(s) > 4 or n == 0: return "".join(DIG[int(c)] for c in s)
    out, units, zero = "", ["千", "百", "十", ""], False
    for i, c in enumerate(s.zfill(4)):
        d = int(c)
        if d == 0: zero = bool(out); continue
        if zero: out += "零"; zero = False
        out += DIG[d] + units[i]
    return out[1:] if out.startswith("一十") else out
def norm(t):
    t = re.sub(r"\d+", num2zh, cc.convert(t)).lower()
    return "".join(c for c in t if not unicodedata.category(c).startswith(("P", "Z", "S")) and not c.isspace())
def ed(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]
ref, lines, wavs = sys.argv[1], [l.strip() for l in open(sys.argv[2], encoding="utf8") if l.strip()], sys.argv[3:]
asr = whisper.load_model(sys_model := __import__("os").environ.get("ASR_MODEL", "large-v3"), device="cuda" if torch.cuda.is_available() else "cpu"); r = emb(ref); rows = []
for text, w in zip(lines, wavs):
    hyp = asr.transcribe(w, language="zh", initial_prompt="以下是繁體中文的句子。", fp16=torch.cuda.is_available())["text"]
    a, b = norm(text), norm(hyp)
    rows.append({"wav": Path(w).name, "cer": ed(a, b) / max(1, len(a)), "sim": float(emb(w) @ r),
                 "dur": torchaudio.info(w).num_frames / torchaudio.info(w).sample_rate, "hyp": cc.convert(hyp)})
    print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
tot = sum(ed(norm(t), norm(x["hyp"])) for t, x in zip(lines, rows)) / sum(len(norm(t)) for t in lines[:len(rows)])
print(json.dumps({"summary": {"cer_corpus": tot, "sim_mean": float(np.mean([x["sim"] for x in rows])), "n": len(rows)}}))
