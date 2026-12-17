"""Run one audiocpp_cli batch over the test set with a voice reference, sampling peak VRAM/RAM.
usage: run_bench.py <exe> <model.gguf> <tag> [extra cli args...]
env: REF_WAV, REF_TEXT (reference clip and a file with its transcript; required),
     TESTSET (default data/testset30.txt), SEED (default 42), OUT_ROOT (default ./out)"""
import json, os, subprocess, sys, threading, time, psutil, pynvml
from pathlib import Path
H = Path(__file__).resolve().parents[1]
exe, model, tag, extra = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
out = Path(os.environ.get("OUT_ROOT", H / "out")) / tag; out.mkdir(parents=True, exist_ok=True)
ref_text = Path(os.environ["REF_TEXT"]).read_text(encoding="utf8").strip()
cmd = [exe, "--task", "tts", "--family", "fish_drama3", "--backend", "cuda", "--mode", "offline", "--model", model,
       "--batch-text-file", str(Path(os.environ.get("TESTSET", H / "data/testset30.txt")).resolve()), "--batch-manifest-out", str(out / "manifest.json"),
       "--voice-ref", str(Path(os.environ["REF_WAV"]).resolve()), "--request-option", f"reference_text={ref_text}",
       "--seed", os.environ.get("SEED", "42"), "--threads", "6", "--session-option", "fish_drama3.context_length=2048",
       "--out-dir", str(out)] + extra
pynvml.nvmlInit(); g = pynvml.nvmlDeviceGetHandleByIndex(0)
base_vram = pynvml.nvmlDeviceGetMemoryInfo(g).used; base_ram = psutil.virtual_memory().used
peak = {"vram": 0, "ram": 0}; done = False
def sample():
    while not done:
        peak["vram"] = max(peak["vram"], pynvml.nvmlDeviceGetMemoryInfo(g).used - base_vram)
        peak["ram"] = max(peak["ram"], psutil.virtual_memory().used - base_ram)
        time.sleep(0.25)
t = threading.Thread(target=sample, daemon=True); t.start()
t0 = time.monotonic()
p = subprocess.run(cmd, cwd=out, capture_output=True, text=True, encoding="utf-8", errors="replace")
wall = time.monotonic() - t0; done = True; t.join()
(out / "stdout.log").write_text(p.stdout, encoding="utf8"); (out / "stderr.log").write_text(p.stderr, encoding="utf8")
print(json.dumps({"tag": tag, "rc": p.returncode, "wall_s": round(wall, 1), "peak_vram_gib": round(peak["vram"] / 2**30, 2),
                  "peak_ram_gib": round(peak["ram"] / 2**30, 2), "extra": extra}))
