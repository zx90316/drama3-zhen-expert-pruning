"""Cut a mono PCM16 reference segment: python cut_ref.py in_audio start_s seconds out.wav"""
import json, sys
import numpy as np
import soundfile as sf

src, start_s, seconds, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
info = sf.info(src)
start = int(start_s * info.samplerate)
if start >= info.frames:
    raise SystemExit(f"reference_start is past the end of the file ({info.duration:.1f} s)")
clip, sr = sf.read(src, start=start, frames=int(seconds * info.samplerate), dtype="float32", always_2d=True)
clip = clip.mean(axis=1)
if clip.size < sr * 2 or np.max(np.abs(clip)) < 0.01:
    raise SystemExit("Reference segment is shorter than 2 s or silent")
sf.write(out, clip, sr, subtype="PCM_16")
print(json.dumps({"seconds": round(clip.size / sr, 2), "sample_rate": sr, "file_seconds": round(info.duration, 2)}))
