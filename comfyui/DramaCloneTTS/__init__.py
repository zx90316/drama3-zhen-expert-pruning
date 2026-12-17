"""Zero-shot voice clone TTS with Fish Audio Drama 3 (audio.cpp GGUF) in a short-lived subprocess.

The audio.cpp process loads the model for one request and exits, so no VRAM stays resident.
Runtime, model and session options come from config.json next to this file (copy config.example.json).
cut_ref.py / transcribe_ref.py run under `ref_python` (needs numpy, soundfile, openai-whisper), so ComfyUI's
own environment gets no new packages.
"""
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

import folder_paths
import numpy as np
import torch
from comfy import model_management

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
REF_ENGINE = Path(CFG.get("ref_engine_dir") or HERE)  # folder holding cut_ref.py / transcribe_ref.py
REF_PY = Path(CFG["ref_python"])                  # python with soundfile + whisper


def _run_json(cmd, timeout, cwd):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError(f"{Path(cmd[1]).name} failed: " + r.stderr[-2200:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def _read_wav(path):
    """Mono float32 samples from a PCM16 or IEEE-float WAV."""
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise RuntimeError("not a WAV file")
    pos, fmt, pcm = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            pcm = body
        pos += 8 + size + (size & 1)
    tag, channels, rate, _, _, bits = fmt
    if tag == 0xFFFE:
        tag = struct.unpack("<H", data[data.index(b"fmt ") + 8 + 24:][:2])[0]
    if tag == 3 and bits == 32:
        x = np.frombuffer(pcm, "<f4")
    elif tag == 1 and bits == 16:
        x = np.frombuffer(pcm, "<i2").astype("float32") / 32768
    else:
        raise RuntimeError(f"unsupported WAV format tag={tag} bits={bits}")
    x = x.reshape(-1, channels).mean(axis=1) if channels > 1 else x
    if not x.size or not np.isfinite(x).all() or np.abs(x).max() < 0.005:
        raise RuntimeError("Drama 3 returned empty or silent audio")
    return np.ascontiguousarray(x, dtype=np.float32), rate


class DramaCloneTTS:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text": ("STRING", {"multiline": True, "default": "今天天氣很好，我們一起出去走走吧。"}),
            "reference_audio": ("STRING", {"default": "voice_ref/character.wav",
                                           "tooltip": "Path relative to the ComfyUI input folder (wav/flac/ogg)."}),
            "reference_text": ("STRING", {"multiline": True, "default": "",
                                          "tooltip": "Exact transcript of the reference segment. Empty = auto Whisper-small (cached)."}),
            "reference_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1}),
            "reference_seconds": ("FLOAT", {"default": 12.0, "min": 3.0, "max": 30.0, "step": 0.1}),
            "seed": ("INT", {"default": 13, "min": 0, "max": 2147483647}),
            "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05}),
            "top_p": ("FLOAT", {"default": 0.9, "min": 0.1, "max": 1.0, "step": 0.01}),
        }}

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "reference_text_used")
    FUNCTION = "synthesize"
    CATEGORY = "audio/TTS"
    OUTPUT_NODE = True

    def synthesize(self, text, reference_audio, reference_text, reference_start, reference_seconds, seed,
                   temperature, top_p):
        text = text.strip()
        if not 0 < len(text) <= 400:
            raise ValueError("Use 1-400 characters per request. Split longer narration at sentence boundaries.")
        input_dir = Path(folder_paths.get_input_directory()).resolve()
        ref_path = (input_dir / reference_audio.strip().replace("\\", "/")).resolve()
        if input_dir not in ref_path.parents or not ref_path.is_file():
            raise FileNotFoundError(f"Reference audio not found in input folder: {reference_audio}")

        target = Path(folder_paths.get_output_directory()) / "DramaClone"
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            tmp = Path(tmp)
            ref_wav = tmp / "ref.wav"
            _run_json([str(REF_PY), "-I", "-X", "utf8", str(REF_ENGINE / "cut_ref.py"), str(ref_path),
                       repr(float(reference_start)), repr(float(reference_seconds)), str(ref_wav)], 120, REF_ENGINE)

            reference_text = reference_text.strip()
            if not reference_text:
                key = hashlib.sha1(ref_wav.read_bytes()).hexdigest()
                cache_file = target / "ref_transcripts.json"
                cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
                reference_text = cache.get(key, "")
                if not reference_text:
                    reference_text = _run_json([str(REF_PY), "-I", "-X", "utf8", str(REF_ENGINE / "transcribe_ref.py"),
                                                str(ref_wav), "small"], 600, REF_ENGINE)["text"]
                    if not reference_text:
                        raise RuntimeError("Whisper returned no text for the reference segment; pass reference_text")
                    cache[key] = reference_text
                    cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")

            wav = tmp / "voice.wav"
            cmd = [CFG["exe"], "--task", "tts", "--family", "fish_drama3", "--backend", "cuda", "--mode", "offline",
                   "--model", CFG["model"], "--text", text, "--voice-ref", str(ref_wav),
                   "--request-option", f"reference_text={reference_text}",
                   "--request-option", f"temperature={temperature}", "--request-option", f"top_p={top_p}",
                   "--seed", str(seed), "--threads", str(CFG.get("threads", 6)), "--out", str(wav)]
            for opt in CFG.get("session_options", []):
                cmd += ["--session-option", opt]
            for opt in CFG.get("request_options", []):
                cmd += ["--request-option", opt]
            # Evict only as much cached ComfyUI model weight as the subprocess needs.
            model_management.free_memory(int(CFG["vram_gib"] * 1024 ** 3), model_management.get_torch_device())
            model_management.soft_empty_cache()
            r = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=CFG.get("timeout_s", 900), creationflags=subprocess.CREATE_NO_WINDOW)
            if r.returncode != 0 or not wav.is_file():
                raise RuntimeError("audiocpp_cli failed: " + (r.stderr or r.stdout)[-2200:])
            audio, sample_rate = _read_wav(wav)
            saved = "drama_clone_" + uuid4().hex[:12] + ".wav"
            wav.replace(target / saved)
        waveform = torch.from_numpy(audio)[None, None, :]
        return {"ui": {"text": [reference_text],
                       "audio": [{"filename": saved, "subfolder": "DramaClone", "type": "output"}]},
                "result": ({"waveform": waveform, "sample_rate": sample_rate}, reference_text)}


NODE_CLASS_MAPPINGS = {"DramaCloneTTS": DramaCloneTTS}
NODE_DISPLAY_NAME_MAPPINGS = {"DramaCloneTTS": "Voice Clone TTS (Drama 3 GGUF, reference audio)"}
