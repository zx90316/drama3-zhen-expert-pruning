"""Fish Audio Drama 3 (audio.cpp GGUF) for ComfyUI, exposing the model's full feature set.

* plain TTS (no reference) or zero-shot voice cloning
* multi-speaker dialogue: up to 16 reference voices selected with <|speaker:N|> tags (N = 0..15)
* inline event / acting cues such as [laughs] or [sighs]
* continuation and editing through earlier takes (VQ codes), chained between nodes
* long-form chunking, all sampling controls, model / offload / context selection

Every request runs audiocpp_cli in a short-lived subprocess, so no VRAM stays resident.
Runtime paths and defaults come from config.json next to this file (copy config.example.json).
engine/cut_ref.py and engine/transcribe_ref.py run under `ref_python` (numpy, soundfile, openai-whisper),
so ComfyUI's own environment gets no new packages.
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
ENGINE = Path(CFG.get("engine_dir") or HERE / "engine")      # cut_ref.py / transcribe_ref.py
REF_PY = Path(CFG["ref_python"])                              # python with soundfile + openai-whisper
MODELS_DIR = Path(CFG.get("models_dir") or Path(CFG["model"]).parent)
DEFAULT_MODEL = Path(CFG["model"]).name
SUB = "DramaClone"
CHUNK_MODES = ["tag_aware", "word_budget", "endline", "japanese"]
REF_LANGS = ["zh", "auto", "en", "ja", "ko", "yue", "fr", "de", "es", "ru"]
TAG_HELP = ("Drama 3 text controls: <|speaker:N|> (N=0..15) switches to the voice registered as speaker N; "
            "[laughs], [sighs] or other bracketed cues place an event or acting direction where it should land. "
            "Long text is split into chunks automatically.")


def _out_dir(*parts):
    d = Path(folder_paths.get_output_directory()) / SUB
    for p in parts:
        d = d / p
    d.mkdir(parents=True, exist_ok=True)
    return d


def _run_json(cmd, timeout):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run(cmd, cwd=ENGINE, env=env, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError(f"{Path(cmd[4]).name} failed: " + (r.stderr or r.stdout)[-2200:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def _read_wav(path):
    """Mono float32 samples from a PCM16/PCM24 or IEEE-float WAV."""
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise RuntimeError("not a WAV file")
    pos, fmt, pcm = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            pcm = body
        pos += 8 + size + (size & 1)
    tag, channels, rate, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == 0xFFFE:
        tag = struct.unpack("<H", fmt[24:26])[0]
    if tag == 3 and bits == 32:
        x = np.frombuffer(pcm, "<f4")
    elif tag == 1 and bits == 16:
        x = np.frombuffer(pcm, "<i2").astype("float32") / 32768
    elif tag == 1 and bits == 24:
        b = np.frombuffer(pcm, np.uint8).reshape(-1, 3).astype(np.int32)
        x = ((b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)) << 8 >> 8).astype("float32") / 8388608
    else:
        raise RuntimeError(f"unsupported WAV format tag={tag} bits={bits}")
    x = x.reshape(-1, channels).mean(axis=1) if channels > 1 else x
    if not x.size or not np.isfinite(x).all() or np.abs(x).max() < 0.005:
        raise RuntimeError("Drama 3 returned empty or silent audio")
    return np.ascontiguousarray(x, dtype=np.float32), rate


def _write_wav_f32(path, samples, rate):
    x = np.ascontiguousarray(samples, dtype="<f4")
    hdr = b"RIFF" + struct.pack("<I", 36 + x.nbytes) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 3, 1, rate, rate * 4, 4, 32) + b"data" + struct.pack("<I", x.nbytes)
    Path(path).write_bytes(hdr + x.tobytes())


def _input_file(rel):
    input_dir = Path(folder_paths.get_input_directory()).resolve()
    p = (input_dir / rel.strip().replace("\\", "/")).resolve()
    if input_dir not in p.parents or not p.is_file():
        raise FileNotFoundError(f"Audio not found in the ComfyUI input folder: {rel}")
    return p


def prepare_reference(source, start, seconds, text="", language="zh", audio=None, transcribe=True):
    """Cut a mono reference clip into output/DramaClone/refs (content-addressed) and resolve its transcript.

    source: path relative to the ComfyUI input folder; ignored when `audio` (a ComfyUI AUDIO dict) is given.
    """
    refs = _out_dir("refs")
    with tempfile.TemporaryDirectory(dir=refs) as tmp:
        if audio is not None:
            src = Path(tmp) / "src.wav"
            _write_wav_f32(src, audio["waveform"][0].float().mean(dim=0).cpu().numpy(), int(audio["sample_rate"]))
        else:
            src = _input_file(source)
        cut = Path(tmp) / "cut.wav"
        _run_json([str(REF_PY), "-I", "-X", "utf8", str(ENGINE / "cut_ref.py"), str(src),
                   repr(float(start)), repr(float(seconds)), str(cut)], 120)
        key = hashlib.sha1(cut.read_bytes()).hexdigest()
        wav = refs / f"{key}.wav"
        if not wav.exists():
            cut.replace(wav)
    text = (text or "").strip()
    if not text and transcribe:
        cache_file = _out_dir() / "ref_transcripts.json"
        cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
        ckey = key if language == "zh" else f"{key}:{language}"   # zh keeps the v1 cache keys
        text = cache.get(ckey, "")
        if not text:
            text = _run_json([str(REF_PY), "-I", "-X", "utf8", str(ENGINE / "transcribe_ref.py"),
                              str(wav), CFG.get("whisper_model", "small"), language], 600)["text"]
            if not text:
                raise RuntimeError("Whisper returned no text for the reference segment; pass reference_text")
            cache[ckey] = text
            cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return str(wav), text


def _tagged(speaker, text):
    speaker = int(speaker)
    if not 0 <= speaker <= 15:
        raise ValueError("speaker must be 0..15")
    body = text.strip()
    return body if body.startswith("<|speaker:") else f"<|speaker:{speaker}|> {body}"


def _speaker_entry(speaker, wav, text):
    return {"speaker": int(speaker), "audio_path": wav, "text": _tagged(speaker, text)}


def _speakers_from_json(raw):
    raw = (raw or "").strip()
    if not raw:
        return []
    items = json.loads(raw)
    if isinstance(items, dict):
        items = [items]
    out = []
    for i, it in enumerate(items):
        spk = it.get("speaker", i)
        if "vq_codes" in it:          # pre-encoded voice
            out.append({"speaker": int(spk), "vq_codes": it["vq_codes"], "text": _tagged(spk, it["text"])})
            continue
        wav, text = prepare_reference(it["audio"], it.get("start", 0.0), it.get("seconds", 12.0),
                                      it.get("text", ""), it.get("language", "zh"))
        out.append(_speaker_entry(spk, wav, text))
    return out


def _take_file(name):
    takes = _out_dir("takes")
    p = Path(name)
    p = p if p.is_absolute() else takes / p.name
    if p.suffix != ".json":
        p = p.with_suffix(".json")
    if not p.is_file():
        raise FileNotFoundError(f"Drama 3 take not found: {name}")
    return p


def _history_from_json(raw):
    """previous_takes_json items: take file name (from an earlier run), plain text (generated first),
    {"take": name}, {"text", "audio", "start"?, "seconds"?} or {"text", "vq_codes"}."""
    raw = (raw or "").strip()
    if not raw:
        return []
    items = json.loads(raw)
    if not isinstance(items, list):
        items = [items]
    out = []
    for it in items:
        if isinstance(it, str):
            if it.endswith(".json") or it.startswith("drama_take_"):
                out.append(json.loads(_take_file(it).read_text(encoding="utf-8")))
            else:
                out.append(it)
        elif "take" in it:
            out.append(json.loads(_take_file(it["take"]).read_text(encoding="utf-8")))
        elif "vq_codes" in it:
            out.append({"text": it["text"], "vq_codes": it["vq_codes"]})
        else:
            wav, _ = prepare_reference(it["audio"], it.get("start", 0.0), it.get("seconds", 30.0),
                                       transcribe=False)
            out.append({"text": it["text"], "audio_path": wav})
    return out


def _kv_lines(raw):
    out = {}
    for line in (raw or "").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            k, sep, v = line.partition("=")
            if not sep:
                raise ValueError(f"option '{line}' must be key=value")
            out[k.strip()] = v.strip()
    return out


def _models():
    found = sorted(p.name for p in MODELS_DIR.glob("*.gguf"))
    if DEFAULT_MODEL in found:
        found.remove(DEFAULT_MODEL)
    return [DEFAULT_MODEL] + found


class Drama3Speaker:
    """Register one reference voice as <|speaker:N|>; chain several to build a dialogue cast."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "speaker": ("INT", {"default": 1, "min": 0, "max": 15, "tooltip": "Voice id used by <|speaker:N|> in the text."}),
            "reference_audio": ("STRING", {"default": "voice_ref/character.wav",
                                           "tooltip": "Path relative to the ComfyUI input folder. Ignored when 'audio' is connected."}),
            "reference_text": ("STRING", {"multiline": True, "default": "",
                                          "tooltip": "Exact transcript of the reference segment. Empty = Whisper (cached)."}),
            "reference_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1}),
            "reference_seconds": ("FLOAT", {"default": 12.0, "min": 2.0, "max": 30.0, "step": 0.1}),
            "reference_language": (REF_LANGS, {"default": "zh", "tooltip": "Whisper language when reference_text is empty."}),
        }, "optional": {
            "audio": ("AUDIO",),
            "speakers": ("DRAMA3_SPEAKERS", {"tooltip": "Earlier speakers to extend."}),
        }}

    RETURN_TYPES = ("DRAMA3_SPEAKERS", "STRING")
    RETURN_NAMES = ("speakers", "reference_text_used")
    FUNCTION = "build"
    CATEGORY = "audio/Drama3"

    def build(self, speaker, reference_audio, reference_text, reference_start, reference_seconds,
              reference_language, audio=None, speakers=None):
        wav, text = prepare_reference(reference_audio, reference_start, reference_seconds, reference_text,
                                      reference_language, audio)
        return (list(speakers or []) + [_speaker_entry(speaker, wav, text)], text)


class DramaCloneTTS:
    """Drama 3 speech generation with every runtime feature exposed ."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text": ("STRING", {"multiline": True, "default": "今天天氣很好，我們一起出去走走吧。", "tooltip": TAG_HELP}),
            "reference_audio": ("STRING", {"default": "voice_ref/character.wav",
                                           "tooltip": "Voice for <|speaker:0|>, relative to the input folder. "
                                                      "Empty = no main reference (plain TTS unless speakers are given)."}),
            "reference_text": ("STRING", {"multiline": True, "default": "",
                                          "tooltip": "Exact transcript of the reference segment. Empty = Whisper (cached)."}),
            "reference_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1}),
            "reference_seconds": ("FLOAT", {"default": 12.0, "min": 2.0, "max": 30.0, "step": 0.1}),
            "seed": ("INT", {"default": 13, "min": 0, "max": 2147483647}),
            "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                      "tooltip": "0 = greedy first draws."}),
            "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
        }, "optional": {
            "speakers": ("DRAMA3_SPEAKERS", {"tooltip": "Extra voices from 'Drama 3 Speaker' nodes."}),
            "history": ("DRAMA3_TAKES", {"tooltip": "Earlier takes to continue from or edit (from another Drama 3 node)."}),
            "reference_audio_input": ("AUDIO", {"tooltip": "Overrides reference_audio for speaker 0."}),
            "speakers_json": ("STRING", {"multiline": True, "default": "",
                                         "tooltip": 'API form of speakers: [{"speaker":1,"audio":"voice_ref/b.wav",'
                                                    '"text":"...","start":0,"seconds":10,"language":"zh"}]'}),
            "previous_takes_json": ("STRING", {"multiline": True, "default": "",
                                               "tooltip": 'Continuation/edit history, oldest first: take file names returned '
                                                          'by earlier runs, plain text (generated first), {"take":name}, '
                                                          '{"text":..,"audio":"voice_ref/x.wav"} or {"text":..,"vq_codes":[[..]x10]}.'}),
            "reference_language": (REF_LANGS, {"default": "zh"}),
            "model": (_models(), {"default": DEFAULT_MODEL}),
            "top_k": ("INT", {"default": 4097, "min": 1, "max": 4097, "tooltip": "4097 = no cap (recommended)."}),
            "max_tokens": ("INT", {"default": 1024, "min": 1, "max": 8192,
                                   "tooltip": "Max acoustic frames per text chunk (~21.5 frames/s)."}),
            "text_chunk_size": ("INT", {"default": 128, "min": 1, "max": 4096}),
            "text_chunk_mode": (CHUNK_MODES, {"default": "tag_aware"}),
            "skip_empty_chunks": ("BOOLEAN", {"default": False}),
            "context_length": ("INT", {"default": 2048, "min": 256, "max": 16384, "step": 256,
                                       "tooltip": "Prompt + references + history + generation rows. Larger uses more VRAM."}),
            "cpu_expert_layers": ("INT", {"default": -1, "min": -1, "max": 40,
                                          "tooltip": "-1 = auto (0 for files up to 22 GiB such as the pruned P95, 4 above)."}),
            "codec_window_frames": ("INT", {"default": 0, "min": 0, "max": 4096,
                                            "tooltip": "0 = decode whole take at once; 32 bounds codec VRAM for long takes."}),
            "output_gain_db": ("FLOAT", {"default": 0.0, "min": -30.0, "max": 30.0, "step": 0.5}),
            "extra_request_options": ("STRING", {"multiline": True, "default": "",
                                                 "tooltip": "key=value per line, passed as --request-option (overrides the above)."}),
            "extra_session_options": ("STRING", {"multiline": True, "default": "",
                                                 "tooltip": "key=value per line, passed as --session-option (overrides the above)."}),
        }}

    RETURN_TYPES = ("AUDIO", "STRING", "DRAMA3_TAKES", "STRING")
    RETURN_NAMES = ("audio", "reference_text_used", "takes", "info")
    FUNCTION = "synthesize"
    CATEGORY = "audio/Drama3"
    OUTPUT_NODE = True

    def synthesize(self, text, reference_audio, reference_text, reference_start, reference_seconds, seed,
                   temperature, top_p, speakers=None, history=None, reference_audio_input=None,
                   speakers_json="", previous_takes_json="", reference_language="zh", model=DEFAULT_MODEL,
                   top_k=4097, max_tokens=1024, text_chunk_size=128, text_chunk_mode="tag_aware",
                   skip_empty_chunks=False, context_length=2048, cpu_expert_layers=-1, codec_window_frames=0,
                   output_gain_db=0.0, extra_request_options="", extra_session_options=""):
        text = text.strip()
        if not 0 < len(text) <= 20000:
            raise ValueError("text must be 1-20000 characters")
        model_path = MODELS_DIR / Path(model).name
        if not model_path.is_file():
            raise FileNotFoundError(f"model not found: {model_path}")

        # Voices: main reference = speaker 0, then linked speakers, then API speakers (prompt order).
        refs, ref_used = [], ""
        if reference_audio_input is not None or reference_audio.strip():
            wav, ref_used = prepare_reference(reference_audio, reference_start, reference_seconds, reference_text,
                                              reference_language, reference_audio_input)
            refs.append(_speaker_entry(0, wav, ref_used))
        refs += list(speakers or []) + _speakers_from_json(speakers_json)

        # History: linked takes first, then API takes (oldest first).
        takes_in = list(history or [])
        hist = [json.loads(Path(p).read_text(encoding="utf-8")) for p in takes_in] + _history_from_json(previous_takes_json)

        size_gib = model_path.stat().st_size / 1024 ** 3
        cpu_layers = cpu_expert_layers if cpu_expert_layers >= 0 else (4 if size_gib > 22 else 0)
        session = {"fish_drama3.perf_mode": "cuda_perf", "fish_drama3.context_length": str(context_length),
                   "moe_cpu_expert_layers": str(cpu_layers),
                   "fish_drama3.reference_cache_dir": str(_out_dir("cache"))}
        for opt in CFG.get("session_options", []):
            k, _, v = opt.partition("=")
            session.setdefault(k, v)
        if codec_window_frames:
            session["fish_drama3.codec_window_frames"] = str(codec_window_frames)
        session.update(_kv_lines(extra_session_options))

        request = {"temperature": repr(float(temperature)), "top_p": repr(float(top_p)), "top_k": str(top_k),
                   "max_tokens": str(max_tokens), "text_chunk_size": str(text_chunk_size),
                   "text_chunk_mode": text_chunk_mode, "skip_empty_chunks": str(bool(skip_empty_chunks)).lower()}
        for opt in CFG.get("request_options", []):
            k, _, v = opt.partition("=")
            request.setdefault(k, v)

        target = _out_dir()
        takes_dir = _out_dir("takes")
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            tmp = Path(tmp)
            if refs:
                request["references"] = json.dumps(
                    [{k: v for k, v in x.items() if k != "speaker"} for x in refs], ensure_ascii=False)
                if len(request["references"]) > 24000:
                    raise ValueError("references are too long for the command line; use audio references instead of vq_codes")
            if hist:
                hfile = tmp / "previous_takes.json"
                hfile.write_text(json.dumps(hist, ensure_ascii=False), encoding="utf-8")
                request["previous_takes_file"] = str(hfile)
            request.update(_kv_lines(extra_request_options))

            wav, art = tmp / "voice.wav", tmp / "art"
            cmd = [CFG["exe"], "--task", "clon" if refs else "tts", "--family", "fish_drama3", "--backend", "cuda",
                   "--mode", "offline", "--model", str(model_path), "--text", text, "--seed", str(seed),
                   "--threads", str(CFG.get("threads", 6)), "--out", str(wav), "--out-dir", str(art),
                   "--out-format", "float32"]
            if output_gain_db:
                cmd += ["--output-gain-db", repr(float(output_gain_db)), "--peak-policy", "lookahead"]
            for k, v in session.items():
                cmd += ["--session-option", f"{k}={v}"]
            for k, v in request.items():
                cmd += ["--request-option", f"{k}={v}"]

            # Evict only as much cached ComfyUI model weight as the subprocess needs.
            if model_path.name == DEFAULT_MODEL and cpu_layers == 0 and CFG.get("vram_gib"):
                vram = CFG["vram_gib"]
            else:
                vram = min(23.5, size_gib * (40 - cpu_layers) / 40 + 2.5)
            model_management.free_memory(int(vram * 1024 ** 3), model_management.get_torch_device())
            model_management.soft_empty_cache()
            timeout = CFG.get("timeout_s", 900) + 3 * len(text) + 60 * len(hist)
            r = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW)
            if r.returncode != 0 or not wav.is_file():
                raise RuntimeError("audiocpp_cli failed: " + (r.stderr or r.stdout)[-2200:])
            audio, sample_rate = _read_wav(wav)
            stem = "drama_clone_" + uuid4().hex[:12]
            wav.replace(target / f"{stem}.wav")

            info = {"model": model_path.name, "seed": seed, "speakers": [x["speaker"] for x in refs],
                    "history_takes": len(hist), "seconds": round(audio.size / sample_rate, 2)}
            for line in r.stdout.splitlines():
                if line.startswith("custom_schema_output="):
                    info.update(json.loads(line.partition("=")[2]).get("data", {}))
            take_name = ""
            for f in art.glob("drama3_take*"):
                obj = json.loads(f.read_text(encoding="utf-8"))
                if "payload_hex" in obj:
                    obj = json.loads(bytes.fromhex(obj["payload_hex"]).decode("utf-8"))
                take_name = stem.replace("drama_clone_", "drama_take_") + ".json"
                (takes_dir / take_name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
            info["take"] = take_name
            if info.get("reached_limit"):
                info["warning"] = ("generation budget reached; audio may be cut off "
                                   "(raise max_tokens/context_length or shorten text_chunk_size)")
        takes_out = takes_in + ([str(takes_dir / take_name)] if take_name else [])
        info_s = json.dumps(info, ensure_ascii=False)
        waveform = torch.from_numpy(audio)[None, None, :]
        return {"ui": {"text": [ref_used, info_s],
                       "audio": [{"filename": f"{stem}.wav", "subfolder": SUB, "type": "output"}]},
                "result": ({"waveform": waveform, "sample_rate": sample_rate}, ref_used, takes_out, info_s)}


NODE_CLASS_MAPPINGS = {"DramaCloneTTS": DramaCloneTTS, "Drama3Speaker": Drama3Speaker}
NODE_DISPLAY_NAME_MAPPINGS = {"DramaCloneTTS": "Drama 3 TTS (full features, GGUF)",
                              "Drama3Speaker": "Drama 3 Speaker (reference voice)"}
