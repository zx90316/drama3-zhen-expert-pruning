"""Transcribe a short reference clip on CPU with openai-whisper and print {"text", "language"} as JSON.

usage: python transcribe_ref.py clip.wav [model_name] [language|auto]
"""
import json
import sys

import whisper

clip = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "small"
lang = sys.argv[3] if len(sys.argv) > 3 else "zh"
lang = None if lang in ("", "auto") else lang
prompt = "以下是一段臺灣華語的繁體中文逐字稿，包含標點符號。" if lang == "zh" else None
model = whisper.load_model(name, device="cpu")
result = model.transcribe(clip, language=lang, fp16=False, temperature=0.0, initial_prompt=prompt)
print(json.dumps({"text": result["text"].strip(), "language": result.get("language", lang)}, ensure_ascii=False))
