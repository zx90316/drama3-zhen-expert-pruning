"""Transcribe a short reference clip (CPU, openai-whisper) and print the text as JSON.

usage: python transcribe_ref.py clip.wav [model_name]
"""
import json, sys
import whisper

clip = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "small"
model = whisper.load_model(name, device="cpu")
result = model.transcribe(clip, language="zh", fp16=False, temperature=0.0,
                          initial_prompt="以下是一段臺灣華語的繁體中文逐字稿，包含標點符號。")
print(json.dumps({"text": result["text"].strip()}, ensure_ascii=False))
