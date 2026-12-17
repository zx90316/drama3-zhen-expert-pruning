# Drama 3 zh/en expert pruning: fitting Fish Audio Drama 3 on one 24 GB GPU

**Built with Fish Audio.** Ready-to-use pruned model: **[CWTchen/drama-3-zhen-p95-GGUF](https://huggingface.co/CWTchen/drama-3-zhen-p95-GGUF)** (18.3 GB, Fish Audio Community License v1.0).

[繁體中文說明在下方](#繁體中文)

Fish Audio **Drama 3** is a 35B-parameter MoE TTS model: 40 layers, 256 routed experts per layer, top-8 routing, and about 3B parameters active per token. A Q4_K_S GGUF of the full model is 24.6 GB. That is too large to fit on an RTX 3090 (24 GB) together with its runtime buffers, so it has to push part of the experts to the CPU.

This repo shows that **for Mandarin (Taiwan) and zh/en code-switched speech, about a third of the routed experts can be removed with no measurable loss**. Experts are selected per layer from routing statistics that the model itself produces. The result:

| | Full Q4_K_S | **Pruned P95 (this repo)** |
|---|---|---|
| File | 24.6 GB | **18.3 GB** |
| Experts | 10,240 | **6,670** (per layer 132–223) |
| Placement | 4 layers of experts on CPU | **everything on GPU** |
| Peak VRAM | 22.3 GiB | **18.1 GiB** |
| Generation RTF | 0.44 | **0.30** |
| CER (60 sentences, Whisper large-v3) | 1.10 % | **1.26 %** |
| Speaker similarity ECAPA / CAM++ | 0.756 / 0.851 | **0.755 / 0.855** |

The repo contains:
- a small patch to [audio.cpp](https://github.com/0xShug0/audio.cpp) that dumps per-layer expert routing counts;
- an expert selector;
- a pruner that edits a `fish_drama3` GGUF in place of re-converting;
- the routing profiles and keep lists we used;
- benchmark and scoring scripts;
- all raw scores;
- a full-feature ComfyUI node (TTS, cloning, multi-speaker dialogue, event tags, continuation/editing, long-form) that runs the pruned model in a short-lived subprocess, so it uses no resident VRAM.

**Download the pruned P95 GGUF from Hugging Face: [CWTchen/drama-3-zhen-p95-GGUF](https://huggingface.co/CWTchen/drama-3-zhen-p95-GGUF)**. It ships with the Fish Audio LICENSE and a NOTICE that describes the modification. This GitHub repo holds no weights; to build P95, P98 or your own coverage level from a full Drama 3 GGUF, follow [How to reproduce](#how-to-reproduce) (about 15 minutes).

## Results

Test conditions:
- **Hardware:** RTX 3090 24 GB, Ryzen 5 8600G, 32 GB RAM, NVMe SSD, Windows 11.
- **Runtime:** audio.cpp `v0.9.8-mr3-acemusic`, CUDA 12.4 build, with `fish_drama3.perf_mode=cuda_perf` and `fish_drama3.context_length=2048`.
- **Test set:** 30 sentences ([data/testset30.txt](data/testset30.txt)): 24 Traditional-Chinese Mandarin and 6 zh/en code-switched. 20 of them never appear in the calibration text.
- **Seeds:** two per Drama model (42 and 2026), so 60 utterances each.
- **Voice reference:** a single 17.2 s Taiwanese-Mandarin female clip with its transcript.

Metrics:
- **CER:** Whisper large-v3 transcription. Both sides are converted to Taiwan Traditional with OpenCC `s2twp`, digits are converted to Chinese numerals, and punctuation and spaces are removed. CER is computed over the whole corpus.
- **Speaker similarity:** cosine to the reference using two encoders, CAM++ and SpeechBrain ECAPA (VoxCeleb).
- **RTF:** generation wall time divided by audio duration, using audio.cpp's per-request timing.
- **Load:** one-time model load plus CUDA warm-up in batch mode.

| Model | File GB | Experts kept | Routing coverage | Peak VRAM GiB | Peak RAM GiB | Load s | RTF | CER % | CAM++ sim | ECAPA sim | Lines CER>20% | Sentences |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Drama 3 full Q4_K_S (`moe_cpu_expert_layers=4`) | 24.6 | 10240 | 100 % | 22.3 | 19.45 | 44.6 | 0.44 | **1.10** | 0.851 | 0.756 | 0 | 60 |
| Pruned P98 (all on GPU) | 20.16 | 7731 | 98 % | 19.85 | 18.2 | 33.4 | 0.31 | 1.18 | 0.855 | **0.764** | 0 | 60 |
| **Pruned P95 (all on GPU)** | **18.28** | 6670 | 95 % | **18.1** | 17.53 | 29.8 | **0.30** | 1.26 | 0.855 | 0.755 | 0 | 60 |
| Pruned P90 (all on GPU) | 16.32 | 5563 | 90 % | 16.27 | 15.37 | 24.2 | 0.30 | 2.18 | 0.852 | 0.755 | 0 | 60 |
| [alexwengg/drama-3-e64-zh-en](https://huggingface.co/alexwengg/drama-3-e64-zh-en) → Q4_K (all on GPU) | 11.33 | 2752 | 51 % | 11.62 | 10.75 | 7.1 | 0.29 | 25.23 | 0.783 | 0.732 | 26 | 60 |
| *BreezyVoice (a different 0.5B model, for reference)* | 2.2 | — | — | 6.11 | — | 11.2 / sentence | 1.86 | 1.85 | 0.880 | 0.814 | 1 | 30 |

Raw data:
- per-sentence transcripts, CER, similarity and durations are in [results/runs/](results/runs/);
- [tools/report.py](tools/report.py) rebuilds the table from those files.

### What we found
1. **Pruning by routing coverage works; pruning to a fixed count does not.**
   - Every pruned model above keeps, in each layer, the smallest set of experts that covers X % of that layer's routing hits on zh/en text.
   - At 95 % and 98 % coverage, quality is within noise of the full model. The few errors are almost all the same Whisper homophone errors the full model also gets.
   - At 90 %, English terms inside Chinese sentences break first: "VS Code" becomes "EVS Code" and "RTX" becomes "AIR TS".
   - The public `e64-zh-en` checkpoint keeps 64 experts in every layer. On our zh/en routing profile that covers only 51 % of routing mass on average, and 29 % in the worst layer. It produced a 25 % CER.
2. **Routing is not very sparse for Mandarin.**
   - Only 0–30 experts per layer were never selected across 95,169 routed tokens.
   - Mean coverage at a fixed K per layer:

     | K | 64 | 96 | 128 | 160 | 192 |
     |---|---|---|---|---|---|
     | Coverage | 65.9 % | 78.9 % | 87.8 % | 93.8 % | 97.5 % |

   - Early layers need the most experts: P95 keeps about 220 in layers 0–2 and fewer in later layers.
3. **A "Strata-style" on-demand expert cache is about 7× slower than pruning** on this hardware.
   - The cache tested was audio.cpp `moe_disk_experts` with a per-layer cache.
   - With 128 cache slots per layer, each sentence took about 18 s, compared with 2–3.6 s for the full model with 4 CPU layers.
   - TTS decodes one token per step, so cache misses cannot be batched away.

   Pruning is the offline version of the same idea: profile once, then drop what the profile says you don't need.
4. **Pruning makes the model faster as well as smaller**, because everything stays on the GPU. Single-request latency through the ComfyUI node:
   - 14 s when the GGUF is in the OS file cache;
   - 29 s cold from SSD.

   Almost all of that is loading; generation itself is 0.3× real time.

### Caveats
- One voice reference, one language mix, and 30 sentences. The CER differences between full, P98 and P95 amount to about one sentence.
- CAM++ favours BreezyVoice, which conditions on CAM++ embeddings. ECAPA was added as a neutral check, and it also ranks BreezyVoice higher on timbre for this reference. Drama 3 wins on CER, speed, 44.1 kHz output and English.
- No router re-fitting or distillation was done. The router rows are simply sliced.
- The pruned model is only meant for zh/en. Other languages were not profiled and will likely degrade.

## How to reproduce

### 0. Requirements
- An audio.cpp build with the `fish_drama3` family. Use the [release binaries](https://github.com/0xShug0/audio.cpp/releases/tag/v0.9.8-mr3-acemusic) for running models, and a source build with the patch for profiling.
- A full Drama 3 GGUF. We used `drama-3-backbone-8bit-experts-Q4_K_S.gguf` from [Jmica/Drama-3-GGUF](https://huggingface.co/Jmica/Drama-3-GGUF), with an 8-bit backbone and Q4_K_S experts.
- Python 3.11 with `gguf numpy`. Scoring also needs `openai-whisper opencc onnxruntime torch torchaudio`, and `speechbrain soundfile` for ECAPA.

### 1. Profile expert routing (optional: our profiles are in `data/routes/`)

```bash
cd audio.cpp && git checkout v0.9.8-mr3-acemusic
git apply ../drama3-zhen-expert-pruning/patches/audiocpp-v0.9.8-mr3-acemusic.patch
# build audiocpp_cli with fish_drama3, e.g. on Windows:
#   scripts/build_windows.ps1 -Preset windows-cuda-release -Target audiocpp_cli -ModelSet custom -Models fish_drama3
```

The patch does two things:
1. **`AUDIOCPP_MOE_ROUTE_DUMP=<file.json>`** makes the MoE engine count, for every layer, how often each expert is selected. It writes `{"tokens":[prefill,decode],"phases":[[layer][expert]...]}` when the process exits.
2. `tools/gguf/fish_drama3_convert.py` learns to read `text_config.num_experts_per_layer`, so it can convert checkpoints that already have a different expert count in each layer, such as `e64-zh-en`.

Run a batch over your calibration text, once with your voice reference and once without, and keep both dumps:

```bash
AUDIOCPP_MOE_ROUTE_DUMP=routes_ref.json audiocpp_cli --task tts --family fish_drama3 --backend cuda --mode offline \
  --model drama-3-...-Q4_K_S.gguf --batch-text-file calib.txt --out-dir prof_ref \
  --voice-ref ref.wav --request-option reference_text="<transcript>" \
  --session-option moe_disk_experts=1 --session-option fish_drama3.context_length=2048
```

Our calibration text is [data/calib_zh.txt](data/calib_zh.txt) (105 lines) plus [data/calib_en_mix.txt](data/calib_en_mix.txt) (30 lines: English and zh/en mixed). In `moe_disk_experts` mode prefill is processed token by token, so all counts end up in the decode slot. The selector handles that.

### 2. Select experts

```bash
python tools/select_experts.py keep_p95.json --coverage 0.95 --min 32 data/routes/routes_with_reference.json data/routes/routes_no_reference.json
```

Per layer, experts are ranked by their share of routing hits and kept until the coverage target is reached. Our outputs are in [data/keep/](data/keep/).

### 3. Prune the GGUF

```bash
python tools/prune_gguf.py drama-3-backbone-8bit-experts-Q4_K_S.gguf data/keep/keep_p95.json drama3-zhen-p95-Q4_K_S.gguf
```

What the pruner does:
- It slices the expert banks `[E, rows, cols]` and the router `mlp.gate.weight [E, hidden]` of each layer down to the kept ids. Each expert is a contiguous byte range, so any quantization works.
- It rewrites the embedded `config.json` with `num_experts_per_layer` and `num_experts = max(...)`, which upstream audio.cpp already supports at load time.
- It copies everything else unchanged.

It needs free disk space for the output file and takes about 15 minutes on a 25 GB input (the gguf reader is the slow part).

> Tip: if a converted GGUF fails with `per-layer expert count out of range`, its config has `num_experts` smaller than its largest layer. This happens with `e64-zh-en`, where layer 0 keeps 256. Running it through `prune_gguf.py` with an identity keep list fixes the config.

### 4. Run

```bash
audiocpp_cli --task tts --family fish_drama3 --backend cuda --mode offline --model drama3-zhen-p95-Q4_K_S.gguf \
  --text "大家好，今天我們來聊聊一個很有趣的開源專案。" --voice-ref ref.wav --request-option reference_text="<transcript>" \
  --session-option moe_cpu_expert_layers=0 --session-option fish_drama3.perf_mode=cuda_perf --out out.wav
```

### 5. Benchmark and score

```bash
REF_WAV=ref.wav REF_TEXT=ref.txt SEED=42 python tools/run_bench.py <audiocpp_cli> <model.gguf> p95_s42 \
  --session-option moe_cpu_expert_layers=0 --session-option fish_drama3.perf_mode=cuda_perf
CAMPP_ONNX=campplus.onnx python tools/score.py ref.wav data/testset30.txt out/p95_s42/line_{1..30}.wav > score.jsonl
python tools/ecapa_sim.py ref.wav out/p95_s42
```

## ComfyUI node

[comfyui/DramaCloneTTS/](comfyui/DramaCloneTTS/) exposes the full Drama 3 feature set, not just voice cloning:

- **Plain TTS** (leave `reference_audio` empty) or **zero-shot cloning** from a reference clip.
- **Multi-speaker dialogue**: up to 16 voices, switched with `<|speaker:N|>` (N = 0..15) in the text. Add voices with chained `Drama3Speaker` nodes or, over the API, with `speakers_json`.
- **Event / acting cues** in square brackets, such as `[laughs]` or `[sighs]`, placed where the event should land.
- **Continuation and editing**: every run saves its take (text + VQ codes). Wire the `takes` output into the next node's `history`, or pass take file names, earlier text, or `{text, audio}` items in `previous_takes_json`.
- **Long-form text** with automatic chunking (`text_chunk_size`, `text_chunk_mode`, `skip_empty_chunks`).
- **All sampling controls**: `seed`, `temperature`, `top_p`, `top_k` (4097 = no cap) and `max_tokens`.
- **Runtime controls**: model file (any GGUF in `models_dir`), `context_length`, `cpu_expert_layers` (auto), `codec_window_frames`, output gain, and raw `extra_request_options` / `extra_session_options` passed straight to audio.cpp.

Outputs: AUDIO (44.1 kHz), the reference transcript used, `takes` (DRAMA3_TAKES), and a JSON info string (`seconds`, `frames`, `reached_limit`, `wall_ms`, `take`).

How it works:
1. It cuts each reference segment (content-addressed under `output/DramaClone/refs`).
2. If a transcript is missing, it transcribes the segment with Whisper-small and caches the result.
3. It frees as much ComfyUI VRAM as the chosen model needs.
4. It runs `audiocpp_cli` as a subprocess, which exits after one request, so nothing stays resident.

To install, copy the folder to `custom_nodes/`, copy `config.example.json` to `config.json`, and fill in the paths. The helper scripts in `engine/` run under `ref_python`, a separate venv with `numpy soundfile openai-whisper`, so ComfyUI's own environment gets no new packages.

Checked through the ComfyUI API on an RTX 3090 with the P95 model: plain TTS, two-speaker dialogue with `[sighs]` / `[laughs]`, continuation/edit from a saved take, a Speaker → TTS → TTS linked chain, and a 47 s long-form passage (1010 frames, no cut-off). With the model in the OS file cache a request takes about 20-45 s end to end. The first one or two requests after a restart are slower: 74 s and 243 s were measured.

## Licenses
- **This repo's code, data and results:** MIT (see [LICENSE](LICENSE)).
- **The audio.cpp patch** modifies Apache-2.0 code from [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp) and is offered under Apache-2.0.
- **Fish Audio Drama 3 weights and any pruned derivative** are governed by the **Fish Audio Community License**:
  - commercial use only under USD 500k annual revenue;
  - no hosted TTS or voice-cloning service;
  - consent is needed to clone an identifiable person's voice.

  Redistributing weights or derivatives (quantized, pruned, fine-tuned) is allowed under the license as long as you include the LICENSE, keep the NOTICE attribution, state how you modified the model, and display "Built with Fish Audio". Read the full [license](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE) before you use or redistribute the model.

## Acknowledgements
- [Fish Audio](https://huggingface.co/fishaudio/drama-3) for Drama 3.
- [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp) for the GGUF runtime with per-layer expert support.
- [Jmica/Drama-3-GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) for the quantized checkpoint.
- [alexwengg/drama-3-e64-zh-en](https://huggingface.co/alexwengg/drama-3-e64-zh-en) and the other language-pruned Drama 3 releases (KZ, RU-EN, TR, JA-EN) that motivated this.
- [BreezyVoice](https://github.com/mtkresearch/BreezyVoice) for the baseline and the CAM++ encoder.

---

## 繁體中文

Fish Audio **Drama 3** 是 35B 參數的 MoE 語音合成模型：40 層，每層 256 個 routed expert，每個 token 選 8 個，實際用到約 3B 參數。全模型的 Q4_K_S GGUF 有 24.6GB，在 RTX 3090（24GB）上放不下，必須把一部分專家丟給 CPU。

**剪好的 P95 模型可以直接從 Hugging Face 下載：[CWTchen/drama-3-zhen-p95-GGUF](https://huggingface.co/CWTchen/drama-3-zhen-p95-GGUF)**（18.3GB，Fish Audio Community License v1.0）。

這個 repo 的結論是：**只做臺灣華語和中英混合時，可以依模型自己的路由統計，逐層刪掉約三分之一的專家，品質量不出差異。**
- P95 版本：18.3GB，全部放進 GPU，顯存峰值 18.1GiB。
- 字錯率 1.26%，全模型是 1.10%，差距約 1 句，在雜訊範圍內。
- 音色相似度和全模型持平。
- 生成速度從 0.44 倍即時提升到 0.30 倍即時（RTF，越小越快）。

### 重點發現
1. **要依「路由涵蓋率」逐層挑專家，不要每層固定留 K 個。**
   - 涵蓋 95% 和 98% 時，品質和全模型相當。
   - 降到 90% 時，中文句子裡的英文詞會先壞掉。
   - HF 上的 `e64-zh-en` 每層固定留 64 個，對我們的中英路由只涵蓋 51%，字錯率 25%。
2. **中文的路由並不稀疏。** 每層從沒被選過的專家只有 0–30 個；前幾層需要的專家最多。
3. **Strata 式的按需專家快取**（audio.cpp 的 `moe_disk_experts`）能跑，但比剪枝慢約 7 倍。TTS 每一步只解一個 token，快取未命中沒辦法攤平。剪枝等於離線版的 Strata：統計一次，用不到的就刪掉。
4. 經 ComfyUI 節點單句請求，從權重未載入開始算：
   - 模型檔已經在系統檔案快取裡：約 14 秒；
   - 冷啟動、要從 SSD 讀：約 29 秒。

   時間幾乎都花在載入，純生成只要 0.3 倍即時。

### 內容
| 路徑 | 說明 |
|---|---|
| `patches/` | audio.cpp 修補：路由統計輸出、轉換器支援每層不同專家數 |
| `tools/select_experts.py` | 依路由統計和涵蓋率挑專家 |
| `tools/prune_gguf.py` | 直接從 GGUF 刪專家（約 15 分鐘，不需要原始 FP8 權重） |
| `tools/run_bench.py`、`score.py`、`ecapa_sim.py`、`report.py` | 測速、字錯率、兩種音色相似度、彙整表格 |
| `data/` | 測試句、校準文本、路由統計、P90/P95/P98 保留清單 |
| `results/` | 每一句的轉寫、字錯率、相似度、時間等原始數據 |
| `comfyui/DramaCloneTTS/` | ComfyUI 節點，涵蓋 Drama 3 全部功能：純 TTS、聲音複製、16 人對話標籤、`[laughs]` 等事件標籤、續寫／改寫、長文切段、全部取樣與執行參數。以子程序執行，不常駐顯存，輸出 44.1kHz |

重現步驟見上方英文的 [How to reproduce](#how-to-reproduce)。

### 限制
- 只測了一段參考音檔、30 句。
- 沒有做 router 重新擬合或蒸餾。
- 只適用於中文和英文。

### 授權
- 本 repo 的程式碼、資料和結果：MIT。
- audio.cpp 修補：Apache-2.0。
- 這個 GitHub repo 不放權重，剪好的 P95 放在 [Hugging Face](https://huggingface.co/CWTchen/drama-3-zhen-p95-GGUF)，附有授權全文和修改說明（NOTICE）。
- Drama 3 和它的衍生權重（量化、剪枝、微調）都適用 Fish Audio Community License。授權**允許再散布**，條件是附上授權全文、保留 NOTICE 版權聲明、說明改了什麼，並標示「Built with Fish Audio」。其他限制：
  - 年營收 50 萬美元以下才能商用；
  - 不能提供對外的 TTS 或聲音複製服務；
  - 複製可辨識的真人聲音要取得本人同意。
