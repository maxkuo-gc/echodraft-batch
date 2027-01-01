# EchoDraft-Batch

以 [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) 與 [EchoDraft](https://github.com/maxkuo-gc/echodraft) 同時轉寫多段錄音。EchoDraft 是預測後續 token 的小型草稿模型，這類方法在批次處理時的加速通常有限。EchoDraft-Batch 使批次轉寫的速度在 Apple M5 上達一般批次的 2.22 倍（1.7B）與 2.32 倍（0.6B），在 RTX 4060 Laptop GPU 上達 1.64 倍與 1.69 倍。每個 token 仍由 Qwen 決定。

[English](README.md) · [報告](https://huggingface.co/spaces/Maxkuo/echodraft-batch?lang=zh)

[![影片：一般批次、補位與 EchoDraft 的運作方式](docs/video_zh.png)](https://huggingface.co/spaces/Maxkuo/echodraft-batch?lang=zh)

[報告頁](https://huggingface.co/spaces/Maxkuo/echodraft-batch?lang=zh)開頭有一段說明運作方式的短片。

## 結果

下表為轉寫 96 段、12 分鐘音訊所需的秒數，取自六個中英文測試集，計時範圍為音訊輸入至 token 輸出。一般批次依長度排序後分組解碼，不使用草稿。

### Apple M5

| 批次 | 0.6B 一般批次 | 0.6B EchoDraft-Batch | 0.6B 加速 | 1.7B 一般批次 | 1.7B EchoDraft-Batch | 1.7B 加速 |
|---|---|---|---|---|---|---|
| 1 | 21.30 秒 | 8.13 秒 | **2.62 倍** | 47.88 秒 | 18.22 秒 | **2.68 倍** |
| 2 | 14.07 秒 | 5.12 秒 | **2.75 倍** | 31.06 秒 | 11.15 秒 | **2.79 倍** |
| 4 | 10.07 秒 | 3.86 秒 | **2.61 倍** | 21.58 秒 | 8.10 秒 | **2.66 倍** |
| 8 | 7.83 秒 | 3.13 秒 | **2.50 倍** | 15.05 秒 | 6.33 秒 | **2.38 倍** |
| 12 | 7.19 秒 | 3.10 秒 | **2.32 倍** | 13.13 秒 | 5.91 秒 | **2.22 倍** |
| 依總長分組 | 7.13 秒 | 3.13 秒 | **2.29 倍** | 12.61 秒 | 6.05 秒 | **2.11 倍** |

「依總長分組」為每組至多 32 段、總長 243 秒，並與 12 個位置比較。

### NVIDIA

| 模型 | 最快的一般批次 | EchoDraft-Batch，16 個位置 | 加速 | 同為 16 段 | 不使用草稿 | 每次一段 |
|---|---|---|---|---|---|---|
| 0.6B | 2.95 秒（每批 24 段） | 1.75 秒 | **1.69 倍** | 1.84 倍 | 1.15 倍 | 2.35 倍 |
| 1.7B | 5.19 秒（每批 32 段） | 3.17 秒 | **1.64 倍** | 1.99 倍 | 1.05 倍 | 2.54 倍 |

一般批次採用不超出顯示記憶體的最快批次大小，EchoDraft-Batch 則固定為 16 個位置。一般批次與 EchoDraft-Batch 使用相同的 CUDA Graphs 與運算核心。

### EchoDraft-Full

[EchoDraft-Full](https://huggingface.co/spaces/Maxkuo/echodraft-full?lang=zh) 一次產生整段草稿，而非逐一預測 token。批次處理時，所有片段的候選 token 依機率一併排序，每一輪僅驗證機率最高者，數量由程式依硬體決定。同時處理的段數較少時效益最大。加速倍數以相同大小的一般批次為基準，三種做法於同一次執行中量測。

Apple M5：

| 同時解碼的段數 | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| 0.6B，EchoDraft | 2.64 倍 | 2.75 倍 | 2.65 倍 | 2.55 倍 | 2.40 倍 |
| 0.6B，EchoDraft-Full | **3.92 倍** | **3.37 倍** | **3.00 倍** | **2.63 倍** | **2.39 倍** |
| 1.7B，EchoDraft | 2.67 倍 | 2.83 倍 | 2.56 倍 | 2.46 倍 | 2.26 倍 |
| 1.7B，EchoDraft-Full | **4.14 倍** | **3.57 倍** | **3.13 倍** | **2.61 倍** | **2.31 倍** |

RTX 4060 Laptop GPU：

| 同時解碼的段數 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 0.6B，EchoDraft | 2.32 倍 | 2.56 倍 | 2.40 倍 | 2.11 倍 | 1.86 倍 |
| 0.6B，EchoDraft-Full | **4.04 倍** | **3.94 倍** | **3.14 倍** | **2.45 倍** | **1.97 倍** |
| 1.7B，EchoDraft | 2.54 倍 | 2.86 倍 | 2.69 倍 | 2.38 倍 | 2.00 倍 |
| 1.7B，EchoDraft-Full | **4.71 倍** | **4.70 倍** | **3.70 倍** | **2.74 倍** | **2.11 倍** |

Mac 版引擎後來加入兩項改動：長短片段的注意力分開計算，以及在神經網路引擎尚未完成編碼時先繼續解碼，因此 EchoDraft 的數值與前表略有出入。在 M5 上同時處理 12 段較短的台灣華語片段時，EchoDraft-Full 較 EchoDraft 慢 2% 至 6%。

### EAGLE-3

EAGLE-3（post-norm 版本，[0.6B](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-eagle3-postnorm)、[1.7B](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-eagle3-postnorm)）可在同一引擎中取代 EchoDraft，供比較之用。在六個測試集上，其速度為相同大小之一般批次的 1.8 至 2.7 倍。EchoDraft 在 M5 上快 3% 至 8%，在 RTX 4060 上快 1% 至 6%；在台灣華語片段上，兩者相差 0% 至 4%。

### 更大的批次

下表為在 24 GB 的 NVIDIA A10 上，相對於相同大小之一般批次的加速倍數；「僅補位」不使用草稿。

| 同時解碼的段數 | 1 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| 0.6B，僅補位 | — | 1.21 倍 | 1.24 倍 | 1.26 倍 | 1.27 倍 |
| 0.6B，EAGLE-3 | 2.16 倍 | 2.18 倍 | 1.90 倍 | 1.71 倍 | 1.58 倍 |
| 0.6B，EchoDraft | 2.21 倍 | 2.19 倍 | 1.92 倍 | **1.72 倍** | **1.60 倍** |
| 0.6B，EchoDraft-Full | **3.58 倍** | **2.50 倍** | **1.99 倍** | 1.68 倍 | 1.56 倍 |
| 1.7B，僅補位 | — | 1.24 倍 | 1.26 倍 | 1.28 倍 | 1.28 倍 |
| 1.7B，EAGLE-3 | 2.35 倍 | 2.21 倍 | 1.94 倍 | 1.71 倍 | 1.51 倍 |
| 1.7B，EchoDraft | 2.47 倍 | 2.31 倍 | 1.98 倍 | **1.74 倍** | 1.53 倍 |
| 1.7B，EchoDraft-Full | **4.33 倍** | **2.82 倍** | **2.15 倍** | 1.73 倍 | **1.54 倍** |

段數增加後，草稿無法縮短的音訊編碼與提示讀取占去大部分時間，三種草稿的速度也逐漸接近。在 A100 上，1.7B 同時處理 64 段時為 1.54 倍，128 段時為 1.37 倍；該量測排除了一段使 Qwen 無法停止的錄音，若保留則為 1.29 倍與 1.12 倍。

### 文字與數據

由於一次驗證多個 token 時捨入結果不同，輸出文字可能與一般批次略有差異。量測方式詳見[報告](https://huggingface.co/spaces/Maxkuo/echodraft-batch?lang=zh)，每次執行的紀錄收錄於 `report/data`。

## 試用

草稿僅適用於訓練時所用的 Qwen3-ASR 權重。官方模型對應的草稿為 [Qwen3-ASR-0.6B-EchoDraft](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-EchoDraft) 與 [Qwen3-ASR-1.7B-EchoDraft](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-EchoDraft)。

在 Apple Silicon 上使用 MLX：

```bash
git clone https://github.com/maxkuo-gc/echodraft-batch && cd echodraft-batch/mac
uv venv --python 3.12 && uv pip install mlx-qwen3-asr==0.4.4 mlx==0.33.0 soundfile
.venv/bin/hf download Maxkuo/Qwen3-ASR-1.7B-mlx-q8 --local-dir qwen-mlx
.venv/bin/hf download Maxkuo/Qwen3-ASR-1.7B-EchoDraft --local-dir draft
.venv/bin/python transcribe.py meeting.wav --model qwen-mlx --draft draft --vocab ../vocab/1.7b.json --compare
```

編碼器亦可在神經網路引擎上執行，12 個位置時約再快 20%。Core ML 需要獨立的環境，模型僅須轉換一次：

```bash
uv venv .venv-ane --python 3.12 && uv pip install -p .venv-ane coremltools==9.0 safetensors scipy
.venv-ane/bin/python ane/convert.py qwen-mlx encoder.mlpackage
.venv/bin/python transcribe.py meeting.wav --model qwen-mlx --draft draft --vocab ../vocab/1.7b.json \
    --ane encoder.mlpackage --ane-python .venv-ane/bin/python
```

在 8 GB 以上的 NVIDIA GPU 上使用 PyTorch（Linux 或 WSL）：

```bash
git clone https://github.com/maxkuo-gc/echodraft-batch && cd echodraft-batch/nvidia
uv venv --python 3.12 && uv pip install --torch-backend=auto torch==2.9.1 qwen-asr==0.0.6
.venv/bin/hf download Maxkuo/Qwen3-ASR-1.7B-EchoDraft --local-dir draft
.venv/bin/python transcribe.py meeting.wav --model Qwen/Qwen3-ASR-1.7B --draft draft --vocab ../vocab/1.7b.json
```

[EchoDraft-Full](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-EchoDraft-Full) 可直接取代草稿，並自行決定預測數量。於 `mac/` 執行：

```bash
.venv/bin/hf download Maxkuo/Qwen3-ASR-1.7B-EchoDraft-Full --local-dir full
.venv/bin/python transcribe.py meeting.wav --model qwen-mlx --full full --calibration ../calibration/1.7b.json --slots 4
```

於 `nvidia/` 執行時改用 `--model Qwen/Qwen3-ASR-1.7B`，並先安裝兩個套件：`uv pip install numba threadpoolctl`。

兩個資料夾中的 `bench.py` 可用於在自備的音訊上重複上述量測，`bench_full.py` 則用於 EchoDraft-Full 的量測。若要與 EAGLE-3 比較，可於 `bench.py` 以 `--eagle3` 指定其資料夾，並指定要測的位置數與預測數量：NVIDIA 版為 `--eagle3-slots 1x7 16x5`，Mac 版為 `--eagle3-guesses 1x7 12x4`。`nvidia/bench_large.py` 用於同時處理大量片段時的量測，涵蓋所有做法；須安裝 numba 與 threadpoolctl，64 個位置需要 24 GB 的 GPU。

## 運作方式

1. **補位。** 一段結束後，下一段在次一輪遞補其位置。各位置分別記錄進度，因此無須補齊，預測錯誤的內容由後續結果覆寫。
2. **依硬體決定預測數量。** 在 M5 上，一次驗證 64 個 token 以內時，時間增加有限，超過後則明顯躍升，因此 12 個位置各預測 4 個。在 RTX 4060 上，1.7B 驗證 1 個 token 需 17 毫秒，128 個需 27 毫秒，因此 16 個位置各預測 5 個。
3. **同時處理多段的編碼與提示。** 草稿無法縮短這一部分，因此須另外加速。線性層將整組的 token 視為一列，音訊之前的 token 僅計算一次。
4. **配合硬體特性。** 在 Mac 上，卷積改以矩陣乘法計算，編碼器移至神經網路引擎。在 NVIDIA 上，每一輪解碼與每一組提示各為一張 CUDA Graph，零碎的運算則合併為三個 Triton 運算核心。

| 資料夾 | 內容 |
|---|---|
| `mac/` | MLX 與 Core ML：`echodraft_batch/`、`ane/`、`transcribe.py`、`bench.py`、`bench_full.py` |
| `nvidia/` | PyTorch 與 Triton：`echodraft_batch/`、`transcribe.py`、`bench.py`、`bench_full.py`、`bench_large.py` |
| `calibration/` | 各模型大小的 EchoDraft-Full 在不同機率下的實際正確率 |
| `vocab/` | 草稿選字所用的 32,768 個 token，兩種模型大小各一份 |
| `report/` | 每次量測的結果、M5 結果的統計程式、EAGLE-3 與大批次的統計程式（`tables.py`），以及繪圖程式 |

## 限制

- 僅支援貪婪解碼，每段至多 30 秒。
- 若 Qwen 在某段錄音上無法停止，NVIDIA 版會解碼至 256 個 token 為止。此情形若發生在佇列末尾，整個批次須等待該段，草稿亦無助益。
- 測試時所有錄音均已備妥。若請求陸續到達，位置未必全滿，加速效果將較低。
- 位置數與預測數量依 M5 與 RTX 4060 Laptop GPU 選定，其他硬體應重新量測：NVIDIA 版可用 `nvidia/bench.py --slots` 比較各組設定，或以 `nvidia/bench_large.py` 搜尋預測數量；Mac 版的上限為 `mac/bench.py` 中的 `ROWS`。
- 本專案不是 vLLM 或 transformers 的外掛。

## 授權

程式碼採用 [Apache License 2.0](LICENSE)；部分內容依循 Qwen3-ASR 與 mlx-qwen3-asr，見 [NOTICE](NOTICE)。
