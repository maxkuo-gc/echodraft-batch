# EchoDraft-Batch

Transcribe many recordings at once with [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) and [EchoDraft](https://github.com/maxkuo-gc/echodraft), a small draft model that guesses the next tokens. A draft alone usually gains little in a batch. EchoDraft-Batch makes batches 2.22 (1.7B) and 2.32 (0.6B) times as fast on an Apple M5, and 1.64 and 1.69 times on an RTX 4060 Laptop GPU, compared with ordinary batching. Qwen still decides every token.

[繁體中文](README.zh-TW.md) · [Report](https://huggingface.co/spaces/Maxkuo/echodraft-batch)

[![Video: how ordinary batching, slots and EchoDraft work](docs/video_en.png)](https://huggingface.co/spaces/Maxkuo/echodraft-batch)

The [report page](https://huggingface.co/spaces/Maxkuo/echodraft-batch) opens with a short video of how it works.

## Results

Seconds to transcribe 96 segments with 12 minutes of audio from six English and Mandarin test sets, from samples to tokens. Ordinary batching sorts the segments by length and decodes them in groups without a draft.

### Apple M5

| Batch | 0.6B, ordinary | 0.6B, EchoDraft-Batch | 0.6B, speedup | 1.7B, ordinary | 1.7B, EchoDraft-Batch | 1.7B, speedup |
|---|---|---|---|---|---|---|
| 1 | 21.30 s | 8.13 s | **2.62x** | 47.88 s | 18.22 s | **2.68x** |
| 2 | 14.07 s | 5.12 s | **2.75x** | 31.06 s | 11.15 s | **2.79x** |
| 4 | 10.07 s | 3.86 s | **2.61x** | 21.58 s | 8.10 s | **2.66x** |
| 8 | 7.83 s | 3.13 s | **2.50x** | 15.05 s | 6.33 s | **2.38x** |
| 12 | 7.19 s | 3.10 s | **2.32x** | 13.13 s | 5.91 s | **2.22x** |
| By length | 7.13 s | 3.13 s | **2.29x** | 12.61 s | 6.05 s | **2.11x** |

"By length" groups up to 32 segments with a total of 243 seconds and is compared with 12 slots.

### NVIDIA

| Model | Fastest ordinary batch | EchoDraft-Batch, 16 slots | Speedup | Against a batch of 16 | Without the draft | One segment at a time |
|---|---|---|---|---|---|---|
| 0.6B | 2.95 s (batch of 24) | 1.75 s | **1.69x** | 1.84x | 1.15x | 2.35x |
| 1.7B | 5.19 s (batch of 32) | 3.17 s | **1.64x** | 1.99x | 1.05x | 2.54x |

Ordinary batching uses its fastest batch size that fits the card, and EchoDraft-Batch always uses 16 slots. Ordinary batching runs through the same CUDA Graphs and kernels as EchoDraft-Batch.

### EchoDraft-Full

[EchoDraft-Full](https://huggingface.co/spaces/Maxkuo/echodraft-full) drafts the whole utterance at once instead of token by token. In a batch, the candidates of all segments are ranked together by probability, and every round verifies the most probable ones, as many as the hardware verifies well. It gains most with few segments at a time. Speedups are against ordinary batching of the same size, and all three methods were measured in the same run.

Apple M5:

| Segments decoded together | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| 0.6B EchoDraft | 2.64x | 2.75x | 2.65x | 2.55x | 2.40x |
| 0.6B EchoDraft-Full | **3.92x** | **3.37x** | **3.00x** | **2.63x** | **2.39x** |
| 1.7B EchoDraft | 2.67x | 2.83x | 2.56x | 2.46x | 2.26x |
| 1.7B EchoDraft-Full | **4.14x** | **3.57x** | **3.13x** | **2.61x** | **2.31x** |

RTX 4060 Laptop GPU:

| Segments decoded together | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 0.6B EchoDraft | 2.32x | 2.56x | 2.40x | 2.11x | 1.86x |
| 0.6B EchoDraft-Full | **4.04x** | **3.94x** | **3.14x** | **2.45x** | **1.97x** |
| 1.7B EchoDraft | 2.54x | 2.86x | 2.69x | 2.38x | 2.00x |
| 1.7B EchoDraft-Full | **4.71x** | **4.70x** | **3.70x** | **2.74x** | **2.11x** |

The Mac engine has since gained two changes, separate attention for long and short segments and decoding while the Neural Engine is still encoding, so EchoDraft differs slightly from the first table. With short Taiwanese Mandarin segments, 12 at a time on the M5, EchoDraft-Full is 2% to 6% slower than EchoDraft.

### EAGLE-3

EAGLE-3 with post-norm ([0.6B](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-eagle3-postnorm), [1.7B](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-eagle3-postnorm)) can take the place of EchoDraft in the same engine, for comparison. On the six test sets it makes batches 1.8 to 2.7 times as fast as ordinary batching of the same size. EchoDraft is 3% to 8% faster on the M5 and 1% to 6% faster on the RTX 4060; on the Taiwanese Mandarin segments the two differ by 0% to 4%.

### Larger batches

Speedups over ordinary batching of the same size on an NVIDIA A10 with 24 GB. "Slots only" uses no draft.

| Segments decoded together | 1 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| 0.6B Slots only | — | 1.21x | 1.24x | 1.26x | 1.27x |
| 0.6B EAGLE-3 | 2.16x | 2.18x | 1.90x | 1.71x | 1.58x |
| 0.6B EchoDraft | 2.21x | 2.19x | 1.92x | **1.72x** | **1.60x** |
| 0.6B EchoDraft-Full | **3.58x** | **2.50x** | **1.99x** | 1.68x | 1.56x |
| 1.7B Slots only | — | 1.24x | 1.26x | 1.28x | 1.28x |
| 1.7B EAGLE-3 | 2.35x | 2.21x | 1.94x | 1.71x | 1.51x |
| 1.7B EchoDraft | 2.47x | 2.31x | 1.98x | **1.74x** | 1.53x |
| 1.7B EchoDraft-Full | **4.33x** | **2.82x** | **2.15x** | 1.73x | **1.54x** |

With more segments the encoder and the prompts, which a draft cannot shorten, take most of the time, and the drafts move closer. On an A100, 1.7B reaches 1.54x with 64 segments and 1.37x with 128. One recording on which Qwen does not stop was left out there; with it, the values are 1.29x and 1.12x.

### Text and data

The text can differ slightly from ordinary batching, because verifying several tokens at once rounds numbers differently. The [report](https://huggingface.co/spaces/Maxkuo/echodraft-batch) has the details of the measurements, and `report/data` has every run.

## Try it

A draft works only with the Qwen3-ASR checkpoint it was trained for. The heads for the official models are [Qwen3-ASR-0.6B-EchoDraft](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-EchoDraft) and [Qwen3-ASR-1.7B-EchoDraft](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-EchoDraft).

On Apple Silicon, with MLX:

```bash
git clone https://github.com/maxkuo-gc/echodraft-batch && cd echodraft-batch/mac
uv venv --python 3.12 && uv pip install mlx-qwen3-asr==0.4.4 mlx==0.33.0 soundfile
.venv/bin/hf download Maxkuo/Qwen3-ASR-1.7B-mlx-q8 --local-dir qwen-mlx
.venv/bin/hf download Maxkuo/Qwen3-ASR-1.7B-EchoDraft --local-dir draft
.venv/bin/python transcribe.py meeting.wav --model qwen-mlx --draft draft --vocab ../vocab/1.7b.json --compare
```

The encoder can also run on the Neural Engine, which makes 12 slots about 20% faster. Core ML needs its own environment and a model that is converted once:

```bash
uv venv .venv-ane --python 3.12 && uv pip install -p .venv-ane coremltools==9.0 safetensors scipy
.venv-ane/bin/python ane/convert.py qwen-mlx encoder.mlpackage
.venv/bin/python transcribe.py meeting.wav --model qwen-mlx --draft draft --vocab ../vocab/1.7b.json \
    --ane encoder.mlpackage --ane-python .venv-ane/bin/python
```

On an NVIDIA GPU with 8 GB or more, with PyTorch on Linux or WSL:

```bash
git clone https://github.com/maxkuo-gc/echodraft-batch && cd echodraft-batch/nvidia
uv venv --python 3.12 && uv pip install --torch-backend=auto torch==2.9.1 qwen-asr==0.0.6
.venv/bin/hf download Maxkuo/Qwen3-ASR-1.7B-EchoDraft --local-dir draft
.venv/bin/python transcribe.py meeting.wav --model Qwen/Qwen3-ASR-1.7B --draft draft --vocab ../vocab/1.7b.json
```

[EchoDraft-Full](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-EchoDraft-Full) takes the place of the draft and chooses the number of guesses by itself. In `mac/`:

```bash
.venv/bin/hf download Maxkuo/Qwen3-ASR-1.7B-EchoDraft-Full --local-dir full
.venv/bin/python transcribe.py meeting.wav --model qwen-mlx --full full --calibration ../calibration/1.7b.json --slots 4
```

In `nvidia/`, use `--model Qwen/Qwen3-ASR-1.7B` and install two more packages first: `uv pip install numba threadpoolctl`.

`bench.py` in each folder repeats the measurements on your own segments, and `bench_full.py` those with EchoDraft-Full. To compare with EAGLE-3, pass its folder to `bench.py` with `--eagle3`, and the slots and guesses to try with `--eagle3-slots 1x7 16x5` on NVIDIA or `--eagle3-guesses 1x7 12x4` on the Mac. `nvidia/bench_large.py` measures all methods with many segments at a time; it needs numba and threadpoolctl and, for 64 slots, a card with 24 GB.

## How it works

1. **Slots.** A segment that ends is replaced by the next one in the following round. Every slot keeps its own position, so nothing is padded and rejected guesses are overwritten.
2. **As many guesses as the hardware verifies cheaply.** On an M5 the time of one pass grows slowly up to 64 tokens and then jumps, so 12 slots get 4 guesses each. On an RTX 4060 a pass takes 17 ms for one token and 27 ms for 128 (1.7B), so 16 slots get 5.
3. **Encoder and prompts for several segments at once.** A draft does not shorten this part, so it has to be fast. Linear layers see the tokens of a group as one long row, and the tokens before the audio are read once.
4. **What the hardware does well.** On the Mac, convolutions become matrix products and the encoder moves to the Neural Engine. On NVIDIA, each round and each group of prompts is one CUDA Graph, and small operations are merged into three Triton kernels.

| Folder | Contents |
|---|---|
| `mac/` | MLX and Core ML: `echodraft_batch/`, `ane/`, `transcribe.py`, `bench.py`, `bench_full.py` |
| `nvidia/` | PyTorch and Triton: `echodraft_batch/`, `transcribe.py`, `bench.py`, `bench_full.py`, `bench_large.py` |
| `calibration/` | How often tokens of EchoDraft-Full are right at a given probability, for each model size |
| `vocab/` | The 32,768 tokens the draft picks from, for each model size |
| `report/` | Every measurement, a script that summarizes the M5 runs, one for EAGLE-3 and the larger batches (`tables.py`), and the one that draws the figures |

## Limits

- Greedy decoding, segments of up to 30 seconds.
- A recording on which Qwen does not stop is decoded up to 256 tokens on NVIDIA. At the end of a queue a large batch then waits for it, and a draft does not help.
- All recordings are available from the start. With requests that arrive over time, the slots are not always full and the gain is smaller.
- The numbers of slots and guesses were chosen on an M5 and an RTX 4060 Laptop GPU and should be measured again on other hardware: `nvidia/bench.py --slots` compares settings, `nvidia/bench_large.py` searches for the number of guesses, and on the Mac the limit is `ROWS` in `mac/bench.py`.
- It is not a plugin for vLLM or transformers.

## License

The code is under the [Apache License 2.0](LICENSE); parts of it follow Qwen3-ASR and mlx-qwen3-asr, see [NOTICE](NOTICE).
