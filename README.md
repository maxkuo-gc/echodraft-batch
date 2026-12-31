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

`bench.py` in each folder repeats the measurements on your own segments.

## How it works

1. **Slots.** A segment that ends is replaced by the next one in the following round. Every slot keeps its own position, so nothing is padded and rejected guesses are overwritten.
2. **As many guesses as the hardware verifies cheaply.** On an M5 the time of one pass grows slowly up to 64 tokens and then jumps, so 12 slots get 4 guesses each. On an RTX 4060 a pass takes 17 ms for one token and 27 ms for 128 (1.7B), so 16 slots get 5.
3. **Encoder and prompts for several segments at once.** A draft does not shorten this part, so it has to be fast. Linear layers see the tokens of a group as one long row, and the tokens before the audio are read once.
4. **What the hardware does well.** On the Mac, convolutions become matrix products and the encoder moves to the Neural Engine. On NVIDIA, each round and each group of prompts is one CUDA Graph, and small operations are merged into three Triton kernels.

| Folder | Contents |
|---|---|
| `mac/` | MLX and Core ML: `echodraft_batch/`, `ane/`, `transcribe.py`, `bench.py` |
| `nvidia/` | PyTorch and Triton: `echodraft_batch/`, `transcribe.py`, `bench.py` |
| `vocab/` | The 32,768 tokens the draft picks from, for each model size |
| `report/` | Every measurement, a script that summarizes the M5 runs, and the one that draws the figures |

## Limits

- Greedy decoding, segments of up to 30 seconds.
- All recordings are available from the start. With requests that arrive over time, the slots are not always full and the gain is smaller.
- The numbers of slots and guesses were chosen on an M5 and an RTX 4060 Laptop GPU and should be measured again on other hardware: `nvidia/bench.py --slots` compares settings, and on the Mac the limit is `ROWS` in `mac/bench.py`.
- It is not a plugin for vLLM or transformers.

## License

The code is under the [Apache License 2.0](LICENSE); parts of it follow Qwen3-ASR and mlx-qwen3-asr, see [NOTICE](NOTICE).
