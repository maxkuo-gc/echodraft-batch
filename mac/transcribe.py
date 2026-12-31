"""Transcribe recordings in batches with EchoDraft on Apple Silicon.

    python transcribe.py meeting.wav talk.mp3 --model qwen-mlx --draft draft --vocab ../vocab/1.7b.json --compare

Recordings longer than 30 seconds are cut at quiet moments, and the pieces of all files share the slots. --compare also
runs ordinary batching, 8 pieces at a time."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_qwen3_asr.audio import load_audio
from mlx_qwen3_asr.chunking import split_audio_into_chunks

from echodraft_batch import static_batch
from echodraft_batch.ane_encoder import NeuralEngineEncoder
from echodraft_batch.engine import Engine
from echodraft_batch.models import EchoDraft, Target
from echodraft_batch.whole import WholeEngine, WholeHead


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", nargs="+", type=Path)
    p.add_argument("--model", required=True, help="folder of the MLX version of Qwen3-ASR, 8-bit")
    p.add_argument("--draft", help="folder of the EchoDraft head made for that model")
    p.add_argument("--full", help="folder of the EchoDraft-Full head made for that model, instead of --draft")
    p.add_argument("--calibration", help="probabilities of EchoDraft-Full for that model size, from ../calibration")
    p.add_argument("--vocab", help="a shorter list of tokens the draft may guess, faster than the list in the head")
    p.add_argument("--slots", type=int, default=12, help="segments decoded at the same time")
    p.add_argument("--guesses", type=int, default=4, help="tokens the draft guesses per round")
    p.add_argument("--ane", help="the encoder made by ane/convert.py, to encode on the Neural Engine")
    p.add_argument("--ane-python", help="an interpreter with coremltools, for --ane")
    p.add_argument("--compare", action="store_true")
    a = p.parse_args()
    if bool(a.draft) == bool(a.full) or bool(a.full) != bool(a.calibration):
        p.error("pass either --draft, or --full and --calibration")
    if bool(a.ane) != bool(a.ane_python):
        p.error("--ane and --ane-python go together")

    pieces, owner = [], []
    for path in a.audio:
        samples = np.asarray(load_audio(str(path)), np.float32)
        for piece, _ in split_audio_into_chunks(samples):
            pieces.append(np.asarray(piece, np.float32))
            owner.append(path)

    mx.set_cache_limit(256 * 2**20)
    target = Target(a.model)
    ane = NeuralEngineEncoder(a.ane, target.embed.weight.shape[1] * 32 // target.embed.bits, a.ane_python) if a.ane else None
    if a.full:
        engine, options = WholeEngine(target, WholeHead(a.full, target), json.loads(Path(a.calibration).read_text()), ane), (a.slots,)
    else:
        engine, options = Engine(target, EchoDraft(a.draft, target, a.vocab), ane), (a.slots, a.guesses)
    warm = pieces[: 2 * a.slots]
    engine.transcribe(warm, *options)
    written, stats = engine.transcribe(pieces, *options)

    for path in a.audio:
        print(f"== {path}")
        print("\n".join(engine.text(tokens) for tokens, own in zip(written, owner) if own == path))
    print(f"\n{len(pieces)} pieces, {sum(map(len, pieces)) / 16000:.0f} s of audio: {stats['seconds']:.2f} s")
    if a.compare:
        static_batch.transcribe(target, warm)
        plain, base = static_batch.transcribe(target, pieces)
        same = sum(x == y for x, y in zip(plain, written))
        print(f"ordinary batching: {base['seconds']:.2f} s; pieces with identical tokens: {same} of {len(pieces)}")


if __name__ == "__main__":
    main()
