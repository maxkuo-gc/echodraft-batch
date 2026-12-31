"""Transcribe recordings in batches with EchoDraft on an NVIDIA GPU.

    python transcribe.py meeting.wav talk.mp3 --model Qwen/Qwen3-ASR-1.7B --draft draft --vocab ../vocab/1.7b.json

Recordings longer than 30 seconds are cut at quiet moments, and the pieces of all files share the slots. Recording the CUDA
Graphs takes a while at the start and is not part of the time that is printed."""
import argparse
import json
from pathlib import Path

import numpy as np
from qwen_asr.inference.utils import normalize_audio_input, split_audio_into_chunks

from echodraft_batch.engine import Engine
from echodraft_batch.models import EchoDraft, Target
from echodraft_batch.whole import WholeEngine, WholeHead


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", nargs="+", type=Path)
    p.add_argument("--model", required=True, help="Qwen3-ASR, a folder or a name on Hugging Face")
    p.add_argument("--draft", help="folder of the EchoDraft head made for that model")
    p.add_argument("--full", help="folder of the EchoDraft-Full head made for that model, instead of --draft")
    p.add_argument("--calibration", help="probabilities of EchoDraft-Full for that model size, from ../calibration")
    p.add_argument("--vocab", help="a shorter list of tokens the draft may guess, faster than the list in the head")
    p.add_argument("--slots", type=int, default=16, help="segments decoded at the same time")
    p.add_argument("--guesses", type=int, default=5, help="tokens the draft guesses per round; 0 decodes without the draft")
    a = p.parse_args()
    if bool(a.draft) == bool(a.full) or bool(a.full) != bool(a.calibration):
        p.error("pass either --draft, or --full and --calibration")

    pieces, owner = [], []
    for path in a.audio:
        samples = normalize_audio_input(str(path))
        # a cut is moved by up to 5 seconds to a quiet moment, so pieces stay below 30 seconds
        cut = split_audio_into_chunks(samples, 16000, 25) if len(samples) > 30 * 16000 else [(samples, 0.0)]
        for piece, _ in cut:
            pieces.append(np.ascontiguousarray(piece, dtype=np.float32))
            owner.append(path)

    target = Target(a.model)
    if a.full:
        engine = WholeEngine(target, WholeHead(a.full, target), json.loads(Path(a.calibration).read_text()), ((a.slots, 704),))
    else:
        engine = Engine(target, EchoDraft(a.draft, target, a.vocab), a.slots, a.guesses)
    engine.transcribe(pieces[: a.slots])  # warm up
    written, stats = engine.transcribe(pieces)
    for path in a.audio:
        print(f"== {path}")
        print("\n".join(Engine.text(engine, tokens) for tokens, own in zip(written, owner) if own == path))
    print(f"\n{len(pieces)} pieces, {sum(map(len, pieces)) / 16000:.0f} s of audio: {stats['seconds']:.2f} s")


if __name__ == "__main__":
    main()
