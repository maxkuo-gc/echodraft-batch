"""Run the audio encoder on the Neural Engine, ahead of the GPU.

A separate process owns the Core ML model, and the data goes through shared memory. Short segments share an 8-second
window, kept apart by the attention mask, so few positions are wasted."""
import atexit
import subprocess
import threading
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

WORKER = Path(__file__).parents[1] / "ane" / "worker.py"
CHUNKS, FRAMES, BANDS, PER_CHUNK, WINDOW = 8, 100, 128, 13, 104


class NeuralEngineEncoder:
    def __init__(self, model, width, python, windows=256):
        """model: the .mlpackage made by ane/convert.py. python: an interpreter that has coremltools."""
        sizes = [windows * CHUNKS * BANDS * FRAMES * 4, windows * WINDOW * WINDOW * 4, windows * WINDOW * width * 2]
        self.shared = shared_memory.SharedMemory(create=True, size=sum(sizes))
        view = lambda shape, kind, at: np.ndarray(shape, kind, self.shared.buf, at)
        self.mel = view((windows, CHUNKS, 1, BANDS, FRAMES), np.float32, 0)
        self.mask = view((windows, 1, 1, WINDOW, WINDOW), np.float32, sizes[0])
        self.out = view((windows, WINDOW, width), np.float16, sizes[0] + sizes[1])
        self.windows, self.thread, self.halt = windows, None, False
        self.process = subprocess.Popen([str(python), str(WORKER), str(model), self.shared.name, str(windows), str(width)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.process.stdout.readline().strip() == "READY", "the Neural Engine worker did not start"
        atexit.register(self.close)

    def submit(self, mels):
        """mels: {segment: (128, frames)}, each at least one second. Starts encoding in the background."""
        self.stop()
        self.done, self.places, used = set(), {}, []
        for index, mel in mels.items():
            frames = mel.shape[1]
            chunks = -(-frames // FRAMES)
            tokens = [PER_CHUNK] * (frames // FRAMES) + ([(frames % FRAMES + 7) // 8] if frames % FRAMES else [])
            mel = np.pad(mel, ((0, 0), (0, chunks * FRAMES - frames))).reshape(BANDS, chunks, FRAMES).transpose(1, 0, 2)
            self.places[index] = []
            for a in range(0, chunks, CHUNKS):
                count = min(CHUNKS, chunks - a)
                window = next((w for w in range(max(0, len(used) - 4), len(used)) if used[w] + count <= CHUNKS), None)
                if window is None:
                    window = len(used)
                    assert window < self.windows, "too many windows; pass a larger value"
                    used.append(0)
                    self.clear(window)
                b = used[window]
                used[window] += count
                self.mel[window, b : b + count, 0] = mel[a : a + count]
                valid = np.concatenate([np.arange(PER_CHUNK * (b + i), PER_CHUNK * (b + i) + tokens[a + i]) for i in range(count)])
                rows = slice(b * PER_CHUNK, (b + count) * PER_CHUNK)
                self.mask[window, 0, 0, rows] = -1e4
                self.mask[window, 0, 0, rows, valid] = 0
                self.places[index].append((window, valid))
        self.halt = False
        self.thread = threading.Thread(target=self.feed, args=(len(used),), daemon=True)
        self.thread.start()

    def clear(self, window):
        """Unused chunks only see themselves, so that no attention row is empty."""
        self.mel[window], self.mask[window] = 0, -1e4
        for i in range(CHUNKS):
            own = slice(i * PER_CHUNK, (i + 1) * PER_CHUNK)
            self.mask[window, 0, 0, own, own] = 0

    def feed(self, count):
        for window in range(count):
            if self.halt:
                return
            self.process.stdin.write(f"{window}\n")
            self.process.stdin.flush()
            assert self.process.stdout.readline().strip() == str(window), "the Neural Engine worker stopped"
            self.done.add(window)

    def ready(self, index):
        return index in self.places and all(window in self.done for window, _ in self.places[index])

    def result(self, index):
        return np.concatenate([self.out[window][valid] for window, valid in self.places[index]])

    def stop(self):
        self.halt = True
        if self.thread:
            self.thread.join()
            self.thread = None

    def close(self):
        self.stop()
        self.process.stdin.close()
        self.process.wait(5)
        self.shared.close()
        self.shared.unlink()
