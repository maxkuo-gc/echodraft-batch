"""Core ML worker: reads window numbers from stdin, encodes them on the Neural Engine and prints them when done."""
import sys
from multiprocessing import resource_tracker, shared_memory

import coremltools as ct
import numpy as np

path, name, count, width = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
shared = shared_memory.SharedMemory(name)
resource_tracker.unregister(shared._name, "shared_memory")  # the parent process owns it
a = count * 8 * 128 * 100 * 4
b = a + count * 104 * 104 * 4
mel = np.ndarray((count, 8, 1, 128, 100), np.float32, shared.buf, 0)
mask = np.ndarray((count, 1, 1, 104, 104), np.float32, shared.buf, a)
out = np.ndarray((count, 104, width), np.float16, shared.buf, b)
model = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE)
names = [d.name for d in model.get_spec().description.input]


def encode(i):
    return next(iter(model.predict({names[0]: mel[i], names[1]: mask[i]}).values()))[0, :, 0].T


mel[0], mask[0] = 0, 0
encode(0)
print("READY", flush=True)
for line in sys.stdin:
    i = int(line)
    out[i] = encode(i)
    print(i, flush=True)
