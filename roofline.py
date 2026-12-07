import numpy as np
import time

sizes = [128, 256, 512, 1024, 2048]

for n in sizes:

    a = np.random.rand(n, n)
    b = np.random.rand(n, n)

    start = time.time()
    c = np.dot(a, b)
    end = time.time()

    elapsed = end - start

    flops = (2 * n ** 3) / elapsed

    print("Matrix size:", n)
    print("FLOPs per second:", flops)


a = np.random.rand(1000000)
b = np.random.rand(1000000)

start = time.time()
c = a + b
end = time.time()

bandwidth = (3 * 4 * len(a)) / (end - start)

print("Memory bandwidth:", bandwidth)
