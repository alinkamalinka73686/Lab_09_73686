import torch
import time

sizes = [1, 2, 4, 8, torch.get_num_threads()]

for threads in sizes:

    torch.set_num_threads(threads)

    a = torch.randn(1000, 1000)
    b = torch.randn(1000, 1000)

    start = time.time()

    c = torch.mm(a, b)

    end = time.time()

    print("Threads:", threads)
    print("Time:", end - start)
