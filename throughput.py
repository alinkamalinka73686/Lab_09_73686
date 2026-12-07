import torch
import time
from model import FashionCNN

model = FashionCNN()
model.eval()

batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]

for size in batch_sizes:

    images = torch.randn(size, 1, 28, 28)

    start = time.time()

    with torch.no_grad():
        model(images)

    end = time.time()

    throughput = size / (end - start)

    print("Batch size:", size)
    print("Throughput:", throughput)
