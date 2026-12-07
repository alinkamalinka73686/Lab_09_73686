import torch
import time
import numpy as np
from model import FashionCNN
from dataset import test_data

model = FashionCNN()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

image, label = test_data[0]

times = []

with torch.no_grad():

    for i in range(10):
        model(image.unsqueeze(0))

    for i in range(100):
        start = time.time()

        model(image.unsqueeze(0))

        end = time.time()
        times.append(end - start)

print("p50:", np.percentile(times, 50))
print("p95:", np.percentile(times, 95))
print("p99:", np.percentile(times, 99))
