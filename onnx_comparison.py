import torch
import time
import numpy as np
import onnx
import onnxruntime as ort
from model import FashionCNN

model = FashionCNN()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

image = torch.randn(1, 1, 28, 28)

torch.onnx.export(
    model,
    image,
    "model.onnx",
    input_names=["input"],
    output_names=["output"]
)

pytorch_times = []

for i in range(10):
    model(image)

for i in range(100):
    start = time.time()
    model(image)
    pytorch_times.append(time.time() - start)

session = ort.InferenceSession("model.onnx")
onnx_times = []

for i in range(10):
    session.run(None, {"input": image.numpy()})

for i in range(100):
    start = time.time()
    session.run(None, {"input": image.numpy()})
    onnx_times.append(time.time() - start)

print("PyTorch p50:", np.percentile(pytorch_times, 50))
print("ONNX p50:", np.percentile(onnx_times, 50))
print("PyTorch variation:", np.std(pytorch_times))
print("ONNX variation:", np.std(onnx_times))
