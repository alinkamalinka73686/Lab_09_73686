import torch
import torchvision
import time
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

print("Starting the benchmark...")

print("PyTorch version:", torch.__version__)

print("GPU available:", torch.cuda.is_available())

print("Ready for testing!")
