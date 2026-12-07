from codecarbon import EmissionsTracker
import torch
from model import FashionCNN
from dataset import train_data, test_data
from torch.utils.data import DataLoader

tracker = EmissionsTracker()

model = FashionCNN()
loader = DataLoader(train_data, batch_size=64)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_function = torch.nn.CrossEntropyLoss()

tracker.start()

for images, labels in loader:
    outputs = model(images)
    loss = loss_function(outputs, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

training_emissions = tracker.stop()

tracker = EmissionsTracker()
image, label = test_data[0]

tracker.start()

with torch.no_grad():
    model(image.unsqueeze(0))

inference_emissions = tracker.stop()

print("Training emissions:", training_emissions)
print("Inference emissions:", inference_emissions)
