from codecarbon import EmissionsTracker
import torch
from torch.utils.data import DataLoader
from model import FashionCNN
from dataset import train_data, test_data

model = FashionCNN()
loader = DataLoader(train_data, batch_size=64)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_function = torch.nn.CrossEntropyLoss()

tracker = EmissionsTracker(output_file="training_emissions.csv")
tracker.start()

for images, labels in loader:
    outputs = model(images)
    loss = loss_function(outputs, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

training_emissions = tracker.stop()

tracker = EmissionsTracker(output_file="inference_emissions.csv")
tracker.start()

image, label = test_data[0]

with torch.no_grad():
    model(image.unsqueeze(0))

inference_emissions = tracker.stop()

print("Training emissions:", training_emissions)
print("Inference emissions:", inference_emissions)
