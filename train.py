import torch
from torch.utils.data import DataLoader
from dataset import train_data
from model import FashionCNN

model = FashionCNN()

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

loss_function = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for images, labels in train_loader:
    outputs = model(images)
    loss = loss_function(outputs, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

torch.save(model.state_dict(), "model.pth")

print("Training completed!")
