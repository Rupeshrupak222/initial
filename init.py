import torch
import torch.nn as nn
import torch.nn.init as init


class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.fc1 = nn.Linear(128, 64)
        
        init.kaiming_normal_(self.fc1.weight, mode='fan_in', nonlinearity='relu')

    def forward(self, x):
        return self.fc1(x)

model = MyModel()

print("Weight shape:", model.fc1.weight.shape)
print("Weight sample values:\n", model.fc1.weight[:5])
