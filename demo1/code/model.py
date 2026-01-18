import torch
from torch import nn
from torchvision import transforms
from torchvision.models import vgg16
from yolo_dataset import YOLODataset


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extract = vgg16().features
        self.fc_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512*14*14,4096),
            nn.ReLU(),
            nn.Linear(4096,1024),
            nn.ReLU(),
            nn.Linear(1024,8)
        )

    def forward(self,x):
        x =  self.feature_extract(x)
        return self.fc_layer(x)

class loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.location_loss = nn.MSELoss()
        self.class_loss = nn.CrossEntropyLoss()

    def forward(self,predicts,targets):



if __name__ == '__main__':
    model = Model()
    print(model)
    input = torch.randn(1,3,448,448)
    output = model(input)
    print(output)