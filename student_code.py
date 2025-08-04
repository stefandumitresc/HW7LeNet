# python imports
import os
from tqdm import tqdm

# torch imports
import torch
import torch.nn as nn
import torch.optim as optim

# helper functions for computer vision
import torchvision
import torchvision.transforms as transforms


class LeNet(nn.Module):
    def __init__(self, input_shape=(32, 32), num_classes=100):
        super(LeNet, self).__init__()
       
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5, stride=1)
        self.relu1 = nn.ReLU()
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)
        self.relu2 = nn.ReLU()
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        x = torch.randn(1, 3, *input_shape)
        x = self.maxpool1(self.relu1(self.conv1(x)))
        x = self.maxpool2(self.relu2(self.conv2(x)))
        flatten_size = x.view(1, -1).size(1)

        self.fc1 = nn.Linear(flatten_size, 256)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu4 = nn.ReLU()
        self.fc3 = nn.Linear(128, num_classes)



    def forward(self, x):
        shape_dict = {}
        


        x = self.conv1(x)
        x = self.relu1(x)
        x = self.maxpool1(x)
        shape_dict[1] = list(x.shape)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.maxpool2(x)
        shape_dict[2] = list(x.shape)

        x = x.view(x.size(0), -1)
        shape_dict[3] = list(x.shape)

        x = self.fc1(x)
        x = self.relu3(x)
        shape_dict[4] = list(x.shape)
        
        x = self.fc2(x)
        x = self.relu4(x)
        shape_dict[5] = list(x.shape)
        
        x = self.fc3(x)
        shape_dict[6] = list(x.shape)
        return x, shape_dict


def count_model_params():
    '''
    return the number of trainable parameters of LeNet.
    '''
    model = LeNet()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return total_params/1e6


def train_model(model, train_loader, optimizer, criterion, epoch):
    """
    model (torch.nn.module): The model created to train
    train_loader (pytorch data loader): Training data loader
    optimizer (optimizer.*): A instance of some sort of optimizer, usually SGD
    criterion (nn.CrossEntropyLoss) : Loss function used to train the network
    epoch (int): Current epoch number
    """
    model.train()
    train_loss = 0.0
    for input, target in tqdm(train_loader, total=len(train_loader)):
        

        
        optimizer.zero_grad()
        
        output, _ = model(input)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

       
        train_loss += loss.item()

    train_loss /= len(train_loader)
    print('[Training set] Epoch: {:d}, Average loss: {:.4f}'.format(epoch+1, train_loss))

    return train_loss


def test_model(model, test_loader, epoch):
    model.eval()
    correct = 0
    with torch.no_grad():
        for input, target in test_loader:
            output, _ = model(input)
            pred = output.max(1, keepdim=True)[1]
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_acc = correct / len(test_loader.dataset)
    print('[Test set] Epoch: {:d}, Accuracy: {:.2f}%\n'.format(
        epoch+1, 100. * test_acc))

    return test_acc
