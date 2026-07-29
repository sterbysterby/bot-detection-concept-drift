from utils import DROPOUT_RATE
import torch.nn as nn
from torch_geometric.nn import GCNConv
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.input = nn.Linear(input_dim, 64)
        self.hidden = nn.Linear(64, 32)
        self.out = nn.Linear(32, 1)
        self.drop = nn.Dropout(DROPOUT_RATE)
    
    def forward(self, x):
        # input layer
        x = self.input(x)
        x = F.relu(x)
        x = self.drop(x)
        # hidden layer
        x = self.hidden(x)
        x = F.relu(x)
        # output layer
        x = self.out(x)
        return x

class GCN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.conv1 = GCNConv(input_dim, 64)
        self.conv2 = GCNConv(64, 32)
        self.out = nn.Linear(32, 1)
        self.drop = nn.Dropout(DROPOUT_RATE)

    def forward(self, x, edge_ind):
        x = self.conv1(x, edge_ind)
        x = F.relu(x)
        x = self.drop(x)
        x = self.conv2(x, edge_ind)
        x = F.relu(x)
        x = self.out(x)
        return x
