import pandas as pd
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from torch_geometric.data import Data

from utils import *
from models import *

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)


def main():
    # preprocessing
    g = load_graphs("twibot22")
    
    # model
    model = GCN(g.data.x.shape[1])
    n_pos = (g.data.y[g.data.train_mask] == 1).sum()
    n_neg = (g.data.y[g.data.train_mask] == 0).sum()
    crit = nn.BCEWithLogitsLoss(pos_weight=n_neg / n_pos)

    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # training loop
    train_gcn(model, optimiser, g.data, crit, g.n_epochs)
    
    # evaluation
    results = evaluate_gcn(model, g.data, g.name)
    print_results(results)

if __name__ == "__main__":
    main()

