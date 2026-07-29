import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
# import torch.nn.functional as F
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from models import *
from utils import *

CRESCI_DATASET_PATH = "Datasets/Fake_project_dataset_csv"

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

def main():
    # preprocessing
    dataset = preprocess("users.csv")

    # extract features as feature vector
    features : pd.DataFrame = build_features(dataset)
    
    X = pd.DataFrame(features)
    print(X.describe())
    print(X.isna().sum())

    y = dataset["is_bot"]
    print(y.value_counts())

    # tensor creation
    train_loader, X_test_tensor, y_test_tensor, y_train_tensor = build_tensors(X, y)
    

    # model
    model = Net(X.shape[1])
    n_pos = (y_train_tensor == 1).sum()
    n_neg = (y_train_tensor == 0).sum()
    crit = nn.BCEWithLogitsLoss(pos_weight=n_neg / n_pos)

    LEARNING_RATE = 1e-3
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # training loop

    for n in range(N_EPOCHS):
        model.train()
        epoch_loss = 0.0

        for xb, yb in train_loader:
            optimiser.zero_grad()
            logits = model(xb) # forwards
            
            loss = crit(logits, yb)
            loss.backward()
            optimiser.step()
            
            epoch_loss += loss.item()
        print(f"epoch {n} : loss {epoch_loss / len(train_loader):.4f}")
    
    # evaluation
    model.eval()
    with torch.no_grad():
        logits = model(X_test_tensor)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > 0.5).float()

        y_true = y_test_tensor.numpy().ravel()
        y_pred = predictions.numpy().ravel()
        report = classification_report(y_true, y_pred)

        print(report)
        print("ROC_AUC:", roc_auc_score(y_true, probabilities.numpy().ravel()))
    
if __name__ == "__main__":
    main()