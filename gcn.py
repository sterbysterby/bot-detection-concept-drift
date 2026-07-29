import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

from utils import *
from models import *

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

def main():
    # preprocessing
    users = preprocess("users.csv")
    friends = preprocess("friends.csv")
    followers = preprocess("followers.csv")
    user_id_idx = {uid: i for i, uid in enumerate(users["id"])}

    edges = build_graph_edges(user_id_idx, users, friends, followers)
    print(len(edges))

    edge_src = edges["low"].map(user_id_idx)
    edge_dst = edges["hi"].map(user_id_idx)

    print(edge_src.isna().sum(), edge_dst.isna().sum())
    
    fwd = torch.tensor([edge_src.to_numpy(), edge_dst.to_numpy()], dtype=torch.long)
    edge_ind = torch.cat([fwd, fwd.flip(0)], dim=1)


    # extract features as feature vector
    features : pd.DataFrame = build_features(users)
    
    X = pd.DataFrame(features)
    print(X.describe())
    print(X.isna().sum())

    y = users["is_bot"]
    print(y.value_counts())

    # tensor creation
    # train_loader, X_test_tensor, y_test_tensor, y_train_tensor = build_tensors(X, y)
    idx = np.arange(len(users))

    train_idx, test_idx = train_test_split(
        idx,
        test_size=0.3,
        stratify=y,
        random_state=RNG_SEED
    )

    train_mask = torch.zeros(len(users), dtype=torch.bool)
    test_mask = torch.zeros(len(users), dtype=torch.bool)

    train_mask[train_idx] = True
    test_mask[test_idx] = True

    scaler = StandardScaler()
    scaler.fit(X.iloc[train_idx])
    x = torch.tensor(scaler.transform(X), dtype=torch.float32)

    y_tensor = torch.tensor(y.to_numpy(), dtype=torch.float32).reshape(-1, 1)
    data = Data(x=x, edge_index=edge_ind, y=y_tensor)
    data.train_mask = train_mask
    data.test_mask = test_mask

    print(data)

    
    # model
    model = GCN(data.x.shape[1])
    n_pos = (data.y[data.train_mask] == 1).sum()
    n_neg = (data.y[data.train_mask] == 0).sum()
    crit = nn.BCEWithLogitsLoss(pos_weight=n_neg / n_pos)

    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # training loop

    for n in range(N_EPOCHS):
        model.train()
        # epoch_loss = 0.0

        # for xb, yb in train_loader:
        optimiser.zero_grad()
        logits = model(data.x, data.edge_index) # forwards
        
        loss = crit(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimiser.step()
        
        # epoch_loss += loss.item()
        print(f"epoch {n} : loss {loss.item():.4f}")
    
    # evaluation
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probabilities = torch.sigmoid(logits[data.test_mask])
        predictions = (probabilities > 0.5).float()

        y_true = data.y[data.test_mask].numpy().ravel()

        print(classification_report(y_true, predictions.numpy().ravel()))
        print("ROC_AUC:", roc_auc_score(y_true, probabilities.numpy().ravel()))
    
if __name__ == "__main__":
    main()

