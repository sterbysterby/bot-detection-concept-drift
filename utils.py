import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch.nn as nn
from sklearn.metrics import classification_report, roc_auc_score, f1_score
import ijson

RNG_SEED = 67

TEST_SIZE = 0.3
N_EPOCHS_BASE = 10
N_EPOCHS_GCN = 200
DROPOUT_RATE = 0.3
LEARNING_RATE = 1e-3

CRESCI_DATASET_PATH = "Datasets/Fake_project_dataset_csv"
TWIBOT22_DATASET_PATH = "Datasets/Twibot-22"
TWIBOT22_REFERENCE_DATE = pd.Timestamp("2022-06-09", tz="UTC") # needs revising
CRESCI_REFERENCE_DATE = pd.Timestamp("2014-01-01", tz="UTC") # needs revising

CRESCI_DATASETS = [
    ("TFP.csv", 0),
    ("E13.csv", 0),
    ("INT.csv", 1),
    ("FSF.csv", 1),
    ("TWT.csv", 1)
]

def preprocess(csv):
    dataset = pd.DataFrame()
    
    for d, b in CRESCI_DATASETS:
        print(f"{CRESCI_DATASET_PATH}/{d}/{csv}")
        ds = pd.read_csv(f"{CRESCI_DATASET_PATH}/{d}/{csv}")
        ds["is_bot"] = b
        dataset = pd.concat([dataset, ds], ignore_index=True)

    return dataset

def build_features(dataset, reference_date):
    features = {}
    # "id","name","screen_name","statuses_count","followers_count"
    # "friends_count","favourites_count","listed_count","created_at"
    # "url","lang","time_zone","location","default_profile"
    # "default_profile_image","geo_enabled","profile_image_url"
    # "profile_banner_url","profile_use_background_image"
    # "profile_background_image_url_https","profile_text_color"
    # "profile_image_url_https","profile_sidebar_border_color"
    # "profile_background_tile","profile_sidebar_fill_color"
    # "profile_background_image_url","profile_background_color"
    # "profile_link_color","utc_offset","protected","verified"
    # "description","updated","dataset"
    
    µ = 1.0
    def to_num(field):
        return pd.to_numeric(field, 'coerce').fillna(0)

    # name = to_num(dataset["name"])
    followers = to_num(dataset["followers_count"])
    friends = to_num(dataset["friends_count"])
    statuses = to_num(dataset["statuses_count"])
    listed_count = to_num(dataset["listed_count"])

    features["followers"] = np.log1p(followers)
    features["friends"] = np.log1p(friends)
    features["statuses"] = np.log1p(statuses)
    features["listed_count"] = np.log1p(listed_count)

    created = pd.to_datetime(dataset["created_at"], 'coerce', utc=True)

    age = (reference_date - created).dt.days
    age = age.fillna(age.median())
    age = age.clip(lower=0)
    print("neg ages", (age < 0).sum())

    features["followers_friend_ratio"] = followers / (friends + µ)
    features["statuses_per_day"] = statuses / (age + µ)
    features["reputation"] = followers / (followers + friends + µ) # may remove

    features["screen_name_length"] = dataset["screen_name"].str.len()
    features["name_length"] = dataset["name"].str.len()

    return features

def build_tensors(X, y, batch_size, split=None):
    if split is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=TEST_SIZE,
            stratify=y,
            random_state=RNG_SEED
        )
    else:
        train_idx = np.where(split == "train")[0]
        test_idx = np.where(split == "test")[0]
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.to_numpy(), dtype=torch.float32).reshape(-1, 1)
    y_test_tensor = torch.tensor(y_test.to_numpy(), dtype=torch.float32).reshape(-1, 1)

    train_tensor_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_tensor_dataset, batch_size=batch_size, shuffle=True)

    return train_loader, X_test_tensor, y_test_tensor, y_train_tensor, scaler


def build_graph_edges(user_id_idx, users, friends, followers):
    # graph processing
    assert len(user_id_idx) == len(users)
    # print(users["id"].dtype)
    all_edges = pd.concat([friends, followers], ignore_index=True)
    labels = set(users["id"])
    
    mask = all_edges["source_id"].isin(labels) & all_edges["target_id"].isin(labels)
    
    internal_rows = all_edges[mask].copy().reset_index(drop=True)

    # canonicalise
    low = internal_rows[["source_id", "target_id"]].min(axis=1)
    hi = internal_rows[["source_id", "target_id"]].max(axis=1)

    # dedup
    edges = pd.DataFrame({"low":low, "hi":hi})
    edges = edges[edges["low"] != edges["hi"]]
    return edges.drop_duplicates()

def twibot_read(path):
    users = []
    with open(path, "rb") as f:
        for user in ijson.items(f, "item"):
            pm = user.get("public_metrics") or {}
            users.append({
                "id":               user["id"],
                "name":             user.get("name"),
                "screen_name":      user.get("username"), # renamed
                "created_at":       user.get("created_at"),
                "description":      user.get("description"),
                "followers_count":  pm.get("followers_count"),
                "friends_count":    pm.get("following_count"),
                "listed_count":     pm.get("listed_count"),
                "statuses_count":   pm.get("tweet_count")
            })
    
    return pd.DataFrame(users)

def baseline_training_loop(model, train_loader, y_train_tensor):
    #  if dataset_used == "Cresci":
    #     train_loader, X_test_tensor, y_test_tensor, y_train_tensor, scaler = build_tensors(X, y, 64)
    # elif dataset_used == "TwiBot-22":
    #     train_loader, X_test_tensor, y_test_tensor, y_train_tensor, scaler = build_tensors(X, y, 512, split=dataset["split"])

    # model
    n_pos = (y_train_tensor == 1).sum()
    n_neg = (y_train_tensor == 0).sum()
    crit = nn.BCEWithLogitsLoss(pos_weight=n_neg / n_pos)

    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # training loop

    for n in range(N_EPOCHS_BASE):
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
    
    return model

def load_twibot():
    dataset = pd.read_parquet("twibot22_users.parquet")
    labels = pd.read_csv(f"{TWIBOT22_DATASET_PATH}/label.csv")
    split = pd.read_csv(f"{TWIBOT22_DATASET_PATH}/split.csv")

    dataset = dataset.merge(labels, on="id", how="inner")
    dataset = dataset.merge(split, on="id", how="inner")
    dataset["is_bot"] = (dataset["label"] == "bot").astype(int)
    return dataset

def evaluate(model, X_tensor, y_tensor, name=""):
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > 0.5).float()

        y_true = y_tensor.numpy().ravel()
        y_pred = predictions.numpy().ravel()
        report = classification_report(y_true, y_pred)

        # print(report)
        # print("ROC_AUC:", roc_auc_score(y_true, probabilities.numpy().ravel()))
        return {"name" : name,
                "auc" : roc_auc_score(y_true, probabilities.numpy().ravel()),
                "f1": f1_score(y_true, y_pred),
                "report" : report,
        }

def print_results(results):
    for i, item in results.items():
        print(f"{i}\n{item}\n")