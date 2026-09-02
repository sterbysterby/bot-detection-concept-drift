import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, accuracy_score, average_precision_score
import ijson
from dataclasses import dataclass
from torch_geometric.data import Data
from os.path import exists
from models import *
RNG_SEED = 67

# SEEDS = (222, 333)
SEEDS = (222, 333, 444, 520, 777)

TEST_SIZE = 0.3
N_EPOCHS_BASE = 10
N_EPOCHS_GCN = 200
LEARNING_RATE = 1e-3
METRICS = ["auc", "pr_auc", "f1", "precision_bot", "recall_bot", "accuracy"]
LABELS = ["Dataset", "type", "model"]
DISPLAY_NAMES = {
    "cresci-2015" : "Cresci-2015",
    "cresci-2017" : "Cresci-2017",
    "twibot22" : "TwiBot-22"
}

DATASETS = {
    "cresci-2017" : {
        "path": "Datasets/cresci-2017.csv/datasets_full.csv",
        "groups" : [
            ("fake_followers.csv", 1),
            ("genuine_accounts.csv", 0),
            ("social_spambots_1.csv",1),
            ("social_spambots_2.csv",1),
            ("social_spambots_3.csv",1),
            ("traditional_spambots_1.csv", 1),
            ("traditional_spambots_2.csv", 1),
            ("traditional_spambots_3.csv", 1),
            ("traditional_spambots_4.csv", 1)
        ],
        "reference_date" : pd.Timestamp("2017-01-01", tz="UTC"), # needs revising
        "batch_size" : 64,
        "has_graph" : False,
        "n_epochs_base" : 10,
        "n_epochs_gcn" : None
    },
    "cresci-2015" : {
        "path": "Datasets/Fake_project_dataset_csv",
        "groups" : [
            ("TFP.csv", 0),
            ("E13.csv", 0),
            ("INT.csv", 1),
            ("FSF.csv", 1),
            ("TWT.csv", 1)
        ],
        "reference_date" : pd.Timestamp("2014-01-01", tz="UTC"), # needs revising
        "batch_size" : 64,
        "has_graph" : True,
        "n_epochs_base" : 10,
        "n_epochs_gcn" : 200
    },
    "twibot22" : {
        "path": "Datasets/Twibot-22",
        "reference_date": pd.Timestamp("2022-06-09", tz="UTC"), # needs revising
        "batch_size" : 512,
        "has_graph" : True,
        "n_epochs_base" : 10,
        "n_epochs_gcn" : 80 
    }
}

@dataclass
class dataset:
        name: str
        data: pd.DataFrame
        X : pd.DataFrame
        y : pd.Series
        batch_size : int
        n_epochs : int
        split : pd.Series | None = None

def load_dataset(name, csv="users.csv"):
    cfg = DATASETS[name]

    if name not in ("twibot22", "cresci-2017", "cresci-2015"):
        raise ValueError(f"Unknown dataset: {name}")
    
    if name == "twibot22":
        data = preprocess_twibot(cfg["path"])
    elif "cresci" in name:
        data = preprocess(csv, cfg["path"], cfg["groups"])
        
    split = data["split"] if "split" in data.columns else None
    
    X = pd.DataFrame(build_features(data, cfg["reference_date"]))
    y = data["is_bot"]
    batch_size = cfg["batch_size"]
    return dataset(name=name,
                   data = data,
                   X = X,
                   y = y,
                   batch_size=batch_size,
                   split=split,
                   n_epochs=cfg["n_epochs_base"])

@dataclass
class graphset:
    name : str
    data : Data
    scaler : StandardScaler
    n_epochs : int
def load_graphs(name, scaler=None, seed=RNG_SEED):
    cfg = DATASETS[name]

    if not cfg["has_graph"]:
        raise TypeError(f"No graphs supported for dataset: {name}")
    
    ds = load_dataset(name)

    if name == "cresci-2015":
        friends = preprocess("friends.csv", cfg["path"], cfg["groups"])
        followers = preprocess("followers.csv", cfg["path"], cfg["groups"])
        all_edges = pd.concat([friends, followers], ignore_index=True)
    elif name == "twibot22":
        all_edges = cached_parquet("twibot22_edges.parquet", lambda: extract_edges_twibot(f"{cfg["path"]}/edge.csv"))
    

    edges = build_graph_edges(ds.data, all_edges)

    user_id_idx = {uid: i for i, uid in enumerate(ds.data["id"])}
    src, dst = edges["lo"].map(user_id_idx), edges["hi"].map(user_id_idx)

    fwd = torch.from_numpy(np.stack([src.to_numpy(), dst.to_numpy()])).long()
    # fwd = torch.tensor([src.to_numpy(), dst.to_numpy()], dtype=torch.long)
    edge_index = torch.cat([fwd, fwd.flip(0)], dim=1)

    idx = np.arange(len(ds.data))

    if ds.split is not None:
        train_idx = np.where(ds.split == "train")[0]
        test_idx = np.where(ds.split == "test")[0]
    else:
        train_idx, test_idx = train_test_split(
            idx,
            test_size=0.3,
            stratify=ds.y,
            random_state=seed
        )

    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(ds.X.iloc[train_idx])

    x = torch.tensor(scaler.transform(ds.X), dtype=torch.float32)
    y = torch.tensor(ds.y.to_numpy(), dtype=torch.float32).reshape(-1, 1)

    data = Data(x=x, edge_index=edge_index, y=y)
    train_mask = torch.zeros(len(ds.data), dtype=torch.bool)
    test_mask = torch.zeros (len(ds.data), dtype=torch.bool)

    train_mask[train_idx] = True
    test_mask[test_idx]   = True
    
    data.train_mask = train_mask
    data.test_mask  = test_mask 
    
    return graphset (
        name=name,
        data=data,
        scaler=scaler,
        n_epochs=cfg["n_epochs_gcn"]
    )

def preprocess(csv, dataset_path, datasets):
    dataset = pd.DataFrame()
    
    for d, b in datasets:
        print(f"{dataset_path}/{d}/{csv}")
        ds = pd.read_csv(f"{dataset_path}/{d}/{csv}")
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

    features["followers_friend_ratio"] = followers / (friends + µ)
    features["statuses_per_day"] = statuses / (age + µ)
    features["reputation"] = followers / (followers + friends + µ) # may remove

    features["screen_name_length"] = dataset["screen_name"].fillna("").str.len()
    features["name_length"] = dataset["name"].fillna("").str.len()

    return features

def build_tensors(X, y, batch_size, split=None, seed=RNG_SEED):
    assert X.isna().sum().sum() == 0, X.isna().sum()

    if split is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=TEST_SIZE,
            stratify=y,
            random_state=seed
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


def build_graph_edges(data, all_edges):
    # graph processing
    labels = set(data["id"])
    
    mask = all_edges["source_id"].isin(labels) & all_edges["target_id"].isin(labels)
    
    internal_rows = all_edges[mask].copy().reset_index(drop=True)

    # canonicalise
    low = internal_rows[["source_id", "target_id"]].min(axis=1)
    hi = internal_rows[["source_id", "target_id"]].max(axis=1)

    # dedup
    edges = pd.DataFrame({"lo":low, "hi":hi})
    edges = edges[edges["lo"] != edges["hi"]]
    return edges.drop_duplicates()

def cached_parquet(parq_path, build_fn):
    if exists(parq_path):
        return pd.read_parquet(parq_path)
    
    print(f"Parquet doesn't exist for file {parq_path}..\nBuilding, might cause a stall.")
    
    df = build_fn()
    df.to_parquet(parq_path)
    return df

def extract_edges_twibot(path):
    target_cols = ["followers", "following"]
    parts = []

    for i, chunk in enumerate(pd.read_csv(path, chunksize=5000000)):
        x = chunk[chunk["relation"].isin(target_cols)]
        x["source_id"] = x["source_id"].str.removeprefix("u").astype("int64")
        x["target_id"] = x["target_id"].str.removeprefix("u").astype("int64")

        parts.append(x[["source_id", "target_id"]])
        print(f"Chunk {i}: ++ {len(x)} / {len(chunk)}")
    
    edges = pd.concat(parts, ignore_index=True)
    print(f"Sum of edges : {len(edges)}")
    return edges


def twibot_read(path):
    users = []
    with open(path, "rb") as f:
        for user in ijson.items(f, "item"):
            pm = user.get("public_metrics") or {}
            users.append({
                "id":               int(user["id"].removeprefix("u")),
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

def train_baseline(model, train_loader, y_train_tensor, n_epochs):
    # model
    model.train()
    n_pos = (y_train_tensor == 1).sum()
    n_neg = (y_train_tensor == 0).sum()
    crit = nn.BCEWithLogitsLoss(pos_weight=n_neg / n_pos)

    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # training loop

    for n in range(n_epochs):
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

def train_gcn(model, optimiser, data, crit, n_epochs):
    model.train()
    for n in range(n_epochs):
        model.train()

        optimiser.zero_grad()
        logits = model(data.x, data.edge_index) # forwards
        
        loss = crit(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimiser.step()
        
        print(f"epoch {n} : loss {loss.item():.4f}")
    

def preprocess_twibot(path):
    dataset = cached_parquet("twibot22_users.parquet",
                             lambda: twibot_read(f"{path}/user.json"))
    labels = pd.read_csv(f"{path}/label.csv")
    split = pd.read_csv(f"{path}/split.csv")

    labels["id"] = labels["id"].str.removeprefix("u").astype("int64")
    split["id"] = split["id"].str.removeprefix("u").astype("int64")

    dataset = dataset.merge(labels, on="id", how="inner")
    dataset = dataset.merge(split, on="id", how="inner")
    dataset["is_bot"] = (dataset["label"] == "bot").astype(int)
    return dataset

def evaluate_baseline(model, X_tensor, y_tensor, name=""):
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > 0.5).float()

        y_true = y_tensor.numpy().ravel()
        y_pred = predictions.numpy().ravel()
        # report = classification_report(y_true, y_pred)

        return {"name" : name,
                "auc" : roc_auc_score(y_true, probabilities.numpy().ravel()),
                "f1": f1_score(y_true, y_pred),
                "precision_bot": precision_score(y_true, y_pred, zero_division=0),
                "recall_bot": recall_score(y_true, y_pred, zero_division=0),
                "accuracy" : accuracy_score(y_true, y_pred),
                "pr_auc" : average_precision_score(y_true, probabilities.numpy().ravel())
                # "report" : report,
        }

def evaluate_gcn(model, data, name=None):
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probabilities = torch.sigmoid(logits[data.test_mask])
        predictions = (probabilities > 0.5).float()

        y_true = data.y[data.test_mask].numpy().ravel()
        y_pred = predictions.numpy().ravel()
        # report = classification_report(y_true, y_pred)

        return {"name" : name,
                "auc" : roc_auc_score(y_true, probabilities.numpy().ravel()),
                "f1": f1_score(y_true, y_pred),
                "precision_bot": precision_score(y_true, y_pred, zero_division=0),
                "recall_bot": recall_score(y_true, y_pred, zero_division=0),
                "accuracy" : accuracy_score(y_true, y_pred),
                "pr_auc" : average_precision_score(y_true, probabilities.numpy().ravel())
        }

def print_results(results):
    for i, item in results.items():
        print(f"{i}\n{item}\n")

def build_train_model_baseline(ds : dataset, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    train_loader, X_src_test, y_src_test, y_train, scaler = build_tensors(ds.X, ds.y, ds.batch_size, ds.split, seed)

    model = Net(ds.X.shape[1])
    model = train_baseline(model, train_loader, y_train, ds.n_epochs)

    results = evaluate_baseline(model, X_src_test, y_src_test, name=ds.name)
    
    return model, results, scaler

def build_train_model_gcn(g, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = GCN(g.data.x.shape[1])
    n_pos = (g.data.y[g.data.train_mask] == 1).sum()
    n_neg = (g.data.y[g.data.train_mask] == 0).sum()
    crit = nn.BCEWithLogitsLoss(pos_weight=n_neg / n_pos)

    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # training loop
    train_gcn(model, optimiser, g.data, crit, g.n_epochs)
    
    # evaluation
    results = evaluate_gcn(model, g.data, g.name)
    return model, results, optimiser
    

def parse_row(target_results, seed, type, model):
    return {**target_results, "seed" : seed, "type" : type, "model" : model}
    
def summarise(df):
    group = df.groupby(["name", "type", "model"])[METRICS].agg(["mean", "std"])
    out = pd.DataFrame(index=group.index)
    for m in METRICS:
        out[m] = (group[(m, "mean")].map("{:.3f}".format)
                    + " $\\pm$ "
                    + group[(m, "std")].map("{:.3f}".format))
    
    out = out.rename(columns={"auc" : "AUC", "pr_auc" : "PR-AUC", "f1" : "F1", "recall_bot" : "Bot Rec.", "precision_bot" : "Bot Prec.", "accuracy" : "Acc."}).reset_index()
    out["name"] = out["name"].map(DISPLAY_NAMES).fillna(out["name"])
    out = out.rename(columns={"name" : "Dataset"})
    return out

def export_summary(summary, name):
    summary.to_csv(f"{name}_summary.csv", index=False)
    n_label = sum(l in LABELS for l in summary.columns)

    fmt = "l" * n_label + "r" * (len(summary.columns) - n_label)
    with open(f"{name}_summary.tex", "w") as f:
        f.write(summary.to_latex(escape=False, index=False,
                                 column_format=fmt))