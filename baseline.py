import pandas as pd
import sklearn.model_selection
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, auc, classification_report, roc_auc_score


RNG_SEED = 67
N_EPOCHS = 10
CRESCI_REFERENCE = pd.Timestamp("2014-01-01", tz="UTC") # needs revising

CRESCI_DATASETS = [
    ("TFP.csv", 0),
    ("E13.csv", 0),
    ("INT.csv", 1),
    ("FSF.csv", 1),
    ("TWT.csv", 1)
]

CRESCI_DATASET_PATH = "Datasets/Fake_project_dataset_csv"

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

def preprocess():
    # for n in range(len(CSVS_DATASET)):

    dataset = pd.DataFrame()
    
    for d, b in CRESCI_DATASETS:
        print(f"{CRESCI_DATASET_PATH}/{d}/users.csv")
        ds = pd.read_csv(f"{CRESCI_DATASET_PATH}/{d}/users.csv")
        ds["is_bot"] = b
        dataset = pd.concat([dataset, ds], ignore_index=True)

    return dataset


def build_features(dataset):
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
    if True: # Check CRESCI or TwiBot
        age = (CRESCI_REFERENCE - created).dt.days

    age = age.fillna(age.median())

    features["followers_friend_ratio"] = followers / (friends + µ)
    features["statuses_per_day"] = statuses / (age + µ)
    features["reputation"] = followers / (followers + friends + µ) # may remove

    features["screen_name_length"] = dataset["screen_name"].str.len()
    features["name_length"] = dataset["name"].str.len()

    return features

def build_tensors(X, y):
    TEST_SIZE = 0.3
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RNG_SEED
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.to_numpy(), dtype=torch.float32).reshape(-1, 1)
    y_test_tensor = torch.tensor(y_test.to_numpy(), dtype=torch.float32).reshape(-1, 1)

    train_tensor_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_tensor_dataset, batch_size=64, shuffle=True)

    return train_loader, X_test_tensor, y_test_tensor, y_train_tensor

DROPOUT_RATE = 0.3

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

def main():
    # preprocessing
    dataset = preprocess()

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