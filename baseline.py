import pandas as pd
import torch
import numpy as np
from models import *
from utils import *

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

def main():
    # preprocessing
    # dataset_used = "TwiBot-22"
    dataset_used = "Cresci"
    if dataset_used not in ("TwiBot-22", "Cresci"):
        print("error: invalid dataset selection")
        return
    
    elif dataset_used == "TwiBot-22":
        dataset = load_twibot()
        features = build_features(dataset, TWIBOT22_REFERENCE_DATE)
    
    elif dataset_used == "Cresci":
        dataset = preprocess("users.csv")
        # extract features as feature vector
        features : pd.DataFrame = build_features(dataset, CRESCI_REFERENCE_DATE)
    
    X = pd.DataFrame(features)

    y = dataset["is_bot"]

    # tensor creation
    if dataset_used == "Cresci":
        train_loader, X_test_tensor, y_test_tensor, y_train_tensor, scaler = build_tensors(X, y, 64)
    elif dataset_used == "TwiBot-22":
        train_loader, X_test_tensor, y_test_tensor, y_train_tensor, scaler = build_tensors(X, y, 512, split=dataset["split"])

    # model
    model = Net(X.shape[1])
    model = baseline_training_loop(model, train_loader, y_train_tensor)
    
    # evaluation
    results = evaluate(model, X_test_tensor, y_test_tensor, dataset_used)
    print(results)

if __name__ == "__main__":
    main()