import pandas as pd
import torch
import numpy as np
from models import Net
from utils import load_dataset, build_tensors, train_baseline, evaluate_baseline, print_results, RNG_SEED

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

def main():
    # preprocessing
    dataset_used = "twibot22"
    ds = load_dataset(dataset_used)

    # tensor creation
    train_loader, X_test_tensor, y_test_tensor, y_train_tensor, scaler = build_tensors(ds.X, ds.y, ds.batch_size, ds.split)
    
    # model + training
    model = Net(ds.X.shape[1])
    model = train_baseline(model, train_loader, y_train_tensor)
    
    # evaluation
    results = evaluate_baseline(model, X_test_tensor, y_test_tensor, dataset_used)
    print_results(results)

if __name__ == "__main__":
    main()