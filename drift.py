from utils import *
from models import *
import torch
import torch.nn as nn

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

def main():
    ds_src = load_dataset("cresci-2017")

    train_loader, X_src_test, y_src_test, y_train, scaler = build_tensors(ds_src.X, ds_src.y, 64)

    model = Net(ds_src.X.shape[1])
    model = train_baseline(model, train_loader, y_train)

    src_results = evaluate_baseline(model, X_src_test, y_src_test, name=f"{ds_src.name} -> {ds_src.name}")
    print_results(src_results)

    ds_tgt = load_dataset("twibot22")

    X_tgt_all = ds_tgt.X
    y_tgt_all = ds_tgt.data["is_bot"]

    assert list(ds_src.X.columns) == list(X_tgt_all.columns)

    test_idx = np.where(ds_tgt.data["split"] == "test")[0]

    X_target = torch.tensor(scaler.transform(X_tgt_all.iloc[test_idx]), dtype=torch.float32)
    y_target = torch.tensor(y_tgt_all.iloc[test_idx].to_numpy(), dtype=torch.float32).reshape(-1,1)

    target_results = evaluate_baseline(model, X_target, y_target, f"{ds_src.name} -> {ds_tgt.name}")
    print_results(target_results)
    
if __name__ == "__main__":
    main()