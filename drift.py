from utils import *
from models import *
import torch
import torch.nn as nn

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

def main():
    cresci = preprocess("users.csv")
    X_src = pd.DataFrame(build_features(cresci, CRESCI_REFERENCE_DATE))
    y_src = cresci["is_bot"]

    train_loader, X_src_test, y_src_test, y_train, scaler = build_tensors(X_src, y_src, 64)

    model = Net(X_src.shape[1])
    model = baseline_training_loop(model, train_loader, y_train)

    src_results = evaluate(model, X_src_test, y_src_test, name="Cresci -> Cresci")
    print_results(src_results)

    twibot = load_twibot()
    X_target_all = pd.DataFrame(build_features(twibot, TWIBOT22_REFERENCE_DATE))
    y_target_all = twibot["is_bot"]

    assert list(X_src.columns == list(X_target_all.columns))

    test_idx = np.where(twibot["split"] == "test")[0]
    X_target = torch.tensor(scaler.transform(X_target_all.iloc[test_idx]),
                            dtype=torch.float32)
    y_target = torch.tensor(y_target_all.iloc[test_idx].to_numpy(),
                            dtype=torch.float32).reshape(-1,1)

    target_results = evaluate(model, X_target, y_target, "Cresci -> TwiBot22")
    print_results(target_results)
    
if __name__ == "__main__":
    main()