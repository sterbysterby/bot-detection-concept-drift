from utils import *
from models import *
import torch

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)


def main():
    src = ("cresci-2015", "cresci-2017")
    ds_tgt = load_dataset("twibot22")
    test_idx = np.where(ds_tgt.data["split"] == "test")[0]
    y_target = torch.tensor(ds_tgt.y.iloc[test_idx].to_numpy(), dtype=torch.float32).reshape(-1,1)
    # src = ("cresci-2015",)
    rows = []

    for s in src:
        ds_src = load_dataset(s)
        assert list(ds_src.X.columns) == list(ds_tgt.X.columns)

        for seed in SEEDS:
            model, results, scaler = build_train_model_baseline(ds_src, seed)

            X_target = torch.tensor(scaler.transform(ds_tgt.X.iloc[test_idx]), dtype=torch.float32)

            target_results = evaluate_baseline(model, X_target, y_target, ds_src.name)
            rows.append(parse_row(target_results, seed, "cross-era", "mlp"))

    df = pd.DataFrame(rows)
    df.to_csv("baseline_drift_results.csv", index=False)

    summary = summarise(df)
    export_summary(summary, "baseline_drift_appendix")
    export_summary(summary[["Dataset", "AUC", "PR-AUC", "Bot Rec.", "Bot Prec."]], "baseline_drift_main")
    print(summary)
    return

    src = ("cresci-2015", "cresci-2017")
    ds_tgt = load_dataset("twibot22")
    test_idx = np.where(ds_tgt.data["split"] == "test")[0]
    y_target = torch.tensor(ds_tgt.y.iloc[test_idx].to_numpy(), dtype=torch.float32).reshape(-1,1)
    rows = []
    
    for s in src:
        ds_src = load_dataset(s)


        for seed in SEEDS:
            model, _, scaler = build_train_model_baseline(ds_src, seed)
            # rows.append({**result, "seed" : seed, "type" : "in-distribution", "model" : "mlp"})

            X_target = torch.tensor(scaler.transform(ds_tgt.X.iloc[test_idx]), dtype=torch.float32)

            target_results = evaluate_baseline(model, X_target, y_target, f"{ds_src.name} -> {ds_tgt.name}")
            rows.append(parse_row(target_results, seed, "cross-era", "mlp"))

        df = pd.DataFrame(rows)
        df.to_csv(f"{ds_src.name}-{ds_tgt.name}.csv", index=False)
        print(df.groupby("type")[["auc", "f1"]].agg(["mean", "std"]))
    
if __name__ == "__main__":
    main()