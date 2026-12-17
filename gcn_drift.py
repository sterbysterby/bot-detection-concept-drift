from utils import *
from models import *
import torch
import torch.nn as nn
from models import GCN
torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

def main():
    src = ("cresci-2015",)
    # src = ("cresci-2015",)
    rows = []
    # g_dst = load_graphs("twibot22", s)

    for s in src:
        # ds_src = load_dataset(s)

        for seed in SEEDS:
            g_src = load_graphs(s, None, seed)
            model, results, _ = build_train_model_gcn(g_src, seed)

            g_tgt = load_graphs("twibot22", scaler=g_src.scaler)

            results = evaluate_gcn(model, g_tgt.data, g_src.name)
            rows.append(parse_row(results, seed, "cross-era", "gcn"))
            
    df = pd.DataFrame(rows)
    df.to_csv("gcn_drift_results.csv", index=False)

    summary = summarise(df)
    export_summary(summary, "gcn_drift_appendix")
    export_summary(summary[["Dataset", "AUC", "PR-AUC", "Bot Rec.", "Bot Prec."]], "gcn_drift_main")
    print(summary)

if __name__ == "__main__":
    main()