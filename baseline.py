import numpy as np
import pandas as pd
# from utils import load_dataset, build_tensors, train_baseline, evaluate_baseline, print_results, SEEDS
from utils import *
# torch.manual_seed(RNG_SEED)
# np.random.seed(RNG_SEED)

def main():
    # preprocessing
    
    src = ("cresci-2015", "cresci-2017", "twibot22")
    # src = ("cresci-2015",)
    rows = []

    for s in src:
        ds_src = load_dataset(s)

        for seed in SEEDS:
            _, results, _ = build_train_model_baseline(ds_src, seed)
            rows.append(parse_row(results, seed, "in-distribution", "mlp"))

    df = pd.DataFrame(rows)
    df.to_csv("baseline_results.csv", index=False)

    summary = summarise(df)
    export_summary(summary, "baseline_appendix")
    export_summary(summary[["Dataset", "AUC", "PR-AUC", "Bot Rec.", "Bot Prec."]], "baseline_main")
    print(summary)

if __name__ == "__main__":
    main()