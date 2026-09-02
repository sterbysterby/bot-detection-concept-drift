import torch
import numpy as np

from utils import *
from models import *

torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)


def main():
    src = ("cresci-2015", "twibot22")
    # src = ("cresci-2015",)
    rows = []

    for s in src:
        # ds_src = load_dataset(s)

        for seed in SEEDS:
            g = load_graphs(s, seed=seed)
            _, results, _ = build_train_model_gcn(g, seed)
            rows.append(parse_row(results, seed, "in-distribution", "gcn"))

    df = pd.DataFrame(rows)
    df.to_csv("gcn_results.csv", index=False)

    summary = summarise(df)
    export_summary(summary, "gcn_appendix")
    export_summary(summary[["Dataset", "AUC", "PR-AUC", "Bot Rec.", "Bot Prec."]], "gcn_main")
    print(summary)

if __name__ == "__main__":
    main()

