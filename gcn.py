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

    return
    # preprocessing
    g = load_graphs("twibot22", seed)
    
    # model
    model = GCN(g.data.x.shape[1])
    n_pos = (g.data.y[g.data.train_mask] == 1).sum()
    n_neg = (g.data.y[g.data.train_mask] == 0).sum()
    crit = nn.BCEWithLogitsLoss(pos_weight=n_neg / n_pos)

    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # training loop
    train_gcn(model, optimiser, g.data, crit, g.n_epochs)
    
    # evaluation
    results = evaluate_gcn(model, g.data, g.name)
    print_results(results)

if __name__ == "__main__":
    main()

