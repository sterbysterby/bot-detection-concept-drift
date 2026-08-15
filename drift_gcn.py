from utils import *
from models import *
import torch
import torch.nn as nn
from models import GCN
torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

def main():
    g_src = load_graphs("cresci-2015")

    model = GCN(g_src.data.x.shape[1])
    n_pos = (g_src.data.y[g_src.data.train_mask] == 1).sum()
    n_neg = (g_src.data.y[g_src.data.train_mask] == 0).sum()
    crit = nn.BCEWithLogitsLoss(pos_weight=n_neg / n_pos)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_gcn(model, optimiser, g_src.data, crit, g_src.n_epochs)
    source_results = evaluate_gcn(model, g_src.data, f"{g_src.name} -> {g_src.name}")
    print_results(source_results)
    

    g_tgt = load_graphs("twibot22")

    target_results = evaluate_gcn(model, g_tgt.data, f"{g_src.name} -> {g_tgt.name}")
    print_results(target_results)
    
if __name__ == "__main__":
    main()