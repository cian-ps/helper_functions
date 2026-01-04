import matplotlib.pyplot as plt
import numpy as np
import torch

def accuracy(preds, truth):
    true_preds = preds == truth
    return true_preds.sum().item() / len(preds) * 100

def decision_boundary_plot(mdl, x, y, multi_class=False):
    x_cpu = x.cpu()
    y_cpu = y.cpu()
    x_grid, y_grid = np.meshgrid(np.linspace(x_cpu[:,0].min()-0.1, x_cpu[:,0].max()+0.1, 101),
                                 np.linspace(x_cpu[:,1].min()-0.1, x_cpu[:,1].max()+0.1, 101))
    mdl.eval()
    with torch.inference_mode():
        db_logits = mdl(torch.from_numpy(np.column_stack((x_grid.ravel(), y_grid.ravel()))).type(torch.float32).to("cuda"))
    if multi_class:
        db_preds = torch.softmax(db_logits, dim=1).argmax(dim=1)
    else:
        db_preds = torch.round(torch.sigmoid(db_logits))
    db = db_preds.reshape(x_grid.shape).cpu()
    plt.contourf(x_grid, y_grid, db, cmap="RdBu", alpha=0.7)
    plt.scatter(x_cpu[:,0], x_cpu[:,1], c=y_cpu, cmap="RdBu")
    plt.show()