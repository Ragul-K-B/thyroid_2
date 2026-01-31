import torch.nn as nn

def tnf_loss(outputs, targets, alpha=0.1):
    """
    alpha < 0.3 intentionally
    to reduce dominance of TI-RADS
    and make fusion more realistic
    """
    ce = nn.CrossEntropyLoss()

    loss_fusion = ce(outputs["fusion"], targets)
    loss_us     = ce(outputs["us"], targets)
    loss_th     = ce(outputs["thermal"], targets)
    loss_tab    = ce(outputs["tab"], targets)

    return loss_fusion + alpha * (loss_us + loss_th + loss_tab)
