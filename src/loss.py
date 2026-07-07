import torch


def loss_fn(pred: torch.Tensor, target: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor: 
    # pred: (T, N), target: (N,), missing_mask: (N,)
    return -(
        torch.where(missing_mask, -torch.inf, pred).log_softmax(dim = -1).nan_to_num(0) * 
        torch.where(missing_mask, 0, target)
        ).sum(-1).sum(0)
    # L = -\sum_{t=1}^T \sum_{i=1}^N (1 - mask_i) * target_i * log(p_{t,i})
    # where p_{t,i} = exp(pred_{t,i}) / \sum_{j: mask_j=0} exp(pred_{t,j})