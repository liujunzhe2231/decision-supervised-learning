from typing import List, Dict
import tqdm

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sophia import SophiaG


class OneHotWeightCollection:
    def __init__(self, yearmons: List[str], num_item: int, device: torch.device):
        super().__init__()
        self.device = device

        self.yearmons = yearmons
        self.num_item = num_item
        self.weight = {yearmon:torch.zeros((self.num_item), dtype = torch.float, device = self.device) for yearmon in yearmons}

    def calculate_one_hot_weights(self, data: pd.DataFrame, missing_mask: Dict[str, torch.Tensor]):
        for yearmon in tqdm.tqdm(self.yearmons):
            argmax = np.argmax(data['log_tr'].loc[yearmon].sum(0)) # int
            self.weight[yearmon][argmax] = 1

    def get_weights(self):
        return {yearmon:self.weight[yearmon].cpu() for yearmon in self.yearmons}

class MaxSharpeWeightCollection(nn.Module):
    def __init__(self, yearmons: List[str], num_item: int, device: torch.device):
        super().__init__()
        self.device = device

        self.yearmons = yearmons
        self.num_item = num_item
        self.log_weight = nn.ParameterDict(
            {yearmon:torch.zeros((self.num_item), dtype = torch.float, device = self.device)
             for yearmon in yearmons}
        ) 

    def objective(self, yearmon: str, mean: torch.Tensor, cov: torch.Tensor, target_data: torch.Tensor, mask: torch.Tensor, prev_sharpe: torch.Tensor):
        weight = self.log_weight[yearmon][~mask].softmax(dim = 0)
        target_data = target_data[:, ~mask]
        seq_len = target_data.shape[0]

        if not torch.isfinite(weight).all():
            raise ValueError(f"Invalid weight at index {yearmon}")

        mu = (mean * weight).sum()
        sigma = (weight.reshape(1, -1) @ cov @ weight).sqrt()
        loss = - mu * seq_len + prev_sharpe * sigma * np.sqrt(seq_len)
        
        with torch.no_grad():
            backtest = (target_data.exp() * weight).sum(-1).log()
            sharpe = (backtest.mean(0) * seq_len) / (backtest.var() * seq_len).sqrt()
            entropy = -(weight * weight.log()).sum(-1)

        return loss, sharpe, entropy

    def train_max_sharpe_weights(self, data: pd.DataFrame, missing_mask: Dict[str, torch.Tensor], num_epoch: int = 1000):
        self.missing_mask = missing_mask

        for yearmon in (pbar := tqdm.tqdm(self.yearmons)):
            target_data = torch.tensor(data['log_tr'].loc[yearmon].values, dtype = torch.float, device = self.device)

            mean = target_data.mean(0)[~missing_mask[yearmon]]
            cov = target_data.mT.cov()[:, ~missing_mask[yearmon]][~missing_mask[yearmon], :]

            try:
                self.log_weight[yearmon].data.fill_(0)
                optimizer = SophiaG([self.log_weight[yearmon]], lr = 5e-1)
                
                sharpe = 0.0
                for epoch in range(num_epoch):
                    optimizer.zero_grad(set_to_none = True)
                    loss, sharpe, entropy = self.objective(yearmon, mean, cov, target_data, missing_mask[yearmon], sharpe)
                    loss.backward()
                    optimizer.step()
    
                pbar.set_description(f"Sharpe = {sharpe:.6f}, Entropy = {entropy:.6f}")
            except Exception as e:
                print(e)
                self.log_weight[yearmon].data.fill_(float('nan'))
                

    def get_weights(self):
        return {yearmon:torch.where(self.missing_mask[yearmon], -np.inf, self.log_weight[yearmon].data).softmax(-1).cpu() for yearmon in self.yearmons}

class MaxSortinoWeightCollection(nn.Module):
    def __init__(self, yearmons: List[str], num_item: int, device: torch.device):
        super().__init__()
        self.device = device

        self.yearmons = yearmons
        self.num_item = num_item
        self.log_weight = nn.ParameterDict(
            {yearmon:torch.zeros((self.num_item), dtype = torch.float, device = self.device)
             for yearmon in yearmons}
        ) 

    def objective(self, yearmon:str, mean: torch.Tensor, cov: torch.Tensor, target_data: torch.Tensor, mask: torch.Tensor, prev_sortino: torch.Tensor):
        weight = self.log_weight[yearmon][~mask].softmax(dim = 0)
        target_data = target_data[:, ~mask]
        seq_len = target_data.shape[0]

        if not torch.isfinite(weight).all():
            raise ValueError(f"Invalid weight at index {yearmon}")

        mu = (mean * weight).sum()
        sigma = (weight.reshape(1, -1) @ cov @ weight).sqrt()
        loss = - mu * seq_len + prev_sortino * sigma * np.sqrt(seq_len)
        
        with torch.no_grad():
            backtest = (target_data.exp() * weight).sum(-1).log()
            sortino = (backtest.mean(0) * seq_len) / (backtest.var() * seq_len).sqrt()
            entropy = -(weight * weight.log()).sum(-1)

        return loss, sortino, entropy

    def train_max_sortino_weights(self, data: pd.DataFrame, missing_mask: Dict[str, torch.Tensor], num_epoch: int = 1000):
        self.missing_mask = missing_mask

        for yearmon in (pbar := tqdm.tqdm(self.yearmons)):
            target_data = torch.tensor(data['log_tr'].loc[yearmon].values, dtype = torch.float, device = self.device)

            mean = target_data.mean(0)[~missing_mask[yearmon]]
            cov = target_data.clip(max=0).mT.cov()[:, ~missing_mask[yearmon]][~missing_mask[yearmon], :]

            try:
                self.log_weight[yearmon].data.fill_(0)
                optimizer = SophiaG([self.log_weight[yearmon]], lr = 5e-1)

                sortino = 0.0
                for epoch in range(num_epoch):
                    optimizer.zero_grad(set_to_none = True)
                    loss, sortino, entropy = self.objective(yearmon, mean, cov, target_data, missing_mask[yearmon], sortino)
                    loss.backward()
                    optimizer.step()

                pbar.set_description(f"Sortino = {sortino:.6f}, Entropy = {entropy:.6f}")
            except Exception as e:
                print(e)
                self.log_weight[yearmon].data.fill_(float('nan'))

    def get_weights(self):
        return {yearmon:torch.where(self.missing_mask[yearmon], -np.inf, self.log_weight[yearmon].data).softmax(-1).cpu() for yearmon in self.yearmons}

class MarkowitzWeightCollection(nn.Module):
    def __init__(self, yearmons: list[str], num_item: int, device: torch.device,
                 lambda_target: float = 1e3):
        super().__init__()
        self.device = device

        self.yearmons = yearmons
        self.num_item = num_item
        self.lambda_target = float(lambda_target)

        self.log_weight = nn.ParameterDict(
            {yearmon: torch.zeros((self.num_item), dtype=torch.float, device=self.device)
             for yearmon in yearmons}
        )

    def objective(self, yearmon: str,
                  mean: torch.Tensor,                 # [K_avail]
                  cov: torch.Tensor,                  # [K_avail, K_avail]
                  target_data: torch.Tensor,          # [T, K] (log returns)
                  mask: torch.Tensor,                 # [K] True = missing
                  target_return: torch.Tensor):       # scalar (per-step log-return target)
        """
        Returns:
            loss, mu, sigma, target_gap, realized_mu, realized_sigma
        """
        weight = self.log_weight[yearmon][~mask].softmax(dim = 0)
        target_data = target_data[:, ~mask]
        seq_len = target_data.shape[0]

        if not torch.isfinite(weight).all():
            raise ValueError(f"Invalid weight at index {yearmon}")

        mu = (mean * weight).sum()
        sigma2 = (weight.reshape(1, -1) @ cov @ weight).squeeze()
        sigma = sigma2.sqrt()
        target_gap = (mu - target_return) if mu < target_return else 0
        loss = sigma2 * seq_len + self.lambda_target * (target_gap ** 2) * seq_len
        
        with torch.no_grad():
            backtest = (target_data.exp() * weight).sum(-1).log()
            realized_mu = backtest.mean()
            realized_sigma = backtest.std(unbiased=False)

        return loss, mu, sigma, target_gap, realized_mu, realized_sigma

    def train_markowitz_weights(self, data: pd.DataFrame,
                               missing_mask: dict[str, torch.Tensor],
                               target_return_by_period: dict[str, float],
                               num_epoch: int = 1000):
        """
        Arguments mirror your training style:
          - data['log_tr'].loc[yearmon] -> ndarray [T, K] of per-step log returns
          - missing_mask[yearmon]       -> bool tensor [K] (True = missing asset)
          - target_return_by_period     -> dict[yearmon] -> float (per-step *log* return target)
        """
        self.missing_mask = missing_mask

        for yearmon in (pbar := tqdm.tqdm(self.yearmons)):
            target_data = torch.tensor(
                data['log_tr'].loc[yearmon].values,
                dtype=torch.float,
                device=self.device
            )
            mask = missing_mask[yearmon].to(self.device)

            # compute sample mean & cov on available assets (same pattern as your code)
            mean = target_data.mean(0)[~mask]                           # [K_avail]
            cov = target_data.mT.cov(correction=0)[:, ~mask][~mask, :]  # [K_avail, K_avail]

            try:
                # re-init logits for this period
                self.log_weight[yearmon].data.fill_(0)

                # optimizer: SophiaG if available; else Adam
                try:
                    from sophia import SophiaG
                    optimizer = SophiaG([self.log_weight[yearmon]], lr=5e-1)
                except Exception:
                    optimizer = torch.optim.Adam([self.log_weight[yearmon]], lr=5e-1)

                tgt = torch.as_tensor(target_return_by_period[yearmon],
                                      dtype=torch.float, device=self.device)

                for _ in range(num_epoch):
                    optimizer.zero_grad(set_to_none=True)
                    loss, mu, sigma, target_gap, rmu, rsigma = self.objective(
                        yearmon, mean, cov, target_data, mask, tgt
                    )
                    loss.backward()
                    optimizer.step()

                pbar.set_description(
                    f"σ={sigma.item():.3e}  μ={mu.item():+.3e}  tgt={tgt.item():+.3e}  gap={target_gap.item():+.2e}"
                )
            except Exception as e:
                print(e)
                self.log_weight[yearmon].data.fill_(float('nan'))

    def get_weights(self):
        """
        Returns a dict: {yearmon: weights over all K assets}
        Uses -inf on masked positions before softmax (exactly like your original).
        """
        return {
            yearmon: torch.where(
                self.missing_mask[yearmon].to(self.device),
                torch.tensor(float('-inf'), device=self.device),
                self.log_weight[yearmon].data
            ).softmax(-1).cpu()
            for yearmon in self.yearmons
        }