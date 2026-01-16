import torch
import torch.nn as nn
try:
    import spconv.pytorch as spconv  # spconv v2 path
except Exception:
    import spconv

# class MixStyle(nn.Module):
#     def __init__(self, p=0.5, alpha=0.1):
#         super().__init__()
#         self.p = p
#         self.alpha = alpha

#     def forward(self, x):
#         if not self.training or torch.rand(1) > self.p:
#             return x
        
#         B, C, H, W = x.size()

#         # 1. Compute μ, σ
#         mu = x.mean(dim=[2, 3], keepdim=True)
#         var = x.var(dim=[2, 3], keepdim=True)
#         sigma = torch.sqrt(var + 1e-6)

#         # 2. Shuffle batch as f'
#         idx = torch.randperm(B)
#         mu2, sigma2 = mu[idx], sigma[idx]

#         # 3. Sample λ
#         lam = torch.distributions.Beta(self.alpha, self.alpha).sample([B,1,1,1]).to(x.device)

#         # 4. Mix stats
#         mu_mix = lam * mu + (1 - lam) * mu2
#         sigma_mix = lam * sigma + (1 - lam) * sigma2

#         # 5. Apply mixed style
#         x_norm = (x - mu) / sigma
#         return x_norm * sigma_mix + mu_mix

class SparseMixStyle(nn.Module):
    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps

    def forward(self, ret: spconv.SparseConvTensor):
        if (not self.training) or (torch.rand(1) > self.p):
            return ret

        feats = ret.features          # [N, C]
        indices = ret.indices         # [N, 4]
        batch_ids = indices[:, 0]     # [N]

        B = batch_ids.max().item() + 1
        C = feats.size(1)

        # Collect per-batch stats
        mu_list = []
        sigma_list = []
        for b in range(B):
            xb = feats[batch_ids == b]     # [Nb, C]
            if xb.size(0) == 0:
                mu = torch.zeros(C, device=feats.device)
                sigma = torch.ones(C, device=feats.device)
            else:
                mu = xb.mean(dim=0)
                sigma = xb.std(dim=0) + self.eps
            mu_list.append(mu)
            sigma_list.append(sigma)

        mu = torch.stack(mu_list)        # [B, C]
        sigma = torch.stack(sigma_list)  # [B, C]

        # Shuffle batch
        perm = torch.randperm(B)
        mu2 = mu[perm]
        sigma2 = sigma[perm]

        # Sample λ
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample([B, 1]).to(feats.device)

        # Mix
        mu_mix = lam * mu + (1 - lam) * mu2
        sigma_mix = lam * sigma + (1 - lam) * sigma2

        # Apply MixStyle to each voxel feature
        feats_norm = []
        for b in range(B):
            mask = (batch_ids == b)
            xb = feats[mask]
            xb = (xb - mu[b]) / sigma[b] * sigma_mix[b] + mu_mix[b]
            feats_norm.append((mask, xb))

        # Assemble new feature tensor
        new_feats = feats.clone()
        for mask, xb in feats_norm:
            new_feats[mask] = xb

        # Return new SparseConvTensor
        return ret.replace_feature(new_feats)

