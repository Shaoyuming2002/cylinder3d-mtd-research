# # -*- coding:utf-8 -*-
# # author: Xinge
# # @file: segmentator_3d_asymm_spconv.py

# import numpy as np
# try:
#     import spconv.pytorch as spconv  # spconv v2 path
# except Exception:
#     import spconv  # fallback for very old v1 installs

# import torch
# from torch import nn


# def conv3x3(in_planes, out_planes, stride=1, indice_key=None):
#     return spconv.SubMConv3d(in_planes, out_planes, kernel_size=3, stride=stride,
#                              padding=1, bias=False, indice_key=indice_key)


# def conv1x3(in_planes, out_planes, stride=1, indice_key=None):
#     return spconv.SubMConv3d(in_planes, out_planes, kernel_size=(1, 3, 3), stride=stride,
#                              padding=(0, 1, 1), bias=False, indice_key=indice_key)


# def conv1x1x3(in_planes, out_planes, stride=1, indice_key=None):
#     return spconv.SubMConv3d(in_planes, out_planes, kernel_size=(1, 1, 3), stride=stride,
#                              padding=(0, 0, 1), bias=False, indice_key=indice_key)


# def conv1x3x1(in_planes, out_planes, stride=1, indice_key=None):
#     return spconv.SubMConv3d(in_planes, out_planes, kernel_size=(1, 3, 1), stride=stride,
#                              padding=(0, 1, 0), bias=False, indice_key=indice_key)


# def conv3x1x1(in_planes, out_planes, stride=1, indice_key=None):
#     return spconv.SubMConv3d(in_planes, out_planes, kernel_size=(3, 1, 1), stride=stride,
#                              padding=(1, 0, 0), bias=False, indice_key=indice_key)


# def conv3x1(in_planes, out_planes, stride=1, indice_key=None):
#     return spconv.SubMConv3d(in_planes, out_planes, kernel_size=(3, 1, 3), stride=stride,
#                              padding=(1, 0, 1), bias=False, indice_key=indice_key)


# def conv1x1(in_planes, out_planes, stride=1, indice_key=None):
#     return spconv.SubMConv3d(in_planes, out_planes, kernel_size=1, stride=stride,
#                              padding=1, bias=False, indice_key=indice_key)


# class ResContextBlock(nn.Module):
#     def __init__(self, in_filters, out_filters, kernel_size=(3, 3, 3), stride=1, indice_key=None):
#         super(ResContextBlock, self).__init__()
#         self.conv1 = conv1x3(in_filters, out_filters, indice_key=indice_key + "bef")
#         self.bn0 = nn.BatchNorm1d(out_filters)
#         self.act1 = nn.LeakyReLU()

#         self.conv1_2 = conv3x1(out_filters, out_filters, indice_key=indice_key + "bef")
#         self.bn0_2 = nn.BatchNorm1d(out_filters)
#         self.act1_2 = nn.LeakyReLU()

#         self.conv2 = conv3x1(in_filters, out_filters, indice_key=indice_key + "bef")
#         self.act2 = nn.LeakyReLU()
#         self.bn1 = nn.BatchNorm1d(out_filters)

#         self.conv3 = conv1x3(out_filters, out_filters, indice_key=indice_key + "bef")
#         self.act3 = nn.LeakyReLU()
#         self.bn2 = nn.BatchNorm1d(out_filters)

#         self.weight_initialization()

#     def weight_initialization(self):
#         for m in self.modules():
#             if isinstance(m, nn.BatchNorm1d):
#                 nn.init.constant_(m.weight, 1)
#                 nn.init.constant_(m.bias, 0)

#     def forward(self, x):
#         shortcut = self.conv1(x)
#         shortcut.features = self.act1(shortcut.features)
#         shortcut.features = self.bn0(shortcut.features)

#         shortcut = self.conv1_2(shortcut)
#         shortcut.features = self.act1_2(shortcut.features)
#         shortcut.features = self.bn0_2(shortcut.features)

#         resA = self.conv2(x)
#         resA.features = self.act2(resA.features)
#         resA.features = self.bn1(resA.features)

#         resA = self.conv3(resA)
#         resA.features = self.act3(resA.features)
#         resA.features = self.bn2(resA.features)
#         resA.features = resA.features + shortcut.features

#         return resA


# class ResBlock(nn.Module):
#     def __init__(self, in_filters, out_filters, dropout_rate, kernel_size=(3, 3, 3), stride=1,
#                  pooling=True, drop_out=True, height_pooling=False, indice_key=None):
#         super(ResBlock, self).__init__()
#         self.pooling = pooling
#         self.drop_out = drop_out

#         self.conv1 = conv3x1(in_filters, out_filters, indice_key=indice_key + "bef")
#         self.act1 = nn.LeakyReLU()
#         self.bn0 = nn.BatchNorm1d(out_filters)

#         self.conv1_2 = conv1x3(out_filters, out_filters, indice_key=indice_key + "bef")
#         self.act1_2 = nn.LeakyReLU()
#         self.bn0_2 = nn.BatchNorm1d(out_filters)

#         self.conv2 = conv1x3(in_filters, out_filters, indice_key=indice_key + "bef")
#         self.act2 = nn.LeakyReLU()
#         self.bn1 = nn.BatchNorm1d(out_filters)

#         self.conv3 = conv3x1(out_filters, out_filters, indice_key=indice_key + "bef")
#         self.act3 = nn.LeakyReLU()
#         self.bn2 = nn.BatchNorm1d(out_filters)

#         if pooling:
#             if height_pooling:
#                 self.pool = spconv.SparseConv3d(out_filters, out_filters, kernel_size=3, stride=2,
#                                                 padding=1, indice_key=indice_key, bias=False)
#             else:
#                 self.pool = spconv.SparseConv3d(out_filters, out_filters, kernel_size=3, stride=(2, 2, 1),
#                                                 padding=1, indice_key=indice_key, bias=False)
#         self.weight_initialization()

#     def weight_initialization(self):
#         for m in self.modules():
#             if isinstance(m, nn.BatchNorm1d):
#                 nn.init.constant_(m.weight, 1)
#                 nn.init.constant_(m.bias, 0)

#     def forward(self, x):
#         shortcut = self.conv1(x)
#         shortcut.features = self.act1(shortcut.features)
#         shortcut.features = self.bn0(shortcut.features)

#         shortcut = self.conv1_2(shortcut)
#         shortcut.features = self.act1_2(shortcut.features)
#         shortcut.features = self.bn0_2(shortcut.features)

#         resA = self.conv2(x)
#         resA.features = self.act2(resA.features)
#         resA.features = self.bn1(resA.features)

#         resA = self.conv3(resA)
#         resA.features = self.act3(resA.features)
#         resA.features = self.bn2(resA.features)

#         resA.features = resA.features + shortcut.features

#         if self.pooling:
#             resB = self.pool(resA)
#             return resB, resA
#         else:
#             return resA


# class UpBlock(nn.Module):
#     def __init__(self, in_filters, out_filters, kernel_size=(3, 3, 3), indice_key=None, up_key=None):
#         super(UpBlock, self).__init__()
#         # self.drop_out = drop_out
#         self.trans_dilao = conv3x3(in_filters, out_filters, indice_key=indice_key + "new_up")
#         self.trans_act = nn.LeakyReLU()
#         self.trans_bn = nn.BatchNorm1d(out_filters)

#         self.conv1 = conv1x3(out_filters, out_filters, indice_key=indice_key)
#         self.act1 = nn.LeakyReLU()
#         self.bn1 = nn.BatchNorm1d(out_filters)

#         self.conv2 = conv3x1(out_filters, out_filters, indice_key=indice_key)
#         self.act2 = nn.LeakyReLU()
#         self.bn2 = nn.BatchNorm1d(out_filters)

#         self.conv3 = conv3x3(out_filters, out_filters, indice_key=indice_key)
#         self.act3 = nn.LeakyReLU()
#         self.bn3 = nn.BatchNorm1d(out_filters)
#         # self.dropout3 = nn.Dropout3d(p=dropout_rate)

#         self.up_subm = spconv.SparseInverseConv3d(out_filters, out_filters, kernel_size=3, indice_key=up_key,
#                                                   bias=False)

#         self.weight_initialization()

#     def weight_initialization(self):
#         for m in self.modules():
#             if isinstance(m, nn.BatchNorm1d):
#                 nn.init.constant_(m.weight, 1)
#                 nn.init.constant_(m.bias, 0)

#     def forward(self, x, skip):
#         upA = self.trans_dilao(x)
#         upA.features = self.trans_act(upA.features)
#         upA.features = self.trans_bn(upA.features)

#         ## upsample
#         upA = self.up_subm(upA)

#         upA.features = upA.features + skip.features

#         upE = self.conv1(upA)
#         upE.features = self.act1(upE.features)
#         upE.features = self.bn1(upE.features)

#         upE = self.conv2(upE)
#         upE.features = self.act2(upE.features)
#         upE.features = self.bn2(upE.features)

#         upE = self.conv3(upE)
#         upE.features = self.act3(upE.features)
#         upE.features = self.bn3(upE.features)

#         return upE


# class ReconBlock(nn.Module):
#     def __init__(self, in_filters, out_filters, kernel_size=(3, 3, 3), stride=1, indice_key=None):
#         super(ReconBlock, self).__init__()
#         self.conv1 = conv3x1x1(in_filters, out_filters, indice_key=indice_key + "bef")
#         self.bn0 = nn.BatchNorm1d(out_filters)
#         self.act1 = nn.Sigmoid()

#         self.conv1_2 = conv1x3x1(in_filters, out_filters, indice_key=indice_key + "bef")
#         self.bn0_2 = nn.BatchNorm1d(out_filters)
#         self.act1_2 = nn.Sigmoid()

#         self.conv1_3 = conv1x1x3(in_filters, out_filters, indice_key=indice_key + "bef")
#         self.bn0_3 = nn.BatchNorm1d(out_filters)
#         self.act1_3 = nn.Sigmoid()

#     def forward(self, x):
#         shortcut = self.conv1(x)
#         shortcut.features = self.bn0(shortcut.features)
#         shortcut.features = self.act1(shortcut.features)

#         shortcut2 = self.conv1_2(x)
#         shortcut2.features = self.bn0_2(shortcut2.features)
#         shortcut2.features = self.act1_2(shortcut2.features)

#         shortcut3 = self.conv1_3(x)
#         shortcut3.features = self.bn0_3(shortcut3.features)
#         shortcut3.features = self.act1_3(shortcut3.features)
#         shortcut.features = shortcut.features + shortcut2.features + shortcut3.features

#         shortcut.features = shortcut.features * x.features

#         return shortcut


# class Asymm_3d_spconv(nn.Module):
#     def __init__(self,
#                  output_shape,
#                  use_norm=True,
#                  num_input_features=128,
#                  nclasses=20, n_height=32, strict=False, init_size=16):
#         super(Asymm_3d_spconv, self).__init__()
#         self.nclasses = nclasses
#         self.nheight = n_height
#         self.strict = False

#         sparse_shape = np.array(output_shape)
#         # sparse_shape[0] = 11
#         print(sparse_shape)
#         self.sparse_shape = sparse_shape

#         self.downCntx = ResContextBlock(num_input_features, init_size, indice_key="pre")
#         self.resBlock2 = ResBlock(init_size, 2 * init_size, 0.2, height_pooling=True, indice_key="down2")
#         self.resBlock3 = ResBlock(2 * init_size, 4 * init_size, 0.2, height_pooling=True, indice_key="down3")
#         self.resBlock4 = ResBlock(4 * init_size, 8 * init_size, 0.2, pooling=True, height_pooling=False,
#                                   indice_key="down4")
#         self.resBlock5 = ResBlock(8 * init_size, 16 * init_size, 0.2, pooling=True, height_pooling=False,
#                                   indice_key="down5")

#         self.upBlock0 = UpBlock(16 * init_size, 16 * init_size, indice_key="up0", up_key="down5")
#         self.upBlock1 = UpBlock(16 * init_size, 8 * init_size, indice_key="up1", up_key="down4")
#         self.upBlock2 = UpBlock(8 * init_size, 4 * init_size, indice_key="up2", up_key="down3")
#         self.upBlock3 = UpBlock(4 * init_size, 2 * init_size, indice_key="up3", up_key="down2")

#         self.ReconNet = ReconBlock(2 * init_size, 2 * init_size, indice_key="recon")

#         self.logits = spconv.SubMConv3d(4 * init_size, nclasses, indice_key="logit", kernel_size=3, stride=1, padding=1,
#                                         bias=True)

#     def forward(self, voxel_features, coors, batch_size):
#         # x = x.contiguous()
#         coors = coors.int()
#         # import pdb
#         # pdb.set_trace()
#         ret = spconv.SparseConvTensor(voxel_features, coors, self.sparse_shape,
#                                       batch_size)
#         ret = self.downCntx(ret)
#         down1c, down1b = self.resBlock2(ret)
#         down2c, down2b = self.resBlock3(down1c)
#         down3c, down3b = self.resBlock4(down2c)
#         down4c, down4b = self.resBlock5(down3c)

#         up4e = self.upBlock0(down4c, down4b)
#         up3e = self.upBlock1(up4e, down3b)
#         up2e = self.upBlock2(up3e, down2b)
#         up1e = self.upBlock3(up2e, down1b)

#         up0e = self.ReconNet(up1e)

#         up0e.features = torch.cat((up0e.features, up1e.features), 1)

#         logits = self.logits(up0e)
#         y = logits.dense()
#         return y
# -*- coding:utf-8 -*-
# author: Xinge
# @file: segmentator_3d_asymm_spconv.py

# -*- coding:utf-8 -*-
# author: Xinge
# @file: segmentator_3d_asymm_spconv.py

import numpy as np
try:
    import spconv.pytorch as spconv  # spconv v2 path
except Exception:
    import spconv  # fallback for very old v1 installs

import torch
from torch import nn


class MixStyle(nn.Module):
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
            xb = feats[batch_ids == b]
            
            if xb.size(0) == 0:
                mu = torch.zeros(C, device=feats.device)
                sigma = torch.ones(C, device=feats.device)
            else:
                mu = xb.mean(dim=0)
             
                sigma = xb.std(dim=0) + self.eps
            mu_list.append(mu)
            sigma_list.append(sigma)

        mu = torch.stack(mu_list)  
       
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


def conv3x3(in_planes, out_planes, stride=1, indice_key=None):
    return spconv.SubMConv3d(in_planes, out_planes, kernel_size=3, stride=stride,
                             padding=1, bias=False, indice_key=indice_key)


def conv1x3(in_planes, out_planes, stride=1, indice_key=None):
    return spconv.SubMConv3d(in_planes, out_planes, kernel_size=(1, 3, 3), stride=stride,
                             padding=(0, 1, 1), bias=False, indice_key=indice_key)


def conv1x1x3(in_planes, out_planes, stride=1, indice_key=None):
    return spconv.SubMConv3d(in_planes, out_planes, kernel_size=(1, 1, 3), stride=stride,
                             padding=(0, 0, 1), bias=False, indice_key=indice_key)


def conv1x3x1(in_planes, out_planes, stride=1, indice_key=None):
    return spconv.SubMConv3d(in_planes, out_planes, kernel_size=(1, 3, 1), stride=stride,
                             padding=(0, 1, 0), bias=False, indice_key=indice_key)


def conv3x1x1(in_planes, out_planes, stride=1, indice_key=None):
    return spconv.SubMConv3d(in_planes, out_planes, kernel_size=(3, 1, 1), stride=stride,
                             padding=(1, 0, 0), bias=False, indice_key=indice_key)


def conv3x1(in_planes, out_planes, stride=1, indice_key=None):
    return spconv.SubMConv3d(in_planes, out_planes, kernel_size=(3, 1, 3), stride=stride,
                             padding=(1, 0, 1), bias=False, indice_key=indice_key)


def conv1x1(in_planes, out_planes, stride=1, indice_key=None):
    # NOTE: 原始代码这里 padding=1（即便 k=1），保持不变以兼容原网络
    return spconv.SubMConv3d(in_planes, out_planes, kernel_size=1, stride=stride,
                             padding=1, bias=False, indice_key=indice_key)


# -------------------------------------------------------------------------
# Residual Context Block
# -------------------------------------------------------------------------
class ResContextBlock(nn.Module):
    def __init__(self, in_filters, out_filters, kernel_size=(3, 3, 3), stride=1, indice_key=None):
        super(ResContextBlock, self).__init__()
        # 为不同 kernel 赋予不同的 indice_key，避免 spconv 冲突
        self.conv1 = conv1x3(in_filters, out_filters, indice_key=(indice_key + "bef_k13"))
        self.bn0 = nn.BatchNorm1d(out_filters)
        self.act1 = nn.LeakyReLU()

        self.conv1_2 = conv3x1(out_filters, out_filters, indice_key=(indice_key + "bef_k31"))
        self.bn0_2 = nn.BatchNorm1d(out_filters)
        self.act1_2 = nn.LeakyReLU()

        self.conv2 = conv3x1(in_filters, out_filters, indice_key=(indice_key + "bef2_k31"))
        self.act2 = nn.LeakyReLU()
        self.bn1 = nn.BatchNorm1d(out_filters)

        self.conv3 = conv1x3(out_filters, out_filters, indice_key=(indice_key + "bef2_k13"))
        self.act3 = nn.LeakyReLU()
        self.bn2 = nn.BatchNorm1d(out_filters)

        

        self.weight_initialization()

    def weight_initialization(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        shortcut = self.conv1(x)
        shortcut = shortcut.replace_feature(self.bn0(self.act1(shortcut.features)))
        shortcut = self.conv1_2(shortcut)
        shortcut = shortcut.replace_feature(self.bn0_2(self.act1_2(shortcut.features)))

        resA = self.conv2(x)
        resA = resA.replace_feature(self.bn1(self.act2(resA.features)))
        resA = self.conv3(resA)
        resA = resA.replace_feature(self.bn2(self.act3(resA.features)))

        resA = resA.replace_feature(resA.features + shortcut.features)
        return resA


# -------------------------------------------------------------------------
# Residual Downsampling Block
# -------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, in_filters, out_filters, dropout_rate, kernel_size=(3, 3, 3), stride=1,
                 pooling=True, drop_out=True, height_pooling=False, indice_key=None):
        super(ResBlock, self).__init__()
        self.pooling = pooling
        self.drop_out = drop_out

        # 同样为不同 kernel 分配不同 indice_key
        self.conv1 = conv3x1(in_filters, out_filters, indice_key=(indice_key + "bef_k31"))
        self.act1 = nn.LeakyReLU()
        self.bn0 = nn.BatchNorm1d(out_filters)

        self.conv1_2 = conv1x3(out_filters, out_filters, indice_key=(indice_key + "bef_k13"))
        self.act1_2 = nn.LeakyReLU()
        self.bn0_2 = nn.BatchNorm1d(out_filters)

        self.conv2 = conv1x3(in_filters, out_filters, indice_key=(indice_key + "bef2_k13"))
        self.act2 = nn.LeakyReLU()
        self.bn1 = nn.BatchNorm1d(out_filters)

        self.conv3 = conv3x1(out_filters, out_filters, indice_key=(indice_key + "bef2_k31"))
        self.act3 = nn.LeakyReLU()
        self.bn2 = nn.BatchNorm1d(out_filters)

        if pooling:
            if height_pooling:
                self.pool = spconv.SparseConv3d(out_filters, out_filters, kernel_size=3, stride=2,
                                                padding=1, indice_key=indice_key, bias=False)
            else:
                self.pool = spconv.SparseConv3d(out_filters, out_filters, kernel_size=3, stride=(2, 2, 1),
                                                padding=1, indice_key=indice_key, bias=False)
        self.weight_initialization()

    def weight_initialization(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        shortcut = self.conv1(x)
        shortcut = shortcut.replace_feature(self.bn0(self.act1(shortcut.features)))
        shortcut = self.conv1_2(shortcut)
        shortcut = shortcut.replace_feature(self.bn0_2(self.act1_2(shortcut.features)))

        resA = self.conv2(x)
        resA = resA.replace_feature(self.bn1(self.act2(resA.features)))
        resA = self.conv3(resA)
        resA = resA.replace_feature(self.bn2(self.act3(resA.features)))

        resA = resA.replace_feature(resA.features + shortcut.features)

        if self.pooling:
            resB = self.pool(resA)
            return resB, resA
        else:
            return resA


# -------------------------------------------------------------------------
# Upsampling Block
# -------------------------------------------------------------------------
class UpBlock(nn.Module):
    def __init__(self, in_filters, out_filters, kernel_size=(3, 3, 3), indice_key=None, up_key=None):
        super(UpBlock, self).__init__()
        self.trans_dilao = conv3x3(in_filters, out_filters, indice_key=(indice_key + "_trans3x3"))
        self.trans_act = nn.LeakyReLU()
        self.trans_bn = nn.BatchNorm1d(out_filters)

        # 三个不同 kernel，给三个不同 key
        self.conv1 = conv1x3(out_filters, out_filters, indice_key=(indice_key + "_k13"))
        self.act1 = nn.LeakyReLU()
        self.bn1 = nn.BatchNorm1d(out_filters)

        self.conv2 = conv3x1(out_filters, out_filters, indice_key=(indice_key + "_k31"))
        self.act2 = nn.LeakyReLU()
        self.bn2 = nn.BatchNorm1d(out_filters)

        self.conv3 = conv3x3(out_filters, out_filters, indice_key=(indice_key + "_k33"))
        self.act3 = nn.LeakyReLU()
        self.bn3 = nn.BatchNorm1d(out_filters)

        self.up_subm = spconv.SparseInverseConv3d(out_filters, out_filters, kernel_size=3, indice_key=up_key,
                                                  bias=False)
        self.weight_initialization()

    def weight_initialization(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, skip):
        upA = self.trans_dilao(x)
        upA = upA.replace_feature(self.trans_bn(self.trans_act(upA.features)))

        upA = self.up_subm(upA)
        upA = upA.replace_feature(upA.features + skip.features)

        upE = self.conv1(upA)
        upE = upE.replace_feature(self.bn1(self.act1(upE.features)))
        upE = self.conv2(upE)
        upE = upE.replace_feature(self.bn2(self.act2(upE.features)))
        upE = self.conv3(upE)
        upE = upE.replace_feature(self.bn3(self.act3(upE.features)))
        return upE


# -------------------------------------------------------------------------
# Reconstruction Block
# -------------------------------------------------------------------------
class ReconBlock(nn.Module):
    def __init__(self, in_filters, out_filters, kernel_size=(3, 3, 3), stride=1, indice_key=None):
        super(ReconBlock, self).__init__()
        # 三个不同 kernel，三个不同 key
        self.conv1 = conv3x1x1(in_filters, out_filters, indice_key=(indice_key + "_k311"))
        self.bn0 = nn.BatchNorm1d(out_filters)
        self.act1 = nn.Sigmoid()

        self.conv1_2 = conv1x3x1(in_filters, out_filters, indice_key=(indice_key + "_k131"))
        self.bn0_2 = nn.BatchNorm1d(out_filters)
        self.act1_2 = nn.Sigmoid()

        self.conv1_3 = conv1x1x3(in_filters, out_filters, indice_key=(indice_key + "_k113"))
        self.bn0_3 = nn.BatchNorm1d(out_filters)
        self.act1_3 = nn.Sigmoid()

    def forward(self, x):
        shortcut = self.conv1(x)
        shortcut = shortcut.replace_feature(self.act1(self.bn0(shortcut.features)))

        shortcut2 = self.conv1_2(x)
        shortcut2 = shortcut2.replace_feature(self.act1_2(self.bn0_2(shortcut2.features)))

        shortcut3 = self.conv1_3(x)
        shortcut3 = shortcut3.replace_feature(self.act1_3(self.bn0_3(shortcut3.features)))

        merged = shortcut.replace_feature(
            shortcut.features + shortcut2.features + shortcut3.features
        )
        merged = merged.replace_feature(merged.features * x.features)
        return merged


# -------------------------------------------------------------------------
# Asymmetric 3D SparseConv Network
# -------------------------------------------------------------------------
class Asymm_3d_spconv(nn.Module):
    """
    Docstring for Asymm_3d_spconv
    input: voxel_features: [N, C], coors: [N, 4], sparse_shape: [480, 360, 32], batch_size: int
    """
    def __init__(self,
                 output_shape,
                 use_norm=True,
                 num_input_features=128,
                 nclasses=20, n_height=32, strict=False, init_size=16):
        super(Asymm_3d_spconv, self).__init__()
        self.nclasses = nclasses
        self.nheight = n_height
        self.strict = False

        sparse_shape = np.array(output_shape)
        print(sparse_shape)
        self.sparse_shape = sparse_shape

        self.mix1 = MixStyle(p=0.75, alpha=0.1)
        self.mix2 = MixStyle(p=0.75, alpha=0.1)
        self.mix3 = MixStyle(p=0.75, alpha=0.1)
        self.mix4 = MixStyle(p=0.75, alpha=0.1)

        self.downCntx = ResContextBlock(num_input_features, init_size, indice_key="pre")
        self.resBlock2 = ResBlock(init_size, 2 * init_size, 0.2, height_pooling=True, indice_key="down2")
        self.resBlock3 = ResBlock(2 * init_size, 4 * init_size, 0.2, height_pooling=True, indice_key="down3")
        self.resBlock4 = ResBlock(4 * init_size, 8 * init_size, 0.2, pooling=True, height_pooling=False,
                                  indice_key="down4")
        self.resBlock5 = ResBlock(8 * init_size, 16 * init_size, 0.2, pooling=True, height_pooling=False,
                                  indice_key="down5")

        self.upBlock0 = UpBlock(16 * init_size, 16 * init_size, indice_key="up0", up_key="down5")
        self.upBlock1 = UpBlock(16 * init_size, 8 * init_size, indice_key="up1", up_key="down4")
        self.upBlock2 = UpBlock(8 * init_size, 4 * init_size, indice_key="up2", up_key="down3")
        self.upBlock3 = UpBlock(4 * init_size, 2 * init_size, indice_key="up3", up_key="down2")

        self.ReconNet = ReconBlock(2 * init_size, 2 * init_size, indice_key="recon")

        self.logits = spconv.SubMConv3d(4 * init_size, nclasses, indice_key="logit",
                                        kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, voxel_features, coors, batch_size):
        coors = coors.int()
        ret = spconv.SparseConvTensor(voxel_features, coors, self.sparse_shape, batch_size)

        ret = self.mix1(ret)

        ret = self.downCntx(ret)
        ret = self.mix2(ret)    
        down1c, down1b = self.resBlock2(ret)
        down1c = self.mix3(down1c)
        down2c, down2b = self.resBlock3(down1c)
        down2c = self.mix4(down2c)
        down3c, down3b = self.resBlock4(down2c)
        down4c, down4b = self.resBlock5(down3c)

        up4e = self.upBlock0(down4c, down4b)
        up3e = self.upBlock1(up4e, down3b)
        up2e = self.upBlock2(up3e, down2b)
        up1e = self.upBlock3(up2e, down1b)

        up0e = self.ReconNet(up1e)
        up0e = up0e.replace_feature(torch.cat((up0e.features, up1e.features), 1))

        logits = self.logits(up0e)
        y = logits.dense()
        return y
