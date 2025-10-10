# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import timm
import copy
import torch
import numpy as np
import torch.nn.functional as F

from torch import nn
from models.fpn import FPN
import os


class Backbone(nn.Module):
    def __init__(
            self,
            cfg
    ):
        super(Backbone, self).__init__()

        backbone = timm.create_model(
            **cfg.prompter.backbone
        )

        self.backbone = backbone

        self.neck = FPN(
            **cfg.prompter.neck
        )

        new_dict = copy.copy(cfg.prompter.neck)
        new_dict['num_outs'] = 1
        self.neck1 = FPN(
            **new_dict
        )

    def forward(self, images):
        x = self.backbone(images)
        return list(self.neck(x)), self.neck1(x)[0]


class AnchorPoints(nn.Module):
    def __init__(self, space=16):
        super(AnchorPoints, self).__init__()
        self.space = space

    def forward(self, images):
        bs, _, h, w = images.shape
        anchors = np.stack(
            np.meshgrid(
                np.arange(np.ceil(w / self.space)),
                np.arange(np.ceil(h / self.space))),
            -1) * self.space

        origin_coord = np.array([w % self.space or self.space, h % self.space or self.space]) / 2
        anchors += origin_coord

        anchors = torch.from_numpy(anchors).float().to(images.device)
        return anchors.repeat(bs, 1, 1, 1)


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, drop=0.1):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList()

        for n, k in zip([input_dim] + h, h):
            self.layers.append(nn.Linear(n, k))
            self.layers.append(nn.ReLU(inplace=True))
            self.layers.append(nn.Dropout(drop))
        self.layers.append(nn.Linear(hidden_dim, output_dim))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
        return x


class APSeg(nn.Module):
    def __init__(
            self,
            backbone,
            dm_decoder,
            cls_query,
            num_levels,
            num_classes,
            dropout=0.1,
            space: int = 16,
            hidden_dim: int = 256,
            with_mask=False,
            feature_size = [256,64,32],
    ):
        """
            Initializes the model.
        """
        super().__init__()
        self.backbone = backbone
        self.dm_decoder = dm_decoder
        self.get_aps = AnchorPoints(space)
        self.num_levels = num_levels
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.with_mask = with_mask
        self.strides = [2 ** (i + 2) for i in range(self.num_levels)]

        self.deform_layer = MLP(hidden_dim, hidden_dim, 2, 2, drop=dropout)

        self.reg_head = MLP(hidden_dim, hidden_dim, 2, 2, drop=dropout)
        self.cls_head = MLP(hidden_dim, hidden_dim, 2, num_classes + 1, drop=dropout)

        self.conv = nn.Conv2d(hidden_dim * num_levels, hidden_dim, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim * num_levels, hidden_dim, kernel_size=3, padding=1)

        self.mask_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SyncBatchNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, kernel_size=1, padding=1)
        )
                
        self.cls_query = nn.Parameter(cls_query)
        self.t2i_attn = CrossAttentionModule( num_classes, 512, 256, self.cls_query)
        
        

    def forward(self,
                images,args):

        (feats, feats1), proposals = self.backbone(images), self.get_aps(images)

        
        cls_feats = []
        cls_feats.append(self.t2i_attn(feats[0])) 
        cls_feats.append(self.t2i_attn(feats[1])) 
        cls_feats.append(self.t2i_attn(feats[2]))

        
        feat_sizes = [torch.tensor(feat.shape[:1:-1], dtype=torch.float, device=proposals.device) for feat in feats]


        grid = (2.0 * proposals / self.strides[0] / feat_sizes[0] - 1.0)
        roi_features = F.grid_sample(feats[0], grid, mode='bilinear', align_corners=True)

        
        # DG-POM
        density_features_list = self.dm_decoder(feats[0]) 
        density_features =  F.grid_sample(density_features_list[0], grid, mode='bilinear', align_corners=True)
        
        deltas2deform = self.deform_layer(density_features.permute(0, 2, 3, 1))
        deformed_proposals = proposals + deltas2deform

        
        roi_features = []
        
        
        for i in range(self.num_levels):
            grid = (2.0 * deformed_proposals / self.strides[i] / feat_sizes[i] - 1.0)
            roi_features.append(F.grid_sample(feats[i], grid, mode='bilinear', align_corners=True))
        roi_features = torch.cat(roi_features, 1)

        
        roi_features = self.conv(roi_features).permute(0, 2, 3, 1)
        deltas2refine = self.reg_head(roi_features)
        pred_coords = deformed_proposals + deltas2refine

        # CK-SIM
        cls_logits = []
        roi_features = []
        for i in range(self.num_classes):
            roi_features = []
            for j in range(self.num_levels):
                grid = (2.0 * deformed_proposals / self.strides[j] / feat_sizes[j] - 1.0)
                roi_features.append(F.grid_sample(cls_feats[j][i], grid, mode='bilinear', align_corners=True))
            roi_features = torch.cat(roi_features, 1)
            roi_features = self.conv2(roi_features).permute(0, 2, 3, 1)
            cls_logits.append(self.cls_head(roi_features))
  
        pred_logits = torch.mean(torch.stack(cls_logits), dim=0)
            

        output = {
            'pred_coords': pred_coords.flatten(1, 2),
            'pred_logits': pred_logits.flatten(1, 2),
            'pred_masks': F.interpolate(
                self.mask_head(feats1), size=images.shape[2:], mode='bilinear', align_corners=True)
        }

        return output,density_features_list


def build_model(cfg):
    backbone = Backbone(cfg)
    dm_decoder = dm_decoder2()
    
    # ###clip
    # query_init = torch.load(cfg.data.knowledge_path, map_location='cpu')  # (num_classes, 1, 768)
    # query = nn.Parameter(query_init).squeeze(1)  # 让它成为一个可训练的 PyTorch Parameter

    # ###plip
    query_init = torch.load(cfg.data.knowledge_path, map_location='cpu')  # (num_classes,  512)
    query_init = torch.tensor(query_init)  # ✅ 转换为 Tensor
    query = nn.Parameter(query_init)

    # ### one
    # query = nn.Parameter(torch.ones(4, 768))

    model = APSeg(
        backbone,
        dm_decoder,
        query,
        num_levels=cfg.prompter.neck.num_outs,
        num_classes=cfg.data.num_classes,
        dropout=cfg.prompter.dropout,
        space=cfg.prompter.space,
        hidden_dim=cfg.prompter.hidden_dim,
        feature_size = cfg.data.size,
        
    )

    return model

class CrossAttentionModule(nn.Module):
    def __init__(self, num_classes, text_dim, image_channels, query):
        super().__init__()

        self.cls_query = nn.Parameter(query)
        self.text_to_query = nn.Linear(text_dim, image_channels)  
        self.attn_layer = nn.MultiheadAttention(embed_dim=image_channels, num_heads=8, batch_first=True)

    def forward(self, image_feature):
        """
        Args:
        - image_feature (torch.Tensor): (batch, image_channels, height, width)

        Returns:
        - updated_image_feature (torch.Tensor): (batch, num_classes, image_channels, height, width)
        """
        batch_size, image_channels, height, width = image_feature.size()
        num_classes, text_dim = self.cls_query.size()

        text_mapped = self.text_to_query(self.cls_query) 


        image_flat = image_feature.view(batch_size, image_channels, -1).permute(0, 2, 1)
        text_mapped = text_mapped.unsqueeze(0).expand(batch_size, -1, -1)  
        attn_output, _ = self.attn_layer(text_mapped, image_flat, image_flat)  

        attn_weights = attn_output.unsqueeze(-1)  
        image_flat = image_flat.permute(0, 2, 1)  
        weighted_image = (image_flat.unsqueeze(1) * attn_weights)  

        updated_image_feature = weighted_image.view(batch_size, num_classes,image_channels, height, width) 

        return updated_image_feature.permute(1, 0, 2, 3, 4)


    
class dm_decoder2(nn.Module):
    def __init__(self, dim_feedforward=256, hidden_dim=256, hidden_dim2=256):
        super(dm_decoder2, self).__init__()
        self.reg_layer = nn.Sequential(
            nn.Conv2d(dim_feedforward, hidden_dim, kernel_size=3, padding=1),  
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.density_layer = nn.Conv2d(hidden_dim2, 1, 1) 

        self.reg_layer2 = nn.Sequential(
            nn.Conv2d(hidden_dim2, hidden_dim2, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim2, hidden_dim, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):  
        x = self.reg_layer(x) 
        x2 = x.clone()
        mu = self.density_layer(x)  
        mu2 = F.relu(mu)

        B, C, H, W = mu2.size()
        mu2_sum = mu2.view([B,-1]).sum(1).unsqueeze(1).unsqueeze(2).unsqueeze(3)
        mu2_normed = mu2 / (mu2_sum + 1e-6)

        return [self.reg_layer2(x2), mu2, mu2_normed]