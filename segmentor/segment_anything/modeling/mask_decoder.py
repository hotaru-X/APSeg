# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import os
from torch import nn
from torch.nn import functional as F

from typing import List, Tuple, Type

from .common import LayerNorm2d


class MaskDecoder(nn.Module):
    def __init__(
            self,
            *,
            num_classes: int,
            transformer_dim: int,
            transformer: nn.Module,
            num_multimask_outputs: int = 3,
            activation: Type[nn.Module] = nn.GELU,
            iou_head_depth: int = 3,
            iou_head_hidden_dim: int = 256,
    ) -> None:
        """
        Predicts masks given an image and prompt embeddings, using a
        transformer architecture.

        Arguments:
          transformer_dim (int): the channel dimension of the transformer
          transformer (nn.Module): the transformer used to predict masks
          num_multimask_outputs (int): the number of masks to predict
            when disambiguating masks
          activation (nn.Module): the type of activation to use when
            upscaling masks
          iou_head_depth (int): the depth of the MLP used to predict
            mask quality
          iou_head_hidden_dim (int): the hidden dimension of the MLP
            used to predict mask quality
        """
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer

        self.num_multimask_outputs = num_multimask_outputs

        self.iou_token = nn.Embedding(1, transformer_dim)
        self.num_mask_tokens = num_multimask_outputs + 1
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)

        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 4),
            activation(),
            nn.ConvTranspose2d(transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2),
            activation(),
        )
        self.output_hypernetworks_mlps = nn.ModuleList(
            [
                MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
                for i in range(self.num_mask_tokens)
            ]
        )

        self.iou_prediction_head = MLP(
            transformer_dim, iou_head_hidden_dim, self.num_mask_tokens, iou_head_depth
        )
        # self.tTOi = TextToImageUpdater(768,256,(16,16))

    def forward(
            self,
            args,
            image_embeddings: torch.Tensor,
            image_pe: torch.Tensor,
            sparse_prompt_embeddings: torch.Tensor,
            dense_prompt_embeddings: torch.Tensor,
            all_points_types:torch.Tensor,
            cell_nums: torch.Tensor,
            multimask_output: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict masks given image and prompt embeddings.

        Arguments:
          image_embeddings (torch.Tensor): the embeddings from the image encoder
          image_pe (torch.Tensor): positional encoding with the shape of image_embeddings
          sparse_prompt_embeddings (torch.Tensor): the embeddings of the points and boxes
          dense_prompt_embeddings (torch.Tensor): the embeddings of the mask inputs
          cell_nums (torch.Tensor): the number of cells
          multimask_output (bool): Whether to return multiple masks or a single
            mask.

        Returns:
          torch.Tensor: batched predicted masks
          torch.Tensor: batched predictions of mask quality
        """
        masks, iou_pred = self.predict_masks(
            args,
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            all_points_types=all_points_types,
            cell_nums=cell_nums
        )

        # Select the correct mask or masks for output

        if multimask_output:
            mask_slice = slice(1, None)
        else:
            mask_slice = slice(0, 1)

        masks = masks[:, mask_slice, :, :]
        iou_pred = iou_pred[:, mask_slice]

        if multimask_output:
            values, indices = torch.max(iou_pred, dim=1)
            iou_pred = values.unsqueeze(1)
            masks = masks[torch.arange(len(iou_pred)), indices].unsqueeze(1)

        # Prepare output
        return masks, iou_pred

    def predict_masks(
            self,
            args,
            image_embeddings: torch.Tensor,
            image_pe: torch.Tensor,
            sparse_prompt_embeddings: torch.Tensor,
            dense_prompt_embeddings: torch.Tensor,
            all_points_types:torch.Tensor,
            cell_nums: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts masks. See 'forward' for more details."""
        # Concatenate output tokens

        output_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        # Expand per-image data in batch direction to be per-mask
        if image_embeddings.size(0) != tokens.size(0) or len(dense_prompt_embeddings.size())==5:
            if cell_nums != None:
                src = torch.repeat_interleave(image_embeddings, cell_nums, dim=0)
                pos_src = torch.repeat_interleave(image_pe, cell_nums.sum(), dim=0)
                if args.mask_prompt:
                    if len(dense_prompt_embeddings.size())==5:
                        if  isinstance(all_points_types, list) :
                            all_points_types = torch.cat(all_points_types)


                        dense_prompt_embeddings = dense_prompt_embeddings.permute(1,0,2,3,4)
                        dense_prompt_embeddings = torch.repeat_interleave(dense_prompt_embeddings, cell_nums, dim=0)
                        ds_src = torch.empty(( dense_prompt_embeddings.shape[0], 256, image_embeddings.shape[2], image_embeddings.shape[3] ), device='cuda')
                        
                        for i in range(dense_prompt_embeddings.shape[0]):
                            tmp_type_id = all_points_types[i]
                            tmp_dense_prompt_embedding = dense_prompt_embeddings[i][int(tmp_type_id)]

                            ds_src[i] = dense_prompt_embeddings[i].mean(dim=0)
                        
                    else:
                        ds_src = torch.repeat_interleave(dense_prompt_embeddings, cell_nums, dim=0) # when have mask prompt 
                else:
                    ds_src = dense_prompt_embeddings

                # if len(dense_prompt_embeddings.size())==5:
                #     print(1)

                
            else:
                src = image_embeddings
                pos_src = image_pe
                ds_src = dense_prompt_embeddings
        else:
            src = image_embeddings
            pos_src = image_pe
            ds_src = dense_prompt_embeddings

        src = src + ds_src
        assert len(src.shape) == 4, f"Expected 4 dimensions (b, c, h, w), but got {src.shape}, ds_src:{ds_src.shape},cell_nums:{cell_nums},sparse_prompt_embeddings:{sparse_prompt_embeddings.shape},image_embeddings:{image_embeddings.shape}"  #4,3,256,16,16 ?怎么会没有8 3是什么东西

        b, c, h, w = src.shape

        # Run the transformer
        hs, src = self.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1: (1 + self.num_mask_tokens), :]

        # Upscale mask embeddings and predict masks using the mask tokens
        src = src.transpose(1, 2).view(b, c, h, w)

        upscaled_embedding = self.output_upscaling(src)
        hyper_in_list: List[torch.Tensor] = []
        for i in range(self.num_mask_tokens):
            hyper_in_list.append(self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :]))
        hyper_in = torch.stack(hyper_in_list, dim=1)
        b, c, h, w = upscaled_embedding.shape

        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)

        # Generate mask quality predictions
        iou_pred = self.iou_prediction_head(iou_token_out)

        return masks, iou_pred


# Lightly adapted from
# https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py # noqa
class MLP(nn.Module):
    def __init__(
            self,
            input_dim: int,
            hidden_dim: int,
            output_dim: int,
            num_layers: int,
            sigmoid_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x


class TextToImageUpdater(nn.Module):
    def __init__(self, text_dim, image_channels, image_size):
        """
        初始化模块。

        Args:
        - text_dim (int): 文本编码的维度，例如 768。
        - image_channels (int): 图像编码的通道数，例如 256。
        - image_size (tuple): 图像的空间大小 (height, width)，例如 (16, 16)。
        """
        super(TextToImageUpdater, self).__init__()
        self.text_to_image_proj = nn.Linear(text_dim, image_channels)  # 映射文本到图像通道数
        self.image_size = image_size  # 图像的空间大小

    def forward(self, text_embedding, image_feature):
        """
        前向传播：将文本编码用于更新图像编码，输出每个类别的激活特征。

        Args:
        - text_embedding (torch.Tensor): 文本编码 (num_classes, text_dim)。
        - image_feature (torch.Tensor): 图像编码 (batch, image_channels, height, width)。

        Returns:
        - updated_image_feature (torch.Tensor): 更新后的图像编码 (batch, num_classes, image_channels, height, width)。
        """
        batch_size, image_channels, height, width = image_feature.size()
        num_classes, text_dim = text_embedding.size()

        # Step 1: 将文本特征映射到图像特征的通道数
        text_mapped = self.text_to_image_proj(text_embedding)  # (num_classes, image_channels)

        # Step 2: 展平图像特征以便计算相似度
        image_flat = image_feature.view(batch_size, image_channels, -1)  # (batch, image_channels, height * width)

        # Step 3: 计算每个图像特征与每个文本类别之间的相似度
        text_mapped = F.normalize(text_mapped, dim=1)  # (num_classes, image_channels)
        image_flat = F.normalize(image_flat, dim=1)  # (batch, image_channels, height * width)
        similarity = torch.einsum('bci,nj->bnij', image_flat, text_mapped)   # (batch, image_channels, num_classes, height * width)

        # Step 4: 将相似度重新映射到原始图像形状
        similarity_map = similarity.permute(0, 2, 1, 3)  # (batch, num_classes, image_channels, height * width)
        similarity_map = similarity_map.reshape(batch_size, num_classes, image_channels, height, width)# (batch, num_classes, image_channels, height, width)

        # Step 5: 激活语义相似的部分
        updated_image_feature = image_feature.unsqueeze(1) * similarity_map  # (batch, num_classes, image_channels, height, width)

        return updated_image_feature
