import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.builder import FUSION_LAYERS

@FUSION_LAYERS.register_module()
class BEVFusion(nn.Module):
    def __init__(self,
                 in_channels_dict=dict(img=256, lidar=256, radar=256, map=4),  # 各模态输入通道
                 out_channels=256,  # 融合后输出通道（匹配MomAD规划器）
                 fusion_method="concat",  # 融合方式：concat/attention/sum
                 bev_h=200, bev_w=200):
        super().__init__()
        self.in_channels_dict = in_channels_dict
        self.out_channels = out_channels
        self.fusion_method = fusion_method
        self.bev_h = bev_h
        self.bev_w = bev_w

        # 1. 通道对齐（若融合方式不是concat，需将各模态通道统一）
        if fusion_method in ["sum", "attention"]:
            self.img_proj = nn.Conv2d(in_channels_dict["img"], out_channels, 1)
            self.lidar_proj = nn.Conv2d(in_channels_dict["lidar"], out_channels, 1)
            self.radar_proj = nn.Conv2d(in_channels_dict["radar"], out_channels, 1)
            self.map_proj = nn.Conv2d(in_channels_dict["map"], out_channels, 1)
        
        # 2. 注意力融合（可选，比concat更优）
        if fusion_method == "attention":
            self.attention = nn.MultiheadAttention(out_channels, num_heads=8, batch_first=True)

    def forward(self, bev_features):
        """
        前向传播：融合多模态BEV特征
        Args:
            bev_features: 字典，包含各模态BEV特征：
                {
                    "img": (B, C_img, H, W),  # 图像BEV特征（如256维）
                    "radar": (B, C_radar, H, W),  # 雷达BEV特征（如256维）
                    "map": (B, C_map, H, W)  # 地图栅格化BEV特征（如4维）
                }
        Returns:
            fused_bev: (B, C_out, H, W) 融合后的统一BEV特征
        """
        # 步骤1：通道对齐
        if self.fusion_method in ["sum", "attention"]:
            img_feat = self.img_proj(bev_features["img"])  # (B, 256, 200, 200)
            lidar_feat = self.lidar_proj(bev_features["lidar"])  # 
            radar_feat = self.radar_proj(bev_features["radar"])  # (B, 256, 200, 200)
            map_feat = self.map_proj(bev_features["map"])  # (B, 256, 200, 200)
        else:  # concat直接拼接
            img_feat = bev_features["img"]
            lidar_feat = bev_features["lidar"]
            radar_feat = bev_features["radar"]
            map_feat = bev_features["map"]

        # 步骤2：多模态融合
        if self.fusion_method == "concat":
            # 拼接：(B, 256+256+4, 200, 200) → 投影到256维
            concat_feat = torch.cat([img_feat, lidar_feat, radar_feat, map_feat], dim=1)
            fused_bev = nn.Conv2d(concat_feat.shape[1], self.out_channels, 1)(concat_feat)
        elif self.fusion_method == "sum":
            # 求和融合
            fused_bev = img_feat + lidar_feat + radar_feat + map_feat
        elif self.fusion_method == "attention":
            # 注意力融合：展平为序列 → 注意力加权 → 恢复形状
            B, C, H, W = img_feat.shape
            # 展平：(B, C, H*W) → (B, H*W, C)
            img_seq = img_feat.flatten(2).permute(0, 2, 1)
            lidar_seq = lidar_feat.flatten(2).permute(0, 2, 1)
            radar_seq = radar_feat.flatten(2).permute(0, 2, 1)
            map_seq = map_feat.flatten(2).permute(0, 2, 1)
            # 注意力融合（以图像为query，雷达+地图为key/value）
            attn_input = torch.cat([lidar_seq, radar_seq, map_seq], dim=1)  # (B, 2*H*W, C)
            attn_out, _ = self.attention(img_seq, attn_input, attn_input)  # (B, H*W, C)
            # 恢复BEV形状
            fused_bev = attn_out.permute(0, 2, 1).reshape(B, C, H, W)
        else:
            raise ValueError(f"不支持的融合方式：{self.fusion_method}")

        return fused_bev