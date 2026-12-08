import torch
from torch import nn, Tensor
import torch.nn.functional as F
from einops import rearrange
from torchvision.ops import DeformConv2d
import numpy as np

# 导入 Swin Backbone (假设在对应路径)
from Code.lib.Swin import SwinTransformer


# ==========================================
# 1. 基础卷积与辅助函数
# ==========================================
def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


def conv3x3(in_planes, out_planes, stride=1, has_bias=False):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=has_bias)


def conv3x3_bn_relu(in_planes, out_planes, stride=1):
    return nn.Sequential(
        conv3x3(in_planes, out_planes, stride),
        nn.BatchNorm2d(out_planes),
        nn.ReLU(inplace=True),
    )


def default(val, d):
    return val if val is not None else d


def create_grid_like(t, dim=0):
    h, w, device = *t.shape[-2:], t.device
    grid = torch.stack(torch.meshgrid(torch.arange(w, device=device), torch.arange(h, device=device), indexing='xy'),
                       dim=dim)
    grid.requires_grad = False
    return grid.type_as(t)


def normalize_grid(grid, dim=1, out_dim=-1):
    h, w = grid.shape[-2:]
    grid_h, grid_w = grid.unbind(dim=dim)
    grid_h = 2.0 * grid_h / max(h - 1, 1) - 1.0
    grid_w = 2.0 * grid_w / max(w - 1, 1) - 1.0
    return torch.stack((grid_h, grid_w), dim=out_dim)


class Scale(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x): return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x): return x * self.sigmoid(x)



class CBR(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.ReLU()

    def forward(self, x): return self.act(self.bn(self.conv(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv1(torch.cat([avg_out, max_out], dim=1))) * x


class StripCoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32, dilation=2):
        super(StripCoordAtt, self).__init__()
        # 水平/垂直方向全局带状平均池化
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        # 方向空洞深度卷积：扩大感受野，强化长距离空间依赖
        self.dwconv_h = nn.Conv2d(inp, inp, kernel_size=(3, 1), padding=(dilation, 0),
                                  dilation=dilation, groups=inp, bias=False)
        self.dwconv_w = nn.Conv2d(inp, inp, kernel_size=(1, 3), padding=(0, dilation),
                                  dilation=dilation, groups=inp, bias=False)

        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()

        # 水平方向：池化 + 垂直方向空洞卷积（捕获长距离垂直依赖）
        x_h = self.pool_h(x)
        x_h = self.dwconv_h(x_h)

        # 垂直方向：池化 + 水平方向空洞卷积（捕获长距离水平依赖）
        x_w = self.pool_w(x)
        x_w = self.dwconv_w(x_w).permute(0, 1, 3, 2)

        # 拼接 + 降维 + 激活
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return identity * a_w * a_h


class GG_HFFE(nn.Module):


    def __init__(self, feature_low_channel, feature_high_channel, out_channel, global_channel=1024, kernel_size=3):
        super(GG_HFFE, self).__init__()
        self.global_gate = nn.Sequential(
            nn.Conv2d(global_channel, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.conv_block_low = nn.Sequential(CBR(feature_low_channel, feature_low_channel // 16, kernel_size),
                                            nn.Conv2d(feature_low_channel // 16, 1, 1), nn.Sigmoid())
        self.conv_block_high = nn.Sequential(CBR(feature_high_channel, feature_high_channel // 16, kernel_size),
                                             nn.Conv2d(feature_high_channel // 16, 1, 1), nn.Sigmoid())
        # 【替换点 1】：新增 3x3 自适应 Mask 融合网络
        self.mask_fusion_low = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.mask_fusion_high = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.conv1 = CBR(feature_low_channel, out_channel, 1)
        self.conv2 = CBR(feature_high_channel, out_channel, 1)
        self.conv3 = CBR(feature_low_channel + feature_high_channel, out_channel, 1)
        self.Up_to_2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.feature_low_sa = SpatialAttention()
        self.feature_high_sa = SpatialAttention()

        # ===== 方案二：带状池化增强公共特征提取 =====
        self.ca_common = StripCoordAtt(out_channel, out_channel)
        # ===== 方案一：解耦双分支独立投影 =====
        self.ca_proj_low = nn.Conv2d(out_channel, out_channel, kernel_size=1, bias=False)
        self.ca_proj_high = nn.Conv2d(out_channel, out_channel, kernel_size=1, bias=False)

        self.conv_final = CBR(out_channel * 2, out_channel, 1)

    def forward(self, x_low, x_high, x_global):
        if (x_low.size(2), x_low.size(3)) != (x_high.size(2), x_high.size(3)):
            x_high = self.Up_to_2(x_high)
        # 1. 提取上帝视角 Mask
        global_mask = self.global_gate(x_global)
        global_mask = F.interpolate(global_mask, size=x_low.shape[2:], mode='bilinear', align_corners=True)
        # 2. 局部空间注意力
        x_low_sa = self.feature_low_sa(x_low)
        x_high_sa = self.feature_high_sa(x_high)
        # 3. 计算局部 Mask
        x_low_map = self.conv_block_low(x_low_sa)
        x_high_map = self.conv_block_high(x_high_sa)
        # 【替换点 2】：利用可学习的 3x3 卷积进行空间自适应融合
        x_low_map_guided = self.mask_fusion_low(torch.cat([x_low_map, global_mask], dim=1))
        x_high_map_guided = self.mask_fusion_high(torch.cat([x_high_map, global_mask], dim=1))
        # 5. 指导融合
        x_mix = torch.cat([x_low * x_high_map_guided, x_high * x_low_map_guided], 1)

        # ===== 两级改进坐标注意力 =====
        ca_feat = self.ca_common(self.conv3(x_mix))
        # 分别生成低层、高层专用注意力权重
        ca_low = torch.sigmoid(self.ca_proj_low(ca_feat))
        ca_high = torch.sigmoid(self.ca_proj_high(ca_feat))

        # 各分支使用独立注意力加权
        return self.conv_final(
            torch.cat([
                ca_low * self.conv1((x_low + x_low_sa)),
                ca_high * self.conv2((x_high + x_high_sa))
            ], 1))


class Safe_Cross_GCSA(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super(Safe_Cross_GCSA, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        # 主模态决定空间结构 (Q, V)
        self.qv_conv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.qv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, stride=1, dilation=2, padding=2, groups=dim * 2,
                                   bias=bias)

        # 辅助模态提供全局通道指导 (K)
        self.k_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.k_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, dilation=2, padding=2, groups=dim, bias=bias)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x_main, x_guide):
        b, c, h, w = x_main.shape

        q, v = self.qv_dwconv(self.qv_conv(x_main)).chunk(2, dim=1)
        k = self.k_dwconv(self.k_conv(x_guide))

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        out = (attn.softmax(dim=-1) @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        return self.project_out(out) + x_main



class CrossDeformableAttention2D(nn.Module):
    def __init__(self, dim, dim_head=64, heads=8, dropout=0., downsample_factor=1, offset_scale=None,
                 offset_groups=None, offset_kernel_size=3, group_queries=True, group_key_values=True):
        super().__init__()
        offset_scale = default(offset_scale, downsample_factor)
        offset_groups = default(offset_groups, heads)
        inner_dim = dim_head * heads
        self.scale = dim_head ** -0.5
        self.heads = heads
        self.offset_groups = offset_groups
        self.downsample_factor = downsample_factor

        self.to_offsets = nn.Sequential(
            nn.Conv2d(inner_dim // offset_groups, inner_dim // offset_groups, offset_kernel_size,
                      groups=inner_dim // offset_groups, stride=downsample_factor,
                      padding=(offset_kernel_size - downsample_factor) // 2),
            nn.GELU(),
            nn.Conv2d(inner_dim // offset_groups, 2, 1, bias=False),
            nn.Tanh(),
            Scale(offset_scale)
        )
        self.dropout = nn.Dropout(dropout)
        self.to_q = nn.Conv2d(dim, inner_dim, 1, groups=offset_groups if group_queries else 1, bias=False)
        self.to_k = nn.Conv2d(dim, inner_dim, 1, groups=offset_groups if group_key_values else 1, bias=False)
        self.to_v = nn.Conv2d(dim, inner_dim, 1, groups=offset_groups if group_key_values else 1, bias=False)
        self.to_out = nn.Conv2d(inner_dim, dim, 1)

    def forward(self, x_q, x_kv):
        heads, b, h, w = self.heads, x_q.shape[0], *x_q.shape[-2:]
        q = self.to_q(x_q)
        group = lambda t: rearrange(t, 'b (g d) ... -> (b g) d ...', g=self.offset_groups)

        offsets = self.to_offsets(group(q))
        vgrid_scaled = normalize_grid(create_grid_like(offsets) + offsets)

        kv_feats = rearrange(
            F.grid_sample(group(x_kv), vgrid_scaled, mode='bilinear', padding_mode='zeros', align_corners=False),
            '(b g) d ... -> b (g d) ...', b=b)

        k, v = self.to_k(kv_feats), self.to_v(kv_feats)
        q = q * self.scale
        q, k, v = map(lambda t: rearrange(t, 'b (h d) ... -> b h (...) d', h=heads), (q, k, v))

        attn = self.dropout((q @ k.transpose(-2, -1)).softmax(dim=-1))
        out = self.to_out(rearrange((attn @ v), 'b h i d -> b (h d) i').view(b, -1, h, w))
        return out



class S2A(nn.Module):
    def __init__(self):
        super(S2A, self).__init__()
        self.rgb_swin = SwinTransformer(embed_dim=128, depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32])
        self.t_swin = SwinTransformer(embed_dim=128, depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32])

        # GG_HFFE: L4 全局语义注入，自适应压制背景
        self.hffe3_r = GG_HFFE(feature_low_channel=512, feature_high_channel=1024, out_channel=512, global_channel=1024)
        self.hffe3_t = GG_HFFE(feature_low_channel=512, feature_high_channel=1024, out_channel=512, global_channel=1024)

        self.hffe2_r = GG_HFFE(feature_low_channel=256, feature_high_channel=512, out_channel=256, global_channel=1024)
        self.hffe2_t = GG_HFFE(feature_low_channel=256, feature_high_channel=512, out_channel=256, global_channel=1024)

        self.hffe1_r = GG_HFFE(feature_low_channel=128, feature_high_channel=256, out_channel=128, global_channel=1024)
        self.hffe1_t = GG_HFFE(feature_low_channel=128, feature_high_channel=256, out_channel=128, global_channel=1024)

        # Safe Cross-GCSA: 全局通道交互，免疫空间错位
        self.cgsa3_r = Safe_Cross_GCSA(dim=512, num_heads=8)
        self.cgsa3_t = Safe_Cross_GCSA(dim=512, num_heads=8)
        self.cgsa2_r = Safe_Cross_GCSA(dim=256, num_heads=4)
        self.cgsa2_t = Safe_Cross_GCSA(dim=256, num_heads=4)
        self.cgsa1_r = Safe_Cross_GCSA(dim=128, num_heads=4)
        self.cgsa1_t = Safe_Cross_GCSA(dim=128, num_heads=4)

        # AFSM: 可变形局部空间精准对齐
        self.align_att3 = CrossDeformableAttention2D(dim=512, heads=8, dim_head=64, downsample_factor=1)
        self.align_att2 = CrossDeformableAttention2D(dim=256, heads=8, dim_head=32, downsample_factor=1)
        self.align_att1 = CrossDeformableAttention2D(dim=128, heads=4, dim_head=32, downsample_factor=1)

        self.convAtt3 = conv3x3_bn_relu(512 * 2, 512)
        self.convAtt2 = conv3x3_bn_relu(256 * 2, 256)
        self.convAtt1 = conv3x3_bn_relu(128 * 2, 128)

        self.up2 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.up4 = nn.UpsamplingBilinear2d(scale_factor=4)

        self.conv512 = conv3x3_bn_relu(512, 256)
        self.conv256 = conv3x3_bn_relu(256, 128)
        self.conv128 = conv3x3_bn_relu(128, 64)
        self.conv64 = conv3x3(64, 1)

    def forward(self, rgb, t):
        # 1. 骨干提取
        fr = self.rgb_swin(rgb)
        ft = self.t_swin(t)

        # 2. 单模态 GG_HFFE 融合提纯 (注入 fr[3]/ft[3] 为全局导航)
        h3_r = self.hffe3_r(fr[2], fr[3], fr[3])
        h3_t = self.hffe3_t(ft[2], ft[3], ft[3])
        h2_r = self.hffe2_r(fr[1], fr[2], fr[3])
        h2_t = self.hffe2_t(ft[1], ft[2], ft[3])
        h1_r = self.hffe1_r(fr[0], fr[1], fr[3])
        h1_t = self.hffe1_t(ft[0], ft[1], ft[3])

        # 3. 跨模态 Safe_Cross_GCSA 通道情报交换
        g3_r = self.cgsa3_r(x_main=h3_r, x_guide=h3_t)
        g3_t = self.cgsa3_t(x_main=h3_t, x_guide=h3_r)
        g2_r = self.cgsa2_r(x_main=h2_r, x_guide=h2_t)
        g2_t = self.cgsa2_t(x_main=h2_t, x_guide=h2_r)
        g1_r = self.cgsa1_r(x_main=h1_r, x_guide=h1_t)
        g1_t = self.cgsa1_t(x_main=h1_t, x_guide=h1_r)

        # 4. AFSM 精细像素对齐
        r3 = self.convAtt3(torch.cat((g3_r, self.align_att3(g3_r, g3_t)), dim=1))
        r2 = self.convAtt2(torch.cat((g2_r, self.align_att2(g2_r, g2_t)), dim=1))
        r1 = self.convAtt1(torch.cat((g1_r, self.align_att1(g1_r, g1_t)), dim=1))

        # 5. 解码输出
        r3_up = self.conv512(self.up2(r3))
        r2_up = self.conv256(self.up2(r3_up + r2))
        r1_up = self.conv128(r2_up + r1)
        out = self.conv64(self.up4(r1_up))
        return out

    def load_pre(self, pre_model):
        self.rgb_swin.load_state_dict(torch.load(pre_model)['model'], strict=False)
        print(f"RGB SwinTransformer loading pre_model {pre_model}")
        self.t_swin.load_state_dict(torch.load(pre_model)['model'], strict=False)
        print(f"Depth SwinTransformer loading pre_model {pre_model}")



