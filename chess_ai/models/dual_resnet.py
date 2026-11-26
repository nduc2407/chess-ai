"""
chess_ai/models/dual_resnet.py
Kiến trúc mạng nơ-ron đa nhiệm Dual-Head ResNet (Shared Trunk 6x64,
Policy Head 16 filters -> 4096, Value Head 1 filter -> 64 -> 1 -> Tanh)
nhận đầu vào Tensor chuẩn hóa góc nhìn bên đi shape (B, 18, 8, 8).
Phụ trách: TV2 (DL, ETL, PUCT & Self-Play Lead)
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Khối Residual Block 2 lớp Conv 3x3 + BatchNorm + ReLU + Skip Connection."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual, inplace=True)
        return out


class SEResidualAxialBlock(nn.Module):
    """
    Khối Residual mở rộng cho Value Tower v2:
    Kết hợp Conv 3x3 cục bộ + Depthwise Axial Conv (1x7 & 7x1 để bắt tia Xe/Hậu xuyên bàn cờ)
    + Squeeze-and-Excitation (SE) điều biến kênh toàn cục. Thuần 100% lớp nơ-ron học từ dữ liệu.
    """

    def __init__(self, channels: int = 96, se_ratio: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.axial_h = nn.Conv2d(channels, channels, kernel_size=(1, 7), padding=(0, 3), groups=channels, bias=False)
        self.axial_v = nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels, bias=False)
        self.axial_bn = nn.BatchNorm2d(channels)

        mid = max(8, channels // se_ratio)
        self.se_fc1 = nn.Linear(channels, mid)
        self.se_fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = F.silu(self.bn1(self.conv1(x)))
        loc = self.bn2(self.conv2(h))
        ax = self.axial_bn(self.axial_h(h) + self.axial_v(h))
        out = loc + ax

        # Squeeze-and-Excitation
        w = out.mean(dim=(2, 3))
        w = torch.sigmoid(self.se_fc2(F.silu(self.se_fc1(w)))).unsqueeze(-1).unsqueeze(-1)
        out = F.silu(out * w + residual)
        return out


def _shift_2d(t: torch.Tensor, dr: int, dc: int) -> torch.Tensor:
    """Dịch chuyển mặt phẳng (B, 8, 8) theo (dr, dc) không vòng biên."""
    out = torch.zeros_like(t)
    r_src_0 = max(0, -dr)
    r_src_1 = 8 - max(0, dr)
    c_src_0 = max(0, -dc)
    c_src_1 = 8 - max(0, dc)
    out[:, r_src_0 + dr : r_src_1 + dr, c_src_0 + dc : c_src_1 + dc] = t[:, r_src_0:r_src_1, c_src_0:c_src_1]
    return out


def compute_tensor_attack_planes(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Tính toán thuần túy bằng phép dịch Tensor trên GPU (0% gọi chess.Board hay hàm cổ điển):
    Từ 12 kênh vị trí quân cờ x[:, :12] (chuẩn hóa góc nhìn bên đi: Tốt mình tiến lên +r, Tốt địch tiến xuống -r),
    trích xuất chính xác 6 mặt phẳng hình học tấn công/phòng thủ (B, 6, 8, 8) và 12 đặc trưng quân bị đe dọa (B, 12).
    """
    occ = (x[:, :12].sum(dim=1) > 0.5).to(x.dtype)  # (B, 8, 8)
    empty = 1.0 - occ

    def _side_attacks(base_ch: int, pawn_dr: int) -> torch.Tensor:
        p = x[:, base_ch + 0]
        n = x[:, base_ch + 1]
        b = x[:, base_ch + 2]
        r = x[:, base_ch + 3]
        q = x[:, base_ch + 4]
        k = x[:, base_ch + 5]

        att = _shift_2d(p, pawn_dr, -1) + _shift_2d(p, pawn_dr, 1)
        for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
            att = att + _shift_2d(n, dr, dc)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr != 0 or dc != 0:
                    att = att + _shift_2d(k, dr, dc)

        diag_sliders = b + q
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            ray = diag_sliders
            for _ in range(7):
                ray = _shift_2d(ray, dr, dc)
                att = att + ray
                ray = ray * empty

        ortho_sliders = r + q
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ray = ortho_sliders
            for _ in range(7):
                ray = _shift_2d(ray, dr, dc)
                att = att + ray
                ray = ray * empty

        return att

    our_att = _side_attacks(0, pawn_dr=1)
    opp_att = _side_attacks(6, pawn_dr=-1)

    our_pieces = x[:, :6].sum(dim=1)
    opp_pieces = x[:, 6:12].sum(dim=1)

    our_undefended = our_pieces * (opp_att > 0.5).to(x.dtype) * (our_att < 0.5).to(x.dtype)
    opp_undefended = opp_pieces * (our_att > 0.5).to(x.dtype) * (opp_att < 0.5).to(x.dtype)
    our_outnumbered = our_pieces * (opp_att > our_att).to(x.dtype)
    opp_outnumbered = opp_pieces * (our_att > opp_att).to(x.dtype)

    planes = torch.stack(
        [
            torch.clamp(our_att / 4.0, 0.0, 1.0),
            torch.clamp(opp_att / 4.0, 0.0, 1.0),
            our_undefended,
            opp_undefended,
            our_outnumbered,
            opp_outnumbered,
        ],
        dim=1,
    )  # (B, 6, 8, 8)

    # Số lượng từng loại quân P, N, B, R, Q đang bị đối phương áp đảo kiểm soát + cờ đang bị chiếu
    our_threat_vec = (x[:, :5] * (opp_att > our_att).unsqueeze(1).to(x.dtype)).sum(dim=(2, 3))
    opp_threat_vec = (x[:, 6:11] * (our_att > opp_att).unsqueeze(1).to(x.dtype)).sum(dim=(2, 3))
    our_in_check = (x[:, 5] * (opp_att > 0.5).to(x.dtype)).sum(dim=(1, 2), keepdim=False).unsqueeze(-1)
    opp_in_check = (x[:, 11] * (our_att > 0.5).to(x.dtype)).sum(dim=(1, 2), keepdim=False).unsqueeze(-1)
    threat_scalars = torch.cat([our_threat_vec, opp_threat_vec, our_in_check, opp_in_check], dim=1)  # (B, 12)
    return planes, threat_scalars


class ValueTowerV2(nn.Module):
    """
    Nhánh Value Tower v2 chuyên biệt (chỉ bật khi value_v2=True):
    Ghép đặc trưng Shared Trunk (64 kênh) + Input Tensor (18 kênh) + 6 mặt phẳng hình học tia tấn công GPU,
    đi qua chuỗi SEResidualAxialBlock, kết hợp đọc không gian 32 kênh + Global Pooling mặt phẳng quân cờ.
    """

    def __init__(
        self,
        in_channels: int = 18,
        trunk_channels: int = 64,
        tower_channels: int = 128,
        num_blocks: int = 5,
        spatial_filters: int = 12,
        hidden_units: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.fuse_conv = nn.Conv2d(trunk_channels + in_channels + 6, tower_channels, kernel_size=3, padding=1, bias=False)
        self.fuse_bn = nn.BatchNorm2d(tower_channels)
        self.blocks = nn.ModuleList([SEResidualAxialBlock(tower_channels) for _ in range(num_blocks)])

        self.spatial_conv = nn.Conv2d(tower_channels, spatial_filters, kernel_size=1, bias=False)
        self.spatial_bn = nn.BatchNorm2d(spatial_filters)

        # 12*8*8 (768) + avg_pool (tower_channels) + max_pool (tower_channels) + piece_counts (12) + piece_diff (6) + threat_scalars (12)
        feat_dim = spatial_filters * 64 + 2 * tower_channels + 30
        self.fc1 = nn.Linear(feat_dim, hidden_units)
        self.ln1 = nn.LayerNorm(hidden_units)
        self.drop = nn.Dropout(p=float(dropout))
        self.fc2 = nn.Linear(hidden_units, 96)
        self.ln2 = nn.LayerNorm(96)
        self.fc3 = nn.Linear(96, 1)

    def forward(self, x: torch.Tensor, trunk_out: torch.Tensor) -> torch.Tensor:
        att_planes, threat_scalars = compute_tensor_attack_planes(x)
        v = torch.cat([trunk_out, x, att_planes], dim=1)
        v = F.silu(self.fuse_bn(self.fuse_conv(v)))
        for blk in self.blocks:
            v = blk(v)

        sp = F.silu(self.spatial_bn(self.spatial_conv(v))).flatten(1)
        g_avg = v.mean(dim=(2, 3))
        g_max = v.amax(dim=(2, 3))

        p_cnt = x[:, :12].sum(dim=(2, 3)) / 8.0
        p_diff = p_cnt[:, :6] - p_cnt[:, 6:12]

        feat = torch.cat([sp, g_avg, g_max, p_cnt, p_diff, threat_scalars], dim=1)
        h = self.drop(F.silu(self.ln1(self.fc1(feat))))
        h = F.silu(self.ln2(self.fc2(h)))
        return torch.tanh(self.fc3(h))


class DualHeadResNet(nn.Module):
    """Mạng Dual-Head ResNet dẫn hướng cho Cấp 5, Cấp 7 và Cấp 8."""

    def __init__(
        self,
        in_channels: int = 18,
        num_res_blocks: int = 6,
        filters: int = 64,
        policy_conv_filters: int = 16,
        value_conv_filters: int = 1,
        value_hidden_units: int = 64,
        action_space: int = 4096,
        value_dropout: float = 0.0,
        value_v2: bool = False,
        value_v2_channels: int = 96,
        value_v2_blocks: int = 3,
    ) -> None:
        super().__init__()
        self.value_dropout_p = float(value_dropout)
        self.in_channels = in_channels
        self.num_res_blocks = num_res_blocks
        self.filters = filters
        self.policy_conv_filters = policy_conv_filters
        self.value_conv_filters = value_conv_filters
        self.value_hidden_units = value_hidden_units
        self.action_space = action_space
        self.value_v2 = bool(value_v2)
        self.value_v2_channels = int(value_v2_channels)
        self.value_v2_blocks = int(value_v2_blocks)

        # 1. Stem: Conv 3x3 (18 -> 64) + BN + ReLU
        self.stem_conv = nn.Conv2d(in_channels, filters, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(filters)

        # 2. Shared Trunk: 6 Residual Blocks
        self.res_blocks = nn.ModuleList([ResidualBlock(filters) for _ in range(num_res_blocks)])

        # 3. Policy Head: Conv 1x1 (64 -> 16) -> BN -> ReLU -> Flatten (16*8*8 = 1024) -> Linear(1024 -> 4096)
        self.policy_conv = nn.Conv2d(filters, policy_conv_filters, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(policy_conv_filters)
        self.policy_fc = nn.Linear(policy_conv_filters * 8 * 8, action_space)

        # 4. Value Head (v1 mặc định hoặc ValueTowerV2 mở rộng khi value_v2=True)
        if self.value_v2:
            self.value_tower = ValueTowerV2(
                in_channels=in_channels,
                trunk_channels=filters,
                tower_channels=self.value_v2_channels,
                num_blocks=self.value_v2_blocks,
                hidden_units=max(128, value_hidden_units),
                dropout=value_dropout,
            )
        else:
            self.value_conv = nn.Conv2d(filters, value_conv_filters, kernel_size=1, bias=False)
            self.value_bn = nn.BatchNorm2d(value_conv_filters)
            self.value_fc1 = nn.Linear(value_conv_filters * 8 * 8, value_hidden_units)
            self.value_dropout = nn.Dropout(p=self.value_dropout_p)
            self.value_fc2 = nn.Linear(value_hidden_units, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Trả về tuple (policy_logits [B, 4096], value [B, 1] trong [-1, 1])."""
        out = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)
        for block in self.res_blocks:
            out = block(out)

        # Policy Head
        p = F.relu(self.policy_bn(self.policy_conv(out)), inplace=True)
        p = p.view(p.size(0), -1)
        policy_logits = self.policy_fc(p)

        # Value Head
        if self.value_v2:
            value = self.value_tower(x, out)
        else:
            v = F.relu(self.value_bn(self.value_conv(out)), inplace=True)
            v = v.view(v.size(0), -1)
            v = F.relu(self.value_fc1(v), inplace=True)
            v = self.value_dropout(v)
            value = torch.tanh(self.value_fc2(v))

        return policy_logits, value

