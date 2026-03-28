import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat

# 尝试导入 Mamba SSM 核心操作（运行时需安装 mamba_ssm）
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:
    selective_scan_fn = None

try:
    from selective_scan import selective_scan_fn as selective_scan_fn_v1
except ImportError:
    selective_scan_fn_v1 = None


class HybridSS2D(nn.Module):

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 3,
        expand: int = 1,
        dt_rank: str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        dropout: float = 0.0,
        conv_bias: bool = True,
        bias: bool = False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__()
        if expand != 1:
            raise ValueError("HybridSS2D 要求 expand=1 以支持残差连接")

        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank


        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias, **factory_kwargs)


        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            groups=self.d_inner,
            bias=conv_bias,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        # SSM 参数投影
        proj_dim = self.dt_rank + self.d_state * 2
        self.x_proj_weight = nn.Parameter(
            torch.stack(
                [nn.Linear(self.d_inner, proj_dim, bias=False, **factory_kwargs).weight for _ in range(4)],
                dim=0,
            )
        )

        # dt 投影（4 个方向）
        dt_projs = [
            self._dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs)
            for _ in range(4)
        ]
        self.dt_projs_weight = nn.Parameter(torch.stack([p.weight for p in dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([p.bias for p in dt_projs], dim=0))

        # A_log 和 D 参数（4 方向合并）
        self.A_logs = self._A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self._D_init(self.d_inner, copies=4, merge=True)

        # 输出归一化 + 新增通道混合 1x1 Conv
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.channel_mix = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=1,
            bias=conv_bias,
            **factory_kwargs,
        )

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    # ==================== 静态初始化方法 ====================
    @staticmethod
    def _dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
                 dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)

        dt = torch.exp(
            torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def _A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32, device=device), "n -> d n", d=d_inner)
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def _D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n -> r n", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    #
    def _forward_corev0(self, x: torch.Tensor):
        if selective_scan_fn is None and selective_scan_fn_v1 is None:
            raise RuntimeError("未安装 mamba_ssm 或 selective_scan，请 pip install mamba-ssm")

        selective_scan = selective_scan_fn or selective_scan_fn_v1

        B, C, H, W = x.shape
        L = H * W
        K = 4


        x_hwwh = torch.stack([x.view(B, -1, L), x.transpose(2, 3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (B, 4, C, L)


        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)


        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)


        out_y = selective_scan(
            xs, dts, As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias, delta_softplus=True
        ).view(B, K, -1, L)


        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = out_y[:, 1].view(B, -1, W, H).transpose(2, 3).contiguous().view(B, -1, L)
        invwh_y = inv_y[:, 1].view(B, -1, W, H).transpose(2, 3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y


    def forward(self, x: torch.Tensor):
        x_res = x.to(torch.float32)


        x = x.permute(0, 2, 3, 1).contiguous()
        B, H, W, _ = x.shape


        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)


        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))


        y1, y2, y3, y4 = self._forward_corev0(x)
        y = y1 + y2 + y3 + y4


        y = y.transpose(1, 2).contiguous().view(B, H, W, -1)


        y = self.out_norm(y)
        y = y.permute(0, 3, 1, 2).contiguous()
        y = self.channel_mix(y)
        y = y.permute(0, 2, 3, 1).contiguous()


        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)

        out = out.permute(0, 3, 1, 2).contiguous()
        out = out + x_res.to(out.dtype)

        return out
