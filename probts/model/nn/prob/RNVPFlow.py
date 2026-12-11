import torch
from torch import nn
from torch.nn import functional as F
from probts.model.nn.prob.flow_model import FlowModel, FlowSequential
from torch import Tensor, nn
from probts.model.nn.prob.rlspline import unconstrained_rational_quadratic_spline
from torch.distributions import Normal


def random_mask(channels: int, seed: int) -> torch.Tensor:
    """
    Random binary mask with exactly floor(C/2) ones.
    Using a fixed seed per layer ensures reproducibility across runs.
    """
    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(channels, generator=g)
    mask = torch.zeros(channels, dtype=torch.bool)
    mask[perm[:channels // 2]] = True
    return mask


class TemporalConvNet(nn.Module):
    """
    Shared backbone: (bs, T, in_dim) → (bs, T, hidden_dim)
    Uses dilated causal Conv1d to capture temporal structure efficiently.
    """
    def __init__(self, in_dim: int, hidden_dim: int, n_layers: int = 4, kernel_size : int = 5):
        super().__init__()
        layers = []
        for i in range(n_layers):
            dilation = 2 ** i          # 1, 2, 4, 8 — exponentially growing receptive field
            layers += [
                nn.Conv1d(
                    hidden_dim if i > 0 else in_dim,
                    hidden_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding="same",
                ),
                nn.ReLU(),
            ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (bs, T, in_dim)
        x = x.transpose(1, 2)                    # → (bs, in_dim, T)
        out = self.net(x)[..., :x.shape[-1]]     # trim causal padding → (bs, hidden_dim, T)
        return out.transpose(1, 2)               # → (bs, T, hidden_dim)


# ─────────────────────────────────────────────
# Even and odd networks (context-aware scale/translation nets for the
# RealNVP-style coupling layer used by the "w RealNVP" ablation variant)
# ─────────────────────────────────────────────

class EvenNetwork(nn.Module):
    """
    s(x, ctx) — even in x, conditioned on ctx.
    Symmetry: only x is negated in the even check; ctx is fixed.
    s(-x, ctx) = s(x, ctx) is preserved because:
      raw = 0.5*(f([x, ctx]) + f([-x, ctx]))
    ctx is concatenated AFTER the even symmetrization input split.
    """
    def __init__(self, cond_dim:int, hidden_dim: int, out_dim: int,
                 context_dim: int, n_layers: int = 4, kernel_size: int = 5,
                 odd_symmetric: bool=True):

        super().__init__()

        self.odd_symmetric = odd_symmetric
        self.backbone = TemporalConvNet(cond_dim + context_dim, hidden_dim, n_layers, kernel_size)
        self.proj_out = nn.Conv1d(hidden_dim, out_dim, kernel_size=1)  # pointwise → (bs, out_dim, T)


    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # x:   (bs, T, cond_dim)
        # ctx: (bs, context_dim) → broadcast to (bs, T, context_dim)
        if ctx.shape[1] != x.shape[1]:
            ctx = ctx.transpose(1, 2)                                    # (bs, context_dim, T_cond)
            ctx = nn.functional.interpolate(ctx, size=x.shape[1],
                                            mode='linear', align_corners=False)
            ctx = ctx.transpose(1, 2)

        # Symmetrize over x only; ctx is the same for both passes
        def _run(v):
            inp = torch.cat([v, ctx], dim=-1)                     # (bs, T, cond_dim+context_dim)
            h   = self.backbone(inp)                              # (bs, T, hidden_dim)
            return self.proj_out(h.transpose(1, 2)).transpose(1, 2)  # (bs, T, out_dim)

        xc_pos = _run(x)
        if self.odd_symmetric:
            xc_neg = _run(-x)
            raw = torch.clamp(0.5 * ((xc_pos) + (xc_neg)), min=-5, max=5)
            raw = torch.exp(raw)  # even in x
        else:
            raw = torch.clamp(xc_pos, min=-5, max=5)
            raw = torch.exp(raw)  # even in x
        return raw


class OddNetwork(nn.Module):
    """
    s(x, ctx) — odd in x, conditioned on ctx.

    """
    def __init__(self, cond_dim:int, hidden_dim: int, out_dim: int,
                 context_dim: int, n_layers: int = 4, kernel_size: int = 5,
                 odd_symmetric: bool=True):
        super().__init__()

        self.odd_symmetric = odd_symmetric

        self.backbone = TemporalConvNet(cond_dim + context_dim, hidden_dim, n_layers, kernel_size)
        self.proj_out = nn.Conv1d(hidden_dim, out_dim, kernel_size=1)  # pointwise → (bs, out_dim, T)


    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # x:   (bs, T, cond_dim)
        # ctx: (bs, context_dim) → broadcast to (bs, T, context_dim)
        if ctx.shape[1] != x.shape[1]:
            ctx = ctx.transpose(1, 2)                                    # (bs, context_dim, T_cond)
            ctx = nn.functional.interpolate(ctx, size=x.shape[1],
                                            mode='linear', align_corners=False)
            ctx = ctx.transpose(1, 2)

        # Symmetrize over x only; ctx is the same for both passes
        def _run(v):
            inp = torch.cat([v, ctx], dim=-1)                     # (bs, T, cond_dim+context_dim)
            h   = self.backbone(inp)                              # (bs, T, hidden_dim)
            return self.proj_out(h.transpose(1, 2)).transpose(1, 2)  # (bs, T, out_dim)

        xc_pos = _run(x)
        if self.odd_symmetric:
            xc_neg = _run(-x)
            raw = 0.5 * ((xc_pos) - (xc_neg))  # even in x
        else:
            raw = xc_pos  # even in x
        return raw


# ─────────────────────────────────────────────
# RealNVP coupling layer (ablation baseline: unrestricted affine coupling
# replacing ROSS -- "w RealNVP" in the paper's ablation table, no equation
# number of its own)
# ─────────────────────────────────────────────

class RealNVPCouplingLayer(nn.Module):
    def __init__(self, channels: int, hidden_dim: int, mask: torch.Tensor, context_dim: int,
                 n_layers:int = 4, kernel_size: int = 5, odd_symmetric: bool = True):
        super().__init__()
        cond_dim = int(mask.sum().item())
        tgt_dim  = channels - cond_dim
        self.scale_net = EvenNetwork(cond_dim, hidden_dim, tgt_dim, context_dim,
                                      n_layers, kernel_size, odd_symmetric)
        self.trans_net = OddNetwork(cond_dim, hidden_dim, tgt_dim, context_dim,
                                      n_layers, kernel_size, odd_symmetric)
        self.register_buffer('mask', mask.bool())

    def _split(self, x):
        return x[..., self.mask], x[..., ~self.mask]

    def forward(self, xb: torch.Tensor, ctx: torch.Tensor):
        cond, tgt = self._split(xb)
        s = self.scale_net(cond, ctx)
        t = self.trans_net(cond, ctx)

        xt = xb.clone()
        xt[..., ~self.mask] = s * tgt + t
        ldj = torch.log(s).sum(dim=[-1, -2])   # (bs, )
        return xt, ldj

    def inverse(self, xt: torch.Tensor, ctx: torch.Tensor):
        cond, tgt = self._split(xt)
        s = self.scale_net(cond, ctx)
        t = self.trans_net(cond, ctx)

        xb = xt.clone()
        xb[..., ~self.mask] = (tgt - t) / s
        ldj = -torch.log(s).sum(dim=[-1, -2])  # (bs, )
        return xb, ldj


class RealNVPScalingLayer(nn.Module):
    """Scalar-per-batch affine scaling layer used between RealNVP coupling
    layers in `RealNVPFlow`. NOT the same as `LSL` in spline.py: this class
    flattens conditioning features and accumulates a scalar-per-batch [B]
    log-det, whereas `LSL` keeps an elementwise [B,T,C] log-det throughout.
    The two are not interchangeable -- merging them would silently corrupt
    the log-determinant accounting for whichever stack they're plugged into.
    """
    def __init__(self, num_features, conditioning_dim, hidden_dim=64, num_layers=2):
        super().__init__()
        self.num_features = num_features

        # Construct the MLP
        layers = []
        current_dim = conditioning_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim

        # The output layer predicts the log_scale
        self.mlp = nn.Sequential(*layers)
        self.output_layer = nn.Linear(hidden_dim, num_features)

        # CRITICAL: Initialize to zero so it starts as an Identity transform (exp(0)=1)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, z, conditioning_features, ldj = None):
        if ldj is None:
            ldj = torch.zeros(z.size(0), device=z.device)

        # Compute log_scale via the MLP
        h_embb = self.mlp(torch.flatten(conditioning_features, start_dim=1))
        log_scale = self.output_layer(h_embb) # [Batch, num_features]

        log_scale = torch.tanh(log_scale / 5) * 5

        # Reshape
        log_scale_view = log_scale.view_as(z)

        z = z * torch.exp(log_scale_view)

        # Compute LDJ: sum of log-scales across features (and time if 3D)
        ldj = ldj + log_scale_view.sum(dim=[1,2])

        return z, ldj


    def inverse(self, z, conditioning_features, ldj = None):
        if ldj is None:
            ldj = torch.zeros(z.size(0), device=z.device)


        h_embb = self.mlp(torch.flatten(conditioning_features, start_dim=1))
        log_scale = self.output_layer(h_embb)
        log_scale = torch.tanh(log_scale / 5) * 5

        log_scale_view = log_scale.view_as(z)

        z = z / torch.exp(log_scale_view)

        ldj = ldj - log_scale_view.sum(dim=[1,2])

        return z, ldj


class RealNVPFlow(FlowModel):
    """Ablation baseline ("w RealNVP" in the paper's ablation table): TORF's
    ROSS transform (Eq. 7-9) replaced by an unrestricted RealNVP-style
    affine coupling layer (`RealNVPCouplingLayer`). No paper equation number
    attaches to this variant beyond the ablation naming."""

    def __init__(
        self,
        target_dim,
        f_hidden_size,
        conditional_length,
        dequantize,
        pred_length,
        num_flow_layers,
        use_bias,
        odd_symmetric,
        kernel_factor,
        shared_layers,
        temperature,
        hidden_dim=256
    ):
        super().__init__(target_dim, dequantize, pred_length)

        self.target_dim = target_dim
        self.pred_length = pred_length
        self.num_flow_layers = num_flow_layers
        self.use_bias = use_bias
        self.hidden_dim = hidden_dim
        self.temperature = temperature


        num_features = self.pred_length * self.target_dim
        conditioning_dim = self.pred_length * self.target_dim # * 2 features + first stage predicitons


        # "all" shares the scaling layer just as "scaler" does; the trailing
        # layer below assumes the shared net exists for both, so bind it for
        # both rather than only for "scaler".
        if shared_layers in ("scaler", "all"):
            shared_scaling_net = RealNVPScalingLayer(num_features, conditioning_dim, hidden_dim)
        else:
            # all layers are not shared
            shared_scaling_net = None

        # Build flow layers
        modules = []
        for i in range(num_flow_layers):
            if shared_scaling_net is not None:
                modules.append(shared_scaling_net)
                modules.append(
                    RealNVPCouplingLayer(
                                    channels = target_dim,
                                    hidden_dim = hidden_dim,
                                    mask=random_mask(target_dim, seed=0 + i),
                                    context_dim=target_dim,
                                    n_layers=2,
                                    kernel_size = pred_length//kernel_factor,
                                    odd_symmetric=odd_symmetric
                                )
                )
            else:
                # no layers shared
                modules.append(RealNVPScalingLayer(num_features, conditioning_dim, hidden_dim))
                modules.append(
                    RealNVPCouplingLayer(
                                    target_dim, hidden_dim,
                                    mask=random_mask(target_dim, seed=0 + i),
                                    context_dim=target_dim,
                                    n_layers=2,
                                    kernel_size = pred_length//kernel_factor,
                                    odd_symmetric=odd_symmetric
                                )
                )

        if shared_scaling_net is not None:
            modules.append(shared_scaling_net)
        else:
            modules.append(RealNVPScalingLayer(num_features, conditioning_dim, hidden_dim))

        self.net = FlowSequential(*modules)
        self.register_buffer("base_dist_mean", torch.zeros((self.pred_length, target_dim )))
        self.register_buffer("base_dist_var", torch.ones((self.pred_length, target_dim)))

    @property
    def base_dist(self):
        return Normal(self.base_dist_mean, self.base_dist_var)

    def log_prob(self, x, cond):
        if self.dequantize:
            x += torch.rand_like(x)
        u, sum_log_abs_det_jacobians = self.forward(x, cond) # sum_log_abs_det_jacobians.shape self.base_dist.log_prob(u).shape
        return torch.sum(self.base_dist.log_prob(u) , dim=[-1, -2])  + sum_log_abs_det_jacobians  # joint likelihood


    def loss(self, x, cond):
        return -self.log_prob(x, cond)

    def sample(self, sample_shape=torch.Size(), cond=None):
        shape = cond.shape[:-2] # could sample from different gaussian per batch item as well.
        u = self.base_dist.sample(shape) * self.temperature
        sample, _ = self.inverse(u, cond)
        return sample

    def inverse(self, u, cond):
        x, log_abs_det_jacobian = self.net.inverse(u, cond)
        if self.scale is not None:
            x *= self.scale
            log_abs_det_jacobian += torch.log(torch.abs(self.scale))
        return x, log_abs_det_jacobian

    def forward(self, x, cond): # no scale
        u, log_abs_det_jacobian = self.net(x, cond)
        return u, log_abs_det_jacobian
