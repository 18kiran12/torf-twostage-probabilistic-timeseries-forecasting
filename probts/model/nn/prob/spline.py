import torch
from torch import Tensor, nn
from torch.distributions import Categorical, Normal
from torch.nn import functional as F

from probts.model.nn.prob.flow_model import FlowModel, FlowSequential
from probts.model.nn.prob.rlspline import unconstrained_rational_quadratic_spline


class NonSymmetricSpline(nn.Module):
    """Plain (non-odd) rational-quadratic spline transform.

    Ablation-only fallback used when `odd_symmetric=False`; no kept config
    sets this. Not the paper's ROSS transform -- see `ROSS` below for the
    odd, sign-preserving version actually used by TORF (Eq. 7-9).
    """

    def __init__(self, num_bins, bound):
        super().__init__()
        self.num_bins = num_bins
        self.bound = bound

    def forward(self, inputs, unnormalized_widths, unnormalized_heights, unnormalized_derivatives, inverse=False):
        outputs, logabsdet = unconstrained_rational_quadratic_spline(
            inputs=inputs,
            unnormalized_widths=unnormalized_widths,
            unnormalized_heights=unnormalized_heights,
            unnormalized_derivatives=unnormalized_derivatives,
            inverse=inverse,
            tail_bound=self.bound,
            min_bin_width=1e-3,
            min_bin_height=1e-3,
            min_derivative=1e-3,
            left=-self.bound,
            right=self.bound,
            bottom=-self.bound,
            top=self.bound,
            enable_identity_init=True,  # enable identity initial transformation
        )
        return outputs, logabsdet


class ROSS(nn.Module):
    """ROSS: Residual Odd Splines (Eq. 7-9).

    v = sgn(u) * S(|u|; phi)   (Eq. 7, forward)
    u = sgn(v) * S^-1(|v|; phi) (Eq. 8, inverse)

    The odd, sign-preserving monotonic rational-quadratic-spline transform:
    apply a standard RQ-spline to the magnitude of the input, then restore
    the original sign. This is what makes the transform odd
    (f(-u) = -f(u), Eq. 4), which in turn guarantees the residual flow's
    predictive mean is exactly zero.
    """

    def __init__(self, num_bins, bound):
        super().__init__()
        self.num_bins = num_bins
        self.bound = bound

    def forward(self, inputs, unnormalized_widths, unnormalized_heights, unnormalized_derivatives, inverse=False):
        signs = torch.sign(inputs)
        signs[signs == 0] = 1.0
        abs_inputs = torch.abs(inputs)

        transformed_abs, logabsdet = unconstrained_rational_quadratic_spline(
            inputs=abs_inputs,
            unnormalized_widths=unnormalized_widths,
            unnormalized_heights=unnormalized_heights,
            unnormalized_derivatives=unnormalized_derivatives,
            inverse=inverse,
            tail_bound=self.bound,
            min_bin_width=1e-3,
            min_bin_height=1e-3,
            min_derivative=1e-3,
            left=0.0,
            right=self.bound,
            bottom=0.0,
            top=self.bound,
            enable_identity_init=True,  # identity transformation
        )

        outputs = transformed_abs * signs
        return outputs, logabsdet


class SplineNet(nn.Module):
    """SplineNet^(k) (Eq. 10): 1D-CNN mapping context F to per-timestep,
    per-channel rational-quadratic-spline parameters Phi = (w_b, h_b, d_b).

    Phi = Conv1D(ReLU(Conv1D(F)))
    """

    def __init__(self, hidden_dim, params_per_channel_perts, in_channels, kernel_size=5):
        super().__init__()

        # To keep 'ts' and 'c' dimensions exactly the same size at the output,
        # we calculate padding dynamically based on the chosen kernel sizes.
        self.D = params_per_channel_perts

        self.spline_param_net = nn.Sequential(
            # Layer 1: Aggregates across both TS and C dimensions
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=hidden_dim,
                kernel_size=kernel_size,
                padding="same",
            ),
            nn.ReLU(),
            # Layer 2: Final projection to D parameters per grid cell
            nn.Conv1d(
                in_channels=hidden_dim,
                out_channels=in_channels * params_per_channel_perts,
                kernel_size=kernel_size,
                padding="same",
            ),
        )
        ## only to restrict to linear initially
        nn.init.zeros_(self.spline_param_net[-1].weight)
        nn.init.zeros_(self.spline_param_net[-1].bias)

    def forward(self, x):
        # Input x shape: (bs, ts, c)
        bs, ts, c = x.shape

        # 1. Conv1d expects (bs, channels, length) -> (bs, c, ts)
        x = x.permute(0, 2, 1)

        # 2. Pass through 1D Conv network -> (bs, c * D, ts)
        # Every step of this conv looks across all channels and neighboring time steps.
        out = self.spline_param_net(x)

        # 3. Reshape and Permute to reach target shape (bs, ts, c, D)
        # First, break the bundled (c * D) dimension apart: (bs, c, D, ts)
        out = out.view(bs, c, self.D, ts)

        # Rearrange axes to match your precise output requirement: (bs, ts, c, D)
        out = out.permute(0, 3, 1, 2)

        return out


class ROSSBlock(nn.Module):
    """One flow block: SplineNet^(k) (Eq. 10) producing Phi, then ROSS (Eq. 7-9)
    applying the odd spline transform. Falls back to `NonSymmetricSpline`
    when `odd_symmetric=False` (ablation-only, no kept config uses this).

    `mlp_network=True` swaps `SplineNet`'s CNN for a plain MLP parameterization
    of Phi -- a second, un-named ablation path with no paper equation of its
    own (no kept config sets this either).
    """

    def __init__(
        self,
        target_dim,
        pred_length,
        num_bins,
        spline_bound,
        use_bias,
        odd_symmetric=True,
        hidden_dim=256,
        layer_num=0,
        kernel_factor=8,
        num_flow_layers=4,
        mlp_network=False,
    ):
        super().__init__()

        self.target_dim = target_dim
        self.pred_length = pred_length
        self.use_bias = use_bias
        self.hidden_dim = hidden_dim
        self.conditioning_dim = self.pred_length * self.target_dim
        self.odd_symmetric = odd_symmetric
        self.layer_num = layer_num
        self.num_flow_layers = num_flow_layers
        self.kernel_factor = kernel_factor
        self.mlp_network = mlp_network

        # Initialize mixing components
        if self.odd_symmetric:
            self.spline_transform = ROSS(num_bins, spline_bound)
        else:
            self.spline_transform = NonSymmetricSpline(num_bins, spline_bound)

        self._build_parameter_networks()

    def _build_parameter_networks(self):
        """Build the network producing Phi = (w_b, h_b, d_b) (Eq. 10)."""

        # Spline parameter network
        self.n_spline_params = (self.spline_transform.num_bins * 2 + (self.spline_transform.num_bins - 1)) * self.conditioning_dim  # width and heights
        # derivatives per target dim self.n_spline_params.shape
        self.params_per_channel_perts = self.n_spline_params // (self.conditioning_dim)

        if self.mlp_network:
            self.n_spline_params = (self.spline_transform.num_bins * 2 + (self.spline_transform.num_bins - 1)) * self.conditioning_dim
            self.spline_param_net = nn.Sequential(
                nn.Linear(self.conditioning_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.n_spline_params),
            )
        else:
            self.spline_param_net = SplineNet(self.params_per_channel_perts // 2, self.params_per_channel_perts, in_channels=self.target_dim, kernel_size=(self.pred_length // self.kernel_factor) + 1)

    def _get_component_parameters(self, conditioning_features):
        """Get Phi from the parameter network (Eq. 10)."""
        batch_size = conditioning_features.size(0)
        if self.mlp_network:
            spline_params = self.spline_param_net(conditioning_features.flatten(-2, -1)).reshape(batch_size, self.pred_length, self.target_dim, -1)
        else:
            spline_params = self.spline_param_net(conditioning_features)
        return spline_params

    def forward(self, z, conditioning_features):
        """Apply single flow layer transformation"""
        num_bins = self.spline_transform.num_bins

        spline_params_reshaped = self._get_component_parameters(conditioning_features)
        unnormalized_widths = spline_params_reshaped[..., :num_bins]
        unnormalized_heights = spline_params_reshaped[..., num_bins : 2 * num_bins]
        unnormalized_derivatives = spline_params_reshaped[..., 2 * num_bins :]

        z, log_det_spline = self.spline_transform(z, unnormalized_widths, unnormalized_heights, unnormalized_derivatives, inverse=False)

        return z, log_det_spline  # elementwise log-det [B, T, C]

    def inverse(self, z, conditioning_features):
        """Apply inverse transformation of single flow layer
        z: (batch_size, pred_length, target_dim)
        conditioning_features: (batch_size*n_samples, pred_length, conditioning_dim)
        """
        num_bins = self.spline_transform.num_bins

        spline_params_reshaped = self._get_component_parameters(conditioning_features)
        unnormalized_widths = spline_params_reshaped[..., :num_bins]
        unnormalized_heights = spline_params_reshaped[..., num_bins : 2 * num_bins]
        unnormalized_derivatives = spline_params_reshaped[..., 2 * num_bins :]

        z, log_det_spline = self.spline_transform(z, unnormalized_widths, unnormalized_heights, unnormalized_derivatives, inverse=True)

        return z, log_det_spline  # elementwise negative log-det [B, T, C] (similar to realnvp)


class LSL(nn.Module):
    """LSL: Linear Scaling Layer (Eq. 11-12), parameterized by ScaleNet (Eq. 13).

    ScaleNet (self.mlp/self.output_layer): a bounded MLP mapping context F to
    the positive per-channel scale S:
        s = exp(a * tanh(MLP(F) / a)), a=5  (Eq. 13)
    LSL itself is the scale-only odd affine transform applied with that scale:
        v = u * s   (Eq. 11, forward)
        u = v / s   (Eq. 12, inverse)
    These two pieces are tightly coupled in the paper (ScaleNet exists only
    to feed LSL) and are kept fused in one module here rather than forced
    apart.
    """

    def __init__(self, num_features, conditioning_dim, hidden_dim=64, num_layers=2):
        super().__init__()
        self.num_features = num_features

        # ScaleNet (Eq. 13): bounded MLP producing the per-channel log-scale.
        layers = []
        current_dim = conditioning_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)
        self.output_layer = nn.Linear(hidden_dim, num_features)

        # CRITICAL: Initialize to zero so it starts as an Identity transform (exp(0)=1)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, z, conditioning_features):
        # ScaleNet (Eq. 13): s = exp(a * tanh(MLP(F)/a))
        h_embb = self.mlp(conditioning_features.permute(0, 2, 1))
        log_scale = self.output_layer(h_embb).permute(0, 2, 1)  # [Batch, num_features]
        log_scale = torch.tanh(log_scale / 5) * 5

        # LSL (Eq. 11): v = u * s
        z = z * torch.exp(log_scale)

        # Elementwise LDJ [B, T, C]
        ldj = log_scale
        return z, ldj

    def inverse(self, z, conditioning_features):
        h_embb = self.mlp(conditioning_features.permute(0, 2, 1))
        log_scale = self.output_layer(h_embb).permute(0, 2, 1)  # [Batch, num_features]
        log_scale = torch.tanh(log_scale / 5) * 5

        # LSL (Eq. 12): u = v / s
        z = z / torch.exp(log_scale)

        # The inverse direction divides by s, so its log-determinant is the
        # negation of the forward one. Matches the sign convention of
        # RNVPFlow.RealNVPCouplingLayer.inverse and
        # rlspline.unconstrained_rational_quadratic_spline(inverse=True).
        ldj = -log_scale
        return z, ldj


class TORFFlow(FlowModel):
    """TORF's Stage-2 flow (Eq. 5, 7-14): the `[LSL, ROSS] x K, LSL` stack
    that transforms the Stage-1 residual into a standard Gaussian.

    `log_prob`/`loss` implement Eq. 14 directly: the NLL of the final
    Gaussian base density minus the accumulated log-determinants of every
    LSL/ROSS layer in the stack.
    """

    def __init__(
        self,
        target_dim,
        f_hidden_size,
        conditional_length,
        dequantize,
        pred_length,
        num_flow_layers,
        num_bins,
        spline_bound,
        use_bias,
        odd_symmetric,
        kernel_factor,
        shared_layers,
        temperature,
        hidden_dim=256,
        mlp_network=False,
    ):
        super().__init__(target_dim, dequantize, pred_length)

        self.target_dim = target_dim
        self.pred_length = pred_length
        self.num_flow_layers = num_flow_layers
        self.use_bias = use_bias
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.conditional_len = conditional_length

        num_features = self.pred_length
        conditioning_dim = self.pred_length

        # LSL (Eq. 11-13) is shared across every block, as in Algorithm 1.
        shared_lsl = LSL(num_features, conditioning_dim, hidden_dim)

        # Build the [LSL, ROSS] x K, LSL stack (Algorithm 1 / Figure 4).
        modules = []
        for i in range(num_flow_layers):
            modules.append(shared_lsl)
            modules.append(
                ROSSBlock(
                    target_dim=target_dim,
                    pred_length=pred_length,
                    num_bins=num_bins,
                    spline_bound=spline_bound,
                    use_bias=use_bias,
                    odd_symmetric=odd_symmetric,
                    hidden_dim=hidden_dim,
                    layer_num=i,
                    kernel_factor=kernel_factor,
                    num_flow_layers=num_flow_layers,
                    mlp_network=mlp_network,
                )
            )
        modules.append(shared_lsl)  # trailing LSL after the final ROSS block

        self.net = FlowSequential(*modules)
        self.register_buffer("base_dist_mean", torch.zeros((self.pred_length, target_dim)))
        self.register_buffer("base_dist_var", torch.ones((self.pred_length, target_dim)))

    @property
    def base_dist(self):
        return Normal(self.base_dist_mean, self.base_dist_var)

    def log_prob(self, x, cond):
        """Eq. 14: L = -log N(U^(K+1);0,I) - sum_layers log|det J|"""
        if self.dequantize:
            x += torch.rand_like(x)
        u, sum_log_abs_det_jacobians = self.forward(x, cond)  # elementwise ldj [B, T, C]
        return torch.sum(self.base_dist.log_prob(u) + sum_log_abs_det_jacobians, dim=[-1, -2])  # joint likelihood

    def loss(self, x, cond):
        return -self.log_prob(x, cond)

    def sample(self, sample_shape=torch.Size(), cond=None):
        shape = cond.shape[:-2]  # could sample from different gaussian per batch item as well.
        u = self.base_dist.sample(shape) * self.temperature
        sample, _ = self.inverse(u, cond)
        return sample

    def inverse(self, u, cond):
        x, log_abs_det_jacobian = self.net.inverse(u, cond)
        if self.scale is not None:
            x *= self.scale
            log_abs_det_jacobian += torch.log(torch.abs(self.scale))
        return x, log_abs_det_jacobian

    def forward(self, x, cond):  # no scale
        u, log_abs_det_jacobian = self.net(x, cond)
        return u, log_abs_det_jacobian


class TORFMixtureFlow(FlowModel):
    """TORF-Mixture (Appendix I, Eq. 26-30): mixture of M independent
    TORFFlow flows, mixed per random variable.

    Same interface as TORFFlow (forward / inverse / log_prob / loss / sample).
    A 2-layer MLP weight net produces softmax weights pi^(i) over the M
    components for every random variable x[t, c] ([B, M, T, C]), floored by
    min_weight (Eq. 27). log_prob is the exact mixture likelihood (Eq. 29):
    per variable, logsumexp_i(log pi_i + log N(f_i(x - beta_i)) + log|det J_i|)
    -- exact because every transform in TORFFlow is elementwise (diagonal
    Jacobian). Sampling draws a component per random variable from the
    categorical induced by the weights. forward / inverse are the
    weight-averaged transforms, kept for interface parity; the density does
    not use them. Each component gets a conditional shift beta^(i) on the
    x's (2-layer MLP), centered (Eq. 28) so that the weighted sum of the
    shifts is always 0 for every variable (Eq. 15/30: mean-preservation
    holds regardless of weights/shapes).
    """

    def __init__(
        self,
        target_dim,
        f_hidden_size,
        conditional_length,
        dequantize,
        pred_length,
        num_flow_layers,
        num_bins,
        spline_bound,
        use_bias,
        odd_symmetric,
        kernel_factor,
        shared_layers,
        temperature,
        hidden_dim=64,
        num_components=3,
        min_weight=0.05,
    ):
        super().__init__(target_dim, dequantize, pred_length)

        assert min_weight * num_components < 1.0, "min_weight must be smaller than 1/num_components"

        self.target_dim = target_dim
        self.pred_length = pred_length
        self.temperature = temperature
        self.num_components = num_components
        self.min_weight = min_weight

        self.backbones = nn.ModuleList(
            [
                TORFFlow(
                    target_dim=target_dim,
                    f_hidden_size=f_hidden_size,
                    conditional_length=conditional_length,
                    dequantize=False,  # dequantization is applied once in self.log_prob
                    pred_length=pred_length,
                    num_flow_layers=num_flow_layers,
                    num_bins=num_bins,
                    spline_bound=spline_bound,
                    use_bias=use_bias,
                    odd_symmetric=odd_symmetric,
                    kernel_factor=kernel_factor,
                    shared_layers=shared_layers,
                    temperature=temperature,
                    hidden_dim=hidden_dim,
                )
                for _ in range(num_components)
            ]
        )

        # per-variable mixture weights pi^(i) (Eq. 27): 2-layer MLP -> one categorical per x[t, c]
        self.weight_hidden = nn.Sequential(
            nn.Linear(pred_length, hidden_dim),
            nn.ReLU(),
        )
        self.weight_out = nn.Linear(hidden_dim, num_components * pred_length)

        # per-component conditional shift beta^(i) on the x's
        self.bias_hidden = nn.Sequential(
            nn.Linear(pred_length, hidden_dim),
            nn.ReLU(),
        )
        self.bias_out = nn.Linear(hidden_dim, num_components * pred_length)
        nn.init.zeros_(self.bias_out.weight)
        nn.init.zeros_(self.bias_out.bias)

    @property
    def base_dist(self):
        return Normal(self.base_dist_mean, self.base_dist_var)

    def _get_weights(self, cond):
        """cond: [B, T, C] -> pi^(i): weights [B, M, T, C] (Eq. 27), one
        categorical per random variable, every weight >= min_weight"""
        B, T, C = cond.shape
        h = self.weight_hidden(cond.permute(0, 2, 1))  # [B, C, hidden]
        logits = self.weight_out(h).view(B, C, self.num_components, T)  # [B, C, M, T]
        logits = logits.permute(0, 2, 3, 1)  # [B, M, T, C]
        weights = F.softmax(logits, dim=1)
        return (1.0 - self.num_components * self.min_weight) * weights + self.min_weight

    def _get_biases(self, cond, weights):
        """cond: [B, T, C], weights: [B, M, T, C] -> beta^(i): biases [B, M, T, C],
        centered (Eq. 28) so that sum_i weights_i * bias_i == 0 for every x position"""
        B, T, C = cond.shape
        h = self.bias_hidden(cond.permute(0, 2, 1))  # [B, C, hidden]
        biases = self.bias_out(h).view(B, C, self.num_components, T)  # [B, C, M, T]
        biases = biases.permute(0, 2, 3, 1)  # [B, M, T, C]
        weighted_mean = (weights * biases).sum(dim=1, keepdim=True)
        return biases - weighted_mean

    def forward(self, x, cond):
        """Weight-averaged transform (elementwise). Kept for interface parity;
        the mixture density in log_prob does not use it."""
        weights = self._get_weights(cond)  # [B, M, T, C]
        biases = self._get_biases(cond, weights)  # [B, M, T, C]

        u = torch.zeros_like(x)
        log_abs_det_jacobian = torch.zeros_like(x)
        for i, backbone in enumerate(self.backbones):
            u_i, ldj_i = backbone(x - biases[:, i], cond)  # ldj_i: [B, T, C]
            u = u + weights[:, i] * u_i
            log_abs_det_jacobian = log_abs_det_jacobian + weights[:, i] * ldj_i
        return u, log_abs_det_jacobian

    def inverse(self, u, cond):
        weights = self._get_weights(cond)
        biases = self._get_biases(cond, weights)

        x = torch.zeros_like(u)
        log_abs_det_jacobian = torch.zeros_like(u)
        for i, backbone in enumerate(self.backbones):
            x_i, ldj_i = backbone.inverse(u, cond)
            x = x + weights[:, i] * (x_i + biases[:, i])
            log_abs_det_jacobian = log_abs_det_jacobian + weights[:, i] * ldj_i
        if self.scale is not None:
            x *= self.scale
            log_abs_det_jacobian += torch.log(torch.abs(self.scale))
        return x, log_abs_det_jacobian

    def log_prob(self, x, cond):
        """Eq. 29: exact mixture likelihood, per random variable:
        log p(x[t,c]) = logsumexp_i( log pi_i + log N(f_i(x - beta_i)) + log|det J_i| )
        Exact because every transform in TORFFlow is elementwise."""
        if self.dequantize:
            x += torch.rand_like(x)
        weights = self._get_weights(cond)  # [B, M, T, C]
        biases = self._get_biases(cond, weights)  # [B, M, T, C]

        component_log_probs = []
        for i, backbone in enumerate(self.backbones):
            u_i, ldj_i = backbone(x - biases[:, i], cond)  # ldj_i: [B, T, C]
            component_log_probs.append(torch.log(weights[:, i]) + self.base_dist.log_prob(u_i) + ldj_i)
        log_prob = torch.logsumexp(torch.stack(component_log_probs, dim=1), dim=1)  # [B, T, C]
        return log_prob.sum(dim=[-1, -2])

    def loss(self, x, cond):
        return -self.log_prob(x, cond)

    def sample(self, sample_shape=torch.Size(), cond=None):
        weights = self._get_weights(cond)  # [B, M, T, C]
        biases = self._get_biases(cond, weights)  # [B, M, T, C]

        shape = cond.shape[:-2]
        u = self.base_dist.sample(shape) * self.temperature

        # every component transform is elementwise, so computing all inverses and
        # gathering per random variable is exact
        xs = torch.stack([backbone.inverse(u, cond)[0] for backbone in self.backbones], dim=1) + biases  # [B, M, T, C]
        components = Categorical(probs=weights.permute(0, 2, 3, 1)).sample()  # [B, T, C]
        samples = torch.gather(xs, 1, components.unsqueeze(1)).squeeze(1)  # [B, T, C]
        if self.scale is not None:
            samples *= self.scale
        return samples
