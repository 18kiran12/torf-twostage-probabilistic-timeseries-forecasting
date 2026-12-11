# ---------------------------------------------------------------------------------
# Portions of this file are derived from PyTorch-TS
# - Source: https://github.com/zalandoresearch/pytorch-ts
# - Paper: Multi-variate Probabilistic Time Series Forecasting via Conditioned Normalizing Flows
# - License: MIT, Apache-2.0 license
# We thank the authors for their contributions.
# ---------------------------------------------------------------------------------
#
# TORF: Two-stage Odd Residual Flows for Mean-Preserving Probabilistic
# Time Series Forecasting.
#
# Stage 1 (frozen): any point forecaster f_theta1 supplies the conditional
# mean Y_hat = f_theta1(X).
# Stage 2 (this module): a conditional normalizing flow p_theta2 models the
# residual epsilon = Y - Y_hat, constructed so E[epsilon | X] = 0 exactly
# (Eq. 4, the odd-flow constraint underlying LSL & ROSS).
#
# Eq. 5:  p_hat(Y|X) = p_theta2(Y - f_theta1(X) | X)

import copy
import os

import torch
import torch.nn as nn
import yaml

from probts.model.forecaster import Forecaster
from probts.model.forecaster.point_forecaster import SimpleTM
from probts.model.nn.prob.RNVPFlow import RealNVPFlow
from probts.model.nn.prob.spline import TORFFlow, TORFMixtureFlow
from probts.utils import find_best_epoch, init_class_helper, repeat


class ContextEmbedding(nn.Module):
    """
    Eq. 6: F = W . sg[enc(X; theta1)] + b

    Reuses the frozen Stage-1 encoder but attaches a fresh, trainable
    linear head (a deep copy of the frozen model's own `projector_mu`)
    so the conditioning context F can adapt to the flow's needs without
    disturbing the learned Stage-1 encoder. The stop-gradient sg[.] is
    realized by freezing `conditioning_encoder_base` and running it
    under `torch.no_grad()` in `forward`.
    """

    def __init__(self, pretrained_model, prediction_length, freq=None, target_dim=None, context_length=None):
        super().__init__()
        self.prediction_length = prediction_length

        if pretrained_model:
            # Frozen Stage-1 model: enc(X; theta1) in Eq. 6.
            self.conditioning_encoder_base = pretrained_model
            for param in self.conditioning_encoder_base.parameters():
                param.requires_grad = False
            self.conditioning_encoder_base.eval()

            if not hasattr(self.conditioning_encoder_base, "projector_mu"):
                raise AttributeError("The loaded base model does not have a 'projector_mu' attribute.")

            # Trainable duplicate head: W, b in Eq. 6.
            self.projector_mu = copy.deepcopy(self.conditioning_encoder_base.projector_mu)
            for param in self.projector_mu.parameters():
                param.requires_grad = True
            self.projector_std = None

        else:  # direct prediction: no Stage-1 model, bypasses Eq. 5-6 entirely
            self.conditioning_encoder_base = SimpleTM(
                use_norm=True,
                geomattn_dropout=0.24410206642654572,
                alpha=0.019175602587081054,
                d_model=128,
                embed="timeF",
                dropout=0.20091060992700982,
                factor=1,
                requires_grad=True,
                wv="db1",
                m=3,
                d_ff=16,
                activation="gelu",
                e_layers=1,
                prediction_length=prediction_length,
                freq=freq,
                target_dim=target_dim,
                context_length=context_length,
            )
            self.projector_mu = self.conditioning_encoder_base.projector_mu
            self.projector_std = None

    def forward(self, x):
        # sg[enc(X; theta1)]: frozen encoder run under no_grad.
        with torch.no_grad():
            enc_out, N, means, stdev = self.conditioning_encoder_base.encode(x)

        # F = W . sg[enc(X;theta1)] + b  (Eq. 6)
        features = self.projector_mu(enc_out).permute(0, 2, 1)[:, :, :N]
        return features


class TORF(Forecaster):
    """
    Two-stage Odd Residual Flows (TORF).

    Stage 1 (frozen): f_theta1, e.g. SimpleTM, supplies Y_hat = f_theta1(X).
    Stage 2 (trained here): a conditional flow over the residual
    epsilon = Y - Y_hat, built from a `[LSL, ROSS] x K, LSL` stack
    (see probts/model/nn/prob/spline.py: TORFFlow), so that
    E[epsilon|X] = 0 by construction.

    `flow_type` selects among the three variants kept in this codebase:
      - "spline":        TORFFlow        - the base TORF model (Eq. 7-14)
      - "mix_of_spline": TORFMixtureFlow - TORF-Mixture (Eq. 26-30)
      - "realNVP":       RealNVPFlow     - ablation baseline ("w RealNVP"):
                          ROSS replaced by an unrestricted affine coupling
    """

    def __init__(
        self,
        # Flow model parameters
        num_flow_layers: int = 8,
        num_bins: int = 10,
        spline_bound: float = 5.0,
        use_bias: bool = False,
        # Conditioning encoder parameters
        is_residual_prediction: bool = True,
        first_stage_trained_path: str = "first_stage_checkpoints/14_otherdatasets_mse_simpletm_best/ettm1_SimpleTM_mse_CTX96_PRED96_seed0_mse",
        odd_symmetric: bool = True,
        save_path: str = "results/torf",
        flow_type: str = "spline",
        loss_fn_name: str = "flow",
        exp_name: str = "empty",
        # Flow component MLP parameters
        flow_hidden_dim: int = 256,
        dequantize: bool = False,
        shared_layers: str = "none",
        temperature: float = 1.0,
        kernel_factor: int = 8,
        # TORF-Mixture params (Eq. 26-30)
        num_components: int = 3,
        min_weight: float = 0.05,
        # SimpleTM params (only used by the direct-prediction fallback encoder)
        dropout: float = 0.2,
        geomattn_dropout: float = 0.0,
        alpha: float = 1.0,
        d_model: int = 32,
        wv: str = "db1",
        mlp_network: bool = False,  # spline-parameter net: SplineNet (CNN) vs MLP
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.autoregressive = False

        self.num_flow_layers = num_flow_layers
        self.num_bins = num_bins
        self.spline_bound = spline_bound
        self.use_bias = use_bias
        self.flow_hidden_dim = flow_hidden_dim
        self.odd_symmetric = odd_symmetric
        self.flow_type = flow_type
        self.exp_name = exp_name

        # Stage-1 model bookkeeping
        self.is_residual_prediction = is_residual_prediction
        self.first_stage_config = f"{first_stage_trained_path}/logs/{first_stage_trained_path.split('/')[-1]}/fit/config.yaml"
        self.first_stage_checkpoint_path = f"{first_stage_trained_path}/ckpt/"

        if self.is_residual_prediction:
            # Loads and freezes f_theta1 (Stage 1). See `load_model` below.
            self.first_stage_model = self.load_model(pretrained=True, freeze=True)
            self.conditioning_encoder = ContextEmbedding(self.first_stage_model, self.prediction_length)
        else:
            # Direct-prediction ablation: no Stage-1 model, learn a global
            # mean `self.bias` instead of Y_hat. Bypasses Eq. 5-6.
            self.first_stage_model = None
            self.conditioning_encoder = ContextEmbedding(
                self.first_stage_model,
                self.prediction_length,
                freq=self.freq,
                target_dim=self.target_dim,
                context_length=self.context_length,
            )
            self.use_bias = True
            self.bias = nn.Parameter(torch.zeros(self.prediction_length, self.target_dim))

        # Stage-2 flow: the K-block [LSL, ROSS] x K, LSL stack (Eq. 7-14),
        # or one of the two kept variants.
        if self.flow_type == "spline":
            self.flow_model = TORFFlow(
                target_dim=self.target_dim,
                f_hidden_size=self.flow_hidden_dim,
                conditional_length=self.context_length,
                dequantize=dequantize,
                pred_length=self.prediction_length,
                num_flow_layers=self.num_flow_layers,
                num_bins=self.num_bins,
                spline_bound=self.spline_bound,
                use_bias=self.use_bias,
                odd_symmetric=odd_symmetric,
                kernel_factor=kernel_factor,
                shared_layers=shared_layers,
                temperature=temperature,
                hidden_dim=self.flow_hidden_dim,
                mlp_network=mlp_network,
            )
        elif self.flow_type == "mix_of_spline":
            # TORF-Mixture (Eq. 26-30): M independent [LSL,ROSS] flows, each
            # with its own zero-centered shift beta^(i) and weight pi^(i),
            # lifting the base model's symmetry assumption while still
            # exactly preserving E[epsilon|X] = 0.
            self.flow_model = TORFMixtureFlow(
                target_dim=self.target_dim,
                f_hidden_size=self.flow_hidden_dim,
                conditional_length=self.context_length,
                dequantize=dequantize,
                pred_length=self.prediction_length,
                num_flow_layers=self.num_flow_layers,
                num_bins=self.num_bins,
                spline_bound=self.spline_bound,
                use_bias=self.use_bias,
                odd_symmetric=odd_symmetric,
                kernel_factor=kernel_factor,
                shared_layers=shared_layers,
                temperature=temperature,
                hidden_dim=64,
                num_components=num_components,
                min_weight=min_weight,
            )
        elif self.flow_type == "realNVP":
            # Ablation baseline ("w RealNVP" in the paper): ROSS replaced by
            # an unrestricted affine coupling. No paper equation number.
            self.flow_model = RealNVPFlow(
                target_dim=self.target_dim,
                f_hidden_size=self.flow_hidden_dim,
                conditional_length=self.context_length,
                dequantize=dequantize,
                pred_length=self.prediction_length,
                num_flow_layers=self.num_flow_layers,
                use_bias=self.use_bias,
                odd_symmetric=odd_symmetric,
                kernel_factor=kernel_factor,
                shared_layers=shared_layers,
                temperature=temperature,
                hidden_dim=self.flow_hidden_dim,
            )
        else:
            raise ValueError(f"Unknown flow_type: {self.flow_type!r}. Expected 'spline', 'mix_of_spline', or 'realNVP'.")

        self.save_path = save_path
        os.makedirs(self.save_path, exist_ok=True)

    def train(self, mode: bool = True):
        """Keep the frozen Stage-1 model in eval mode.

        Lightning calls `.train()` on the whole module at the start of fitting,
        which recursively re-enables train mode -- and therefore dropout -- on
        the frozen Stage-1 model. That would make Y_hat, the conditioning
        context F (Eq. 6) and hence the residual target Y - Y_hat stochastic
        during Stage-2 training, contradicting "with theta_1 frozen". Stage 1
        is frozen, so it must stay deterministic.

        Only applies when a pretrained Stage-1 model is in use; the
        direct-prediction ablation (`is_residual_prediction=False`) builds its
        own *trainable* encoder, which must follow the usual train/eval cycle.
        `conditioning_encoder.conditioning_encoder_base` is the same object as
        `first_stage_model`, so this covers both uses.
        """
        super().train(mode)
        if self.is_residual_prediction and self.first_stage_model is not None:
            self.first_stage_model.eval()
        return self

    def load_model(self, pretrained=True, freeze=True):
        """Loads f_theta1 (Stage 1) from a first-stage training run's config + checkpoint."""
        if not os.path.isfile(self.first_stage_config):
            raise FileNotFoundError(
                f"Stage-1 config not found:\n    {self.first_stage_config}\n\n"
                "TORF needs a pretrained Stage-1 checkpoint directory laid out as\n"
                "    <path>/ckpt/epoch=*-val_ND=*.ckpt\n"
                "    <path>/logs/<basename of path>/fit/config.yaml\n"
                "(the log directory must be named exactly like the checkpoint "
                "directory).\n\n"
                "This repository ships only the ETTm1 long-term Stage-1 checkpoint:\n"
                "    first_stage_checkpoints/14_otherdatasets_mse_simpletm_best/"
                "ettm1_SimpleTM_mse_CTX96_PRED96_seed0_mse\n\n"
                "For any other dataset or horizon, train Stage 1 first (see "
                "'Training your own Stage-1 model' in the README), then pass\n"
                "    --model.forecaster.init_args.first_stage_trained_path <path>"
            )
        with open(self.first_stage_config, "r") as file:
            config = yaml.safe_load(file)
        model_class = init_class_helper(config["model"]["forecaster"]["class_path"])
        first_stage_model = model_class(
            **config["model"]["forecaster"]["init_args"],
            target_dim=self.target_dim,
            context_length=self.context_length,
            prediction_length=self.prediction_length,
            freq=self.freq,
        )

        if pretrained:
            best_epoch, ckpt = find_best_epoch(self.first_stage_checkpoint_path, pattern_=r"val_ND=([0-9]*\.[0-9]+)")
            checkpoint = torch.load(self.first_stage_checkpoint_path + "/" + ckpt, map_location=lambda storage, loc: storage, weights_only=False)
            new_state_dict = {key.replace("forecaster.", ""): value for key, value in checkpoint["state_dict"].items()}
            first_stage_model.load_state_dict(new_state_dict)
            if freeze:
                for param in first_stage_model.parameters():
                    param.requires_grad = False
            first_stage_model.projector_std = None  # trained for MSE, not NLL; frees memory
        return first_stage_model

    def loss(self, batch_data):
        """Eq. 14: Stage-2 training loss = NLL of the residual under the flow."""
        inputs = self.get_inputs(batch_data, mode="encode")

        if self.is_residual_prediction:
            first_stage_prediction_mean = self.first_stage_model(inputs)  # Y_hat = f_theta1(X)
        else:
            first_stage_prediction_mean = torch.zeros_like(batch_data.future_target_cdf[:, : self.max_prediction_length, :]) + self.bias

        # epsilon = Y - Y_hat (Algorithm 1, line 3: U^(0))
        target = batch_data.future_target_cdf[:, : self.max_prediction_length, :] - first_stage_prediction_mean

        conditioning_features = self.conditioning_encoder(inputs)  # F (Eq. 6)
        flow_loss = self.flow_model.loss(target, conditioning_features).mean()  # Eq. 14
        return flow_loss

    def forecast(self, batch_data, num_samples=None, stage=None, scaler=None):
        """Samples from p_hat(Y|X) = Y_hat + epsilon_hat, epsilon_hat ~ p_theta2(epsilon|X) (Eq. 5)."""
        self.flow_model.eval()
        if num_samples is None:
            num_samples = 100

        inputs = self.get_inputs(batch_data, mode="encode")

        if self.is_residual_prediction:
            first_stage_prediction_mean = self.first_stage_model(inputs)
        else:
            first_stage_prediction_mean = torch.zeros_like(batch_data.future_target_cdf[:, : self.max_prediction_length, :]) + self.bias

        conditioning_features = self.conditioning_encoder(inputs)

        # Analytic point forecast. Every transform in the stack (LSL, and ROSS
        # when `odd_symmetric`) is strictly odd, so E[epsilon|X] = 0 holds by
        # construction and Y_hat is *exactly* the predictive mean -- no
        # sampling required (Eq. 5). The evaluator picks this up for ND/NMAE.
        # For the non-odd ablations ("w Spline", "w RealNVP") the residual mean
        # is not zero, so Y_hat is not the predictive mean; there we expose
        # nothing and the evaluator falls back to the sample median.
        if self.odd_symmetric:
            self.analytic_point_forecast = first_stage_prediction_mean.detach()
        else:
            self.analytic_point_forecast = None

        batch_size = inputs.shape[0]
        repeated_first_stage_prediction_mean = repeat(first_stage_prediction_mean, num_samples, dim=0)
        repeated_conditioning_features = repeat(conditioning_features, num_samples, dim=0)

        # epsilon_hat ~ p_theta2(epsilon|X): inverse flow direction (Figure 4, dashed path).
        repeated_flow_samples = self.flow_model.sample(cond=repeated_conditioning_features)

        # Y_hat_sample = Y_hat + epsilon_hat (Eq. 5)
        forecasts = (repeated_flow_samples + repeated_first_stage_prediction_mean).view(batch_size, num_samples, self.max_prediction_length, self.target_dim)

        with torch.no_grad():
            target = scaler.transform(batch_data.future_target_cdf[:, : self.max_prediction_length, :]) - first_stage_prediction_mean
            n_nll_loss = self.flow_model.loss(target, conditioning_features).mean().item()
            nll_loss = (self.flow_model.loss(target, conditioning_features) - torch.sum(torch.log(scaler.scale) * self.max_prediction_length)).mean().item()

        return forecasts, nll_loss, n_nll_loss
