# ---------------------------------------------------------------------------------
# Portions of this file are derived from PatchTST
# - Source: https://github.com/yuqinie98/PatchTST/tree/main
# - Paper: PatchTST: A Time Series is Worth 64 Words: Long-term Forecasting with Transformers
# - License: Apache-2.0

# We thank the authors for their contributions.
# -----
# ----------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional
import numpy as np
from probts.model.forecaster import Forecaster
from probts.utils.visualization import FlowModelVisualizer

from probts.model.nn.arch.SimpleTM.Transformer_Encoder import Encoder, EncoderLayer
from probts.model.nn.arch.SimpleTM.SWTAttention_Family import GeomAttentionLayer, GeomAttention
from probts.model.nn.arch.SimpleTM.Embed import DataEmbedding_inverted
import os
from torch.distributions import Normal

class SimpleTM(Forecaster):
    def __init__(
        self,
        use_norm,
        geomattn_dropout,
        alpha,
        d_model,
        embed,
        dropout,
        factor,
        requires_grad,
        wv,
        m, 
        d_ff,
        activation,
        e_layers,
        save_path = "empty",
        exp_name = "empty",
        loss_fn_name="mse",
        output_attention= False,
        kernel_size =None,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        self.seq_len = self.context_length
        self.pred_len = self.prediction_length
        self.output_attention = output_attention
        self.use_norm = use_norm
        self.geomattn_dropout = geomattn_dropout
        self.alpha = alpha
        self.kernel_size = kernel_size
        self.dec_in = self.target_dim
        self.enc_in = self.target_dim
        self.loss_fn_name = loss_fn_name
        self.visualizer = FlowModelVisualizer()

        self.save_path = f"_plots/{save_path}"
        os.makedirs(self.save_path, exist_ok=True) # create plot save dir

        enc_embedding = DataEmbedding_inverted(self.seq_len, d_model, 
                                               embed, self.freq, dropout)
        self.enc_embedding = enc_embedding

        encoder = Encoder(
            [  
                EncoderLayer(
                    GeomAttentionLayer(
                        GeomAttention(
                            False, factor, attention_dropout=dropout, 
                            output_attention=output_attention, alpha=self.alpha
                        ),
                        d_model, 
                        requires_grad=requires_grad, 
                        wv=wv, 
                        m=m, 
                        d_channel=self.dec_in, 
                        kernel_size=self.kernel_size, 
                        geomattn_dropout=self.geomattn_dropout
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                ) for l in range(e_layers) 
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        self.encoder = encoder

        self.projector_mu = nn.Linear(d_model, self.pred_len, bias=True)
        self.projector_std = nn.Linear(d_model, self.pred_len, bias=True)


        self.epoch = 0
        if self.loss_fn_name == "mse":
            self.loss_fn = nn.MSELoss(reduction='none')
        else:
            self.loss_fn = lambda dist, targets: -dist.log_prob(targets)

    def forward(self, x_enc):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            # x_enc /= stdev
            x_enc = x_enc / stdev

        _, _, N = x_enc.shape

        # Linear Projection             B L N -> B L' (pseudo temporal tokens) N 
        enc_out = self.enc_embedding(x_enc, None) 

        # SimpleTM Layer                B L' N -> B L' N 
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        if self.loss_fn_name == "mse":
            # Output Projection             B L' N -> B H (Horizon) N
            dec_out = self.projector_mu(enc_out).permute(0, 2, 1)[:, :, :N]
            if self.use_norm:
                dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            return dec_out
        
        else: # distributional prediction
            dec_out_mu = self.projector_mu(enc_out).permute(0, 2, 1)[:, :, :N]
            dec_out_std = F.softplus(self.projector_std(enc_out).permute(0, 2, 1)[:, :, :N]) + 1e-5
            if self.use_norm:
                dec_out_mu = dec_out_mu * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                dec_out_mu = dec_out_mu + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                dec_out_std = dec_out_std * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            return Normal(loc=dec_out_mu, scale=dec_out_std)

    
    def loss(self, batch_data):
        inputs = self.get_inputs(batch_data, 'encode')
        dist = self(inputs)
        
        targets = batch_data.future_target_cdf
        loss = self.loss_fn(dist, targets)
        return loss.mean()

    def forecast(self, batch_data, num_samples=None, stage = None, scaler=None):

        x_enc = self.get_inputs(batch_data, 'encode')        
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            # x_enc /= stdev
            x_enc = x_enc / stdev

        _, _, N = x_enc.shape

        # Linear Projection             B L N -> B L' (pseudo temporal tokens) N 
        enc_out = self.enc_embedding(x_enc, None) 

        # SimpleTM Layer                B L' N -> B L' N 
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        if self.loss_fn_name == "mse":
            # Output Projection             B L' N -> B H (Horizon) N
            dec_out = self.projector_mu(enc_out).permute(0, 2, 1)[:, :, :N] 

            if self.use_norm:
                dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))


            ## plot the distribution and forecast.
            with torch.no_grad():
                # Convert to numpy for plotting

                denorm_dec_out = scaler.inverse_transform(dec_out)

                y_true =  batch_data.future_target_cdf
                mse = self.loss_fn(denorm_dec_out, y_true).mean().item()
                print("mse:", mse )

                if stage == "test": ## plotting 

                    # First sample
                    y_true =  batch_data.future_target_cdf[0, :, :].unsqueeze(0).cpu().numpy()  
                    flow_samples_mean = denorm_dec_out[0, :, :].cpu().numpy()

                    # Save visualization
                    self.visualizer.plot_forecasting_results(
                        y_true, flow_samples_mean, None, self.epoch,
                        save_path=f'simpletm_mse_forecast_{self.prediction_length}_{stage}_epoch_{self.epoch:03d}.png'
                    )
                    self.epoch +=1
            return dec_out.unsqueeze(1), mse, mse # add a dimension for number of samples.

        else: # distributional prediction
            dec_out_mu = self.projector_mu(enc_out).permute(0, 2, 1)[:, :, :N]
            dec_out_std = F.softplus(self.projector_std(enc_out).permute(0, 2, 1)[:, :, :N]) + 1e-5

            if self.use_norm:
                dec_out_mu = dec_out_mu * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                dec_out_mu = dec_out_mu + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
                dec_out_std = dec_out_std * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

            ## plot the distribution and forecast.
            with torch.no_grad():
                # Convert to numpy for plotting
                dist  =  Normal(loc=dec_out_mu, scale=dec_out_std)

                forecasts = dist.rsample(sample_shape=(num_samples,)).permute(1, 0, 2, 3)
                

                y_true =  batch_data.future_target_cdf
                n_nll = self.loss(batch_data).mean().item()
                print("nNLL:", n_nll )


                # if stage == "test": ## plotting 

                # ## plot the distribution and forecast.
            
                #     # Convert to numpy for plotting
                #     y_true =  batch_data.future_target_cdf[0, :, :].unsqueeze(0).cpu().numpy()  # First sample
                #     gauss_samples_mean = np.mean(denorm_forecasts[0, :, :, :].cpu().numpy(), axis = 0)
                #     gauss_samples_samples = denorm_forecasts[0, :, :, :].cpu().numpy()
                    

                #     # Save visualization
                #     self.visualizer.plot_forecasting_results(
                #         y_true, gauss_samples_mean, gauss_samples_samples, self.epoch,
                #         save_path=f'simpletm_Gauss_ProbForecast_{self.prediction_length}_{stage}_epoch_{self.epoch:03d}.png'
                #     )

                #     # Save visualization
                #     self.visualizer.plot_forecasting_results(
                #         y_true, gauss_samples_mean, None, self.epoch,
                #         save_path=f'simpletm_Gauss_forecast_{self.prediction_length}_{stage}_epoch_{self.epoch:03d}.png'
                #     )
                #     self.epoch +=1
            return forecasts, 1000, n_nll
        

    def encode(self, x_enc):
        """Runs everything up to (but not including) the projector heads.
        Returns enc_out plus the norm stats needed to denormalize later."""
        means = stdev = None
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev

        N = x_enc.shape[-1]
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        return enc_out, N, means, stdev
