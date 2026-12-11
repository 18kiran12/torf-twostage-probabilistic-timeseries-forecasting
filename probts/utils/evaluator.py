import numpy as np
from .metrics import *
import scoringrules as sr

class Evaluator:
    
    def __init__(self, quantiles_num=10, smooth=False):
        self.quantiles = (1.0 * np.arange(quantiles_num) / quantiles_num)[1:]
        self.ignore_invalid_values = True
        self.smooth = smooth

    def loss_name(self, q):
        return f"QuantileLoss[{q}]"

    def weighted_loss_name(self, q):
        return f"wQuantileLoss[{q}]"

    def get_energy_score(self, targets, forecasts):
        # targets.shape (1, 24, 7), forecasts.shape (1, 100, 24, 7)
        # The score is normalized by the horizon H so that values are
        # comparable across prediction lengths (see the Energy Score
        # definition in the paper's appendix).
        horizon = targets.shape[1]
        if len(forecasts.shape) == 4:
            forecasts_reordered = np.transpose(forecasts, (0, 2, 3, 1))
            batch_size, _, _, num_samples = forecasts_reordered.shape

        else:
            # sum metrics summed over the time steps
            forecasts_reordered = np.transpose(forecasts, (0, 2, 1)) 
            batch_size, _, num_samples = forecasts_reordered.shape

        es_forecasts = forecasts_reordered.reshape(batch_size, -1, num_samples)
        es_targets = targets.data.reshape(batch_size, -1)
        # es_forecasts.shape (1, 168, 100), es_targets.shape (1, 168)
        es_values = sr.energy_score(es_targets, es_forecasts,  v_axis=1, m_axis=2)

        return np.mean(es_values) / horizon

    def coverage_name(self, q):
        return f"Coverage[{q}]"

    def get_sequence_metrics(self, targets, forecasts, NLL=None, n_NLL=None, seasonal_error=None, samples_dim=1,loss_weights=None,point_forecasts=None):
        mean_forecasts = forecasts.mean(axis=samples_dim)
        median_forecasts = np.quantile(forecasts, 0.5, axis=samples_dim)

        # ND (= NMAE in the paper) is an error of the *point* forecast. When the
        # forecaster supplies an analytic point forecast -- for TORF, the frozen
        # Stage-1 mean Y_hat, which the odd flow preserves exactly -- use it
        # directly instead of a Monte-Carlo summary of the samples. Forecasters
        # that do not expose one fall back to the sample median as before.
        if point_forecasts is None:
            point_forecasts = median_forecasts

        energy_score = self.get_energy_score(targets, forecasts)

        metrics = {
            "MSE": mse(targets, mean_forecasts),
            "abs_error": abs_error(targets, point_forecasts),
            "abs_target_sum": abs_target_sum(targets),
            "abs_target_mean": abs_target_mean(targets),
            "MAPE": mape(targets, median_forecasts),
            "sMAPE": smape(targets, median_forecasts),
            "NLL" : NLL,
            "nNLL" : n_NLL,
            "ES": energy_score
        }
        
        if seasonal_error is not None:
            metrics["MASE"] = mase(targets, median_forecasts, seasonal_error)
        
        metrics["RMSE"] = np.sqrt(metrics["MSE"])
        metrics["NRMSE"] = metrics["RMSE"] / metrics["abs_target_mean"]
        metrics["ND"] = metrics["abs_error"] / metrics["abs_target_sum"]
        
        # calculate weighted loss
        if loss_weights is not None:
            nd = np.abs(targets - point_forecasts) / np.sum(np.abs(targets), axis=(1, 2))
            loss_weights = loss_weights.detach().unsqueeze(0).unsqueeze(-1).numpy()
            weighted_ND = loss_weights * nd
            metrics['weighted_ND'] = np.sum(weighted_ND)
        else:
            metrics['weighted_ND'] = metrics["ND"]

        for q in self.quantiles:
            q_forecasts = np.quantile(forecasts, q, axis=samples_dim)
            metrics[self.loss_name(q)] = quantile_loss(targets, q_forecasts, q)
            metrics[self.weighted_loss_name(q)] = \
                metrics[self.loss_name(q)] / metrics["abs_target_sum"]
            metrics[self.coverage_name(q)] = coverage(targets, q_forecasts)
        
        metrics["mean_absolute_QuantileLoss"] = np.mean(
            [metrics[self.loss_name(q)] for q in self.quantiles]
        )
        metrics["CRPS"] = np.mean(
            [metrics[self.weighted_loss_name(q)] for q in self.quantiles]
        )
        metrics["MAE_Coverage"] = np.mean(
            [
                np.abs(metrics[self.coverage_name(q)] - np.array([q]))
                for q in self.quantiles
            ]
        )
        return metrics

    def get_metrics(self, targets, forecasts, NLL=None, n_NLL = None, seasonal_error=None, samples_dim=1, loss_weights=None, point_forecasts=None):
        metrics = {}
        seq_metrics = {}

        # Calculate metrics for each sequence
        for i in range(targets.shape[0]):
            single_seq_metrics = self.get_sequence_metrics(
                np.expand_dims(targets[i], axis=0),
                np.expand_dims(forecasts[i], axis=0),
                NLL,
                n_NLL,
                np.expand_dims(seasonal_error[i], axis=0) if seasonal_error is not None else None,
                samples_dim,
                loss_weights,
                np.expand_dims(point_forecasts[i], axis=0) if point_forecasts is not None else None
            )
            for metric_name, metric_value in single_seq_metrics.items():
                if metric_name not in seq_metrics:
                    seq_metrics[metric_name] = []
                seq_metrics[metric_name].append(metric_value)
        
        for metric_name, metric_values in seq_metrics.items():
            metrics[metric_name] = np.mean(metric_values)
        return metrics

    @property
    def selected_metrics(self):
        return [ "ND",'weighted_ND', 'CRPS', "NRMSE", "MSE", "MASE", "NLL", "nNLL", "ES"]

    def __call__(self, targets, forecasts, NLL, n_NLL, past_data, freq, loss_weights=None, point_forecasts=None):
        """

        Parameters
        ----------
        targets
            groundtruth in (batch_size, prediction_length, target_dim)
        forecasts
            forecasts in (batch_size, num_samples, prediction_length, target_dim)
        point_forecasts
            optional analytic point forecast in
            (batch_size, prediction_length, target_dim). When given it is used
            for ND/NMAE instead of the sample median.
        Returns
        -------
        Dict[String, float]
            metrics
        """
        targets = targets.cpu().detach().numpy()
        forecasts = forecasts.cpu().detach().numpy()
        past_data = past_data.cpu().detach().numpy()
        if point_forecasts is not None:
            point_forecasts = point_forecasts.cpu().detach().numpy()
        if self.ignore_invalid_values:
            targets = np.ma.masked_invalid(targets)
            forecasts = np.ma.masked_invalid(forecasts)
            if point_forecasts is not None:
                point_forecasts = np.ma.masked_invalid(point_forecasts)

        seasonal_error = calculate_seasonal_error(past_data, freq)

        metrics = self.get_metrics(targets, forecasts, NLL=NLL, n_NLL=n_NLL, seasonal_error=seasonal_error, samples_dim=1, loss_weights=loss_weights, point_forecasts=point_forecasts)
        metrics_sum = self.get_metrics(targets.sum(axis=-1), forecasts.sum(axis=-1), NLL=NLL, n_NLL=n_NLL, samples_dim=1, point_forecasts=point_forecasts.sum(axis=-1) if point_forecasts is not None else None)
        
        # select output metrics
        output_metrics = dict()
        for k in self.selected_metrics:
            output_metrics[k] = metrics[k]
            if k in metrics_sum:
                output_metrics[f"{k}-Sum"] = metrics_sum[k]
        return output_metrics