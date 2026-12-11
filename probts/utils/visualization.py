
# =============================================================================
# File: visualization.py
# Plotting and visualization utilities
# =============================================================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class FlowModelVisualizer:
    """Visualization utilities for the flow model"""
    
    # def __init__(self):
        # self.config = config
    
    def plot_forecasting_results(self, y_true, flow_mean, flow_pred, epoch, 
                                save_path='flow_forecast_epoch_{}.png'):
        """Plot flow-based forecasting results"""
        
        # Select 5 random channels
        n_channels = y_true.shape[-1]
        np.random.seed(42)
        selected_channels = np.random.choice(n_channels, size=min(4, n_channels), replace=False)
        
        # Flow-based Forecast Plot (show uncertainty)
        if flow_pred is not None:
                self._plot_flow_forecast(y_true, flow_mean, flow_pred, selected_channels,
                                save_path)
        else:
                self._plot_mse_forecast(y_true, flow_mean,  selected_channels,
                                save_path)
    

    def _plot_mse_forecast(self, y_true, flow_mean, selected_channels, save_path):
        """
        Plot flow-based forecast with uncertainty bands 
        """
        sns.set_style("whitegrid")
        plt.rcParams.update({'font.size': 18})

        # Create a 3x2 grid to accommodate the 5 channel plots and 1 distribution plot
        fig, axes = plt.subplots(4, 1, figsize=(8, 12))
        axes = axes.flatten()
        
        # --- Part 1: Plot Time-Series Forecasts for each channel ---
        
        # Calculate statistics from flow samples for time-series plots

        first_stage_mean = flow_mean  # Mean over samples
        
        for idx, channel in enumerate(selected_channels):
            ax = axes[idx]
            
            time_steps = np.arange(y_true.shape[1])
            
            # Plot true values
            ax.plot(time_steps, y_true[0, :, channel], label='True', #  y_true[0, :, channel].shape 96,
                    color='dodgerblue', linewidth=3, alpha=0.9) 
            
            # Plot flow mean forecast
            ax.plot(time_steps, first_stage_mean[:, channel], label='First Stage', # first_stage_mean[:, channel].shape 96,
                    color='green', linestyle='-.', linewidth=2, alpha=0.8)
            
            # # Plot uncertainty band (80% confidence interval)
            # ax.fill_between(time_steps, flow_p10[:, channel], flow_p90[:, channel],
            #                 color='tomato', alpha=0.3, label='80% CI')
            
            ax.set_title(f'Channel {channel}', fontsize=14, fontweight='bold')
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Value')
            ## Set the y-axis limit
            # max_value = np.max(flow_mean)
            # min_value = np.min(flow_mean)
            # if max_value < 30:
            #     # Allow the y-axis to be dynamic, based on the data's maximum value
            #     ax.set_ylim(bottom=min_value - 5, top=max_value + 5) 
            # else:
            #     # Limit the y-axis to 30 if the data's maximum exceeds it
            #     ax.set_ylim(bottom=-30, top=30) 
            if idx == 0:
                ax.legend()
            ax.grid(True, alpha=0.3)
            
            mse_first_stage = np.mean((y_true[0, :, channel] - first_stage_mean[:, channel])**2)
            
            stats_text = f'MSE_model {mse_first_stage:.4f}'
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                    verticalalignment='top', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
        plt.suptitle("Forecast and True values", fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.97]) # Adjust layout to make room for suptitle
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_flow_forecast(self, y_true, flow_mean, flow_samples, selected_channels, save_path):
        """
        Plot flow-based forecast with uncertainty bands and a comparison of
        the overall data distributions.
        """
        sns.set_style("whitegrid")
        plt.rcParams.update({'font.size': 18})
        
        # Create a 3x2 grid to accommodate the 5 channel plots and 1 distribution plot
        fig, axes = plt.subplots(5, 4, figsize=(30, 20))
        axes = axes.flatten()
        
        # --- Part 1: Plot Time-Series Forecasts for each channel ---
        
        # Calculate statistics from flow samples for time-series plots
        flow_sampled_mean = np.mean(flow_samples,  axis=0) # Mean over samples
        first_stage_mean = flow_mean  # Mean over samples
        flow_std = np.std(flow_samples, axis=0)
        flow_p10 = np.percentile(flow_samples, 10, axis=0) # flow_p10.shape flow_samples.shape
        flow_p90 = np.percentile(flow_samples, 90, axis=0)
        
        for idx, channel in enumerate(selected_channels):
            ax = axes[idx]
            
            time_steps = np.arange(y_true.shape[1])
            
            # Plot true values
            ax.plot(time_steps, y_true[0, :, channel], label='True', #  y_true[0, :, channel].shape 96,
                    color='dodgerblue', linewidth=3, alpha=0.9) 
            
            # Plot flow mean forecast
            ax.plot(time_steps, first_stage_mean[:, channel], label='First Stage', # first_stage_mean[:, channel].shape 96,
                    color='green', linestyle='-.', linewidth=2, alpha=0.8)
            
            # Plot flow mean forecast
            ax.plot(time_steps, flow_sampled_mean[:, channel], label='Flow Mean',
                    color='darkorange', linestyle='--', linewidth=2, alpha=0.8)
            
            # Plot uncertainty band (80% confidence interval)
            ax.fill_between(time_steps, flow_p10[:, channel], flow_p90[:, channel],
                            color='darkorange', alpha=0.3, label='90% CI')
            
            ax.set_title(f'Channel {channel}', fontsize=14, fontweight='bold')
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Value')
            ## Set the y-axis limit
            # max_value = np.max(flow_mean)
            # min_value = np.min(flow_mean)
            # if max_value < 30:
            #     # Allow the y-axis to be dynamic, based on the data's maximum value
            #     ax.set_ylim(bottom=min_value - 5, top=max_value + 5) 
            # else:
            #     # Limit the y-axis to 30 if the data's maximum exceeds it
            #     ax.set_ylim(bottom=-30, top=30) 
            if idx == 0:
                ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add statistics text box to each plot
            mse_flow = np.mean((y_true[0, :, channel] - flow_sampled_mean[:, channel])**2)
            mse_first_stage = np.mean((y_true[0, :, channel] - first_stage_mean[:, channel])**2)
            
        #     stats_text = f'MSE_Flow: {mse_flow:.4f} MSE_PatchTST {mse_first_stage:.4f}'
        #     ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
        #             verticalalignment='top', fontsize=9,
        #             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # --- Part 2: Add the Distribution Comparison Plot ---
        index = 0
        tss = [0, 32, 64, 95] if y_true.shape[1] > 90 else [0]
        for c_dist_idx, channel in enumerate(selected_channels, start=0):
            

            for t_dist_idx, ts in enumerate(tss, start=0): 
                
                # Select the next available axis for the distribution plot
                dist_ax = axes[index + 4] # four forecast plots
                index +=1

                # Flatten data for the selected channels to get overall distributions
                y_true_flat = y_true[0, ts, channel].flatten()
                flow_samples_flat = flow_samples[:,ts, channel].flatten()

                # ax.axvline(y_true_flat, color='red', linestyle='--', label='True')
                sns.histplot(flow_samples_flat, ax=dist_ax, color="darkorange", label='Flow Samples Distribution', kde=True, stat="density", element="step", alpha=0.4)

                # Calculate and plot statistics (mean and median) as vertical lines
                # pdb.set_trace()
                true_mean = y_true_flat[0]
                # true_median = np.median(y_true_flat)
                first_stage_mean = flow_mean[ts,channel]
                flow_mean_dist = np.mean(flow_samples_flat)
                # flow_median_dist = np.median(flow_samples_flat)

                dist_ax.axvline(true_mean, color='dodgerblue', linestyle='-', linewidth=2, label=f'True: {true_mean:.2f}')
                dist_ax.axvline(first_stage_mean, color='green', linestyle='-.', linewidth=2, label=f'First Stage: {first_stage_mean:.2f}')
                dist_ax.axvline(flow_mean_dist, color='darkorange', linestyle='--', linewidth=2, label=f'Flow Mean: {flow_mean_dist:.2f}')
                # dist_ax.axvline(flow_median_dist, color='red', linestyle=':', linewidth=2, label=f'Flow Median: {flow_median_dist:.2f}')
                
                dist_ax.set_title(f'C {channel} TS {ts}', fontsize=14, fontweight='bold')
                dist_ax.set_xlabel('Value')
                dist_ax.set_ylabel('Density')
                # dist_ax.legend(fontsize=9)
                dist_ax.grid(True, alpha=0.3)
            
        plt.suptitle("Flow-based Probabilistic Forecast and Distributions", fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.97]) # Adjust layout to make room for suptitle
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()


        # plot distribution of a variable and save this

        # # 2. Randomly select 4 channel indices from the possible 7
        # import random
        # import seaborn as sns
        # import matplotlib.pyplot as plt

        # possible_channels = list(range(self.target_dim))
        # selected_channels = random.sample(possible_channels, 4)
        
        # # plot residual for a single channel
        # fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        # axes = axes.flatten() # Flatten the 2x2 array for easy iteration


        # # 3. Plot the distribution for each selected channel on a different subplot
        # for idx, i in enumerate(selected_channels):
        #     ax = axes[idx] # Select the subplot axis for the current plot
            
        #     # If using the NumPy example data:
        #     sns.histplot(data=target[0, :, i].view(-1).detach().cpu(), kde=True, ax=ax)
            
        #     # If using your original PyTorch 'target' tensor, you would use this line instead:
        #     # sns.histplot(data=target[0, :, i].view(-1).detach().cpu(), kde=True, ax=ax)
            
        #     ax.set_title(f'Distribution of Channel {i}')
        #     ax.set_xlabel('Value')
        #     ax.set_ylabel('Frequency')

        # # 3. Add titles and labels
        # fig.suptitle('Distribution of Residuals for Randomly Selected Channels', fontsize=16)
        # plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        # # plt.legend()
        # # 4. Save the figure
        # plt.savefig('distribution_residuals_plot.png', dpi=300, bbox_inches='tight')