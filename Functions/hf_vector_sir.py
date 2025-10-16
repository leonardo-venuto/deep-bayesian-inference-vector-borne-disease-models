import os
import sys
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import importlib
from functools import partial
import pickle
from contextlib import redirect_stdout

import bayesflow.diagnostics as diag
from bayesflow.amortizers import AmortizedPosterior
from bayesflow.networks import InvertibleNetwork, TimeSeriesTransformer
from bayesflow.simulation import GenerativeModel
from bayesflow.trainers import Trainer
from bayesflow.computational_utilities import simultaneous_ecdf_bands
from bayesflow.helper_functions import check_posterior_prior_shapes

from Functions.default_settings import *

""" 
Classes and functions to help using BayesFlow more easily in this project
"""


def clean_import_bf_net(model_name, alias, nn_file, configure_input, name_add="", check_settings=True, main_dir=""):
    # extract ode model name
    if "_tr_" in model_name:
        ode_model = model_name.split("_tr_")[0]
    elif "_seq_" in model_name:
        ode_model = model_name.split("_seq_")[0]
    else:
        ode_model = model_name

    ode_keys = [key for key in sys.modules.keys() if re.search(ode_model, key)]

    try:
        for key in ode_keys:
            sys.modules.pop(key)
        del globals()[alias]
    except:
        pass

    bf_net = BayesFlow_net(model_name, nn_file, configure_input, check_settings, name_add, main_dir)

    return bf_net


class BayesFlow_net():
    def __init__(self, ode_model, nn_file, configure_input, check_settings=True, name_add="", main_dir=""):
        # ode_model can be either just ODE_Model file or a complete BayesFlow trained model name
        # main_dir: main working directory, needed when training on cluster

        self.cached_prior_draws = None

        self.nn = importlib.import_module(f"{NET_SETTINGS_FOLDER_NAME}.{nn_file}")
        self.get_model_name(ode_model, name_add)  # sets self.model_name and self.ode_model
        self.ckpt_path = os.path.join(main_dir, SAVED_MODELS_PATH, self.model_name)
        
        self.ode = importlib.import_module(f"{ODE_MODELS_FOLDER_NAME}.{self.ode_model}")
        self.check_saved_settings() if check_settings else None

        # network tuning done with different I0 values - adjust if not using final NN
        if self.nn.net_summary != "tr_f":
            self.ode.ode_f.STD_PARAMS["I0_m"] = 1.8e-5
            self.ode.ode_f.STD_PARAMS["I0_h"] = 1.8e-5

        self.model = GenerativeModel(self.ode.prior, self.ode.simulator, name=self.model_name)
        self.inference_net = InvertibleNetwork(num_params=len(self.ode.prior.param_names),
                                               num_coupling_layers=self.nn.n_coupling_layers,
                                               coupling_settings=self.nn.coupling_settings)
        # re-create summary net with the correct input_dim (needed for input_dim>1)
        self.nn.summary_net = self.nn.get_summary_net(input_dim=len(self.ode.config["ts_vars"]))
        self.amortizer = AmortizedPosterior(self.inference_net, self.nn.summary_net,
                                            summary_loss_fun="MMD", name=self.model_name + "_amortizer")

        self.configure_input = configure_input

        self.configurator = partial(configure_input, param_norm=self.ode.param_norm)
        self.trainer = Trainer(amortizer=self.amortizer, generative_model=self.model,
                               configurator=self.configurator,
                               memory=True, checkpoint_path=self.ckpt_path)

    def get_model_name(self, ode_model, name_add):
        if "_tr_" in ode_model:
            self.model_name = ode_model
            self.ode_model = ode_model.split("_tr_")[0]
        elif "_seq_" in ode_model:
            self.model_name = ode_model
            self.ode_model = ode_model.split("_seq_")[0]
        else:
            self.ode_model = ode_model
            self.model_name = f"{ode_model}_{self.nn.net_summary}{name_add}"

    def check_saved_settings(self):
        if not os.path.exists(self.ckpt_path):
            os.makedirs(self.ckpt_path)

        if self.nn.net_type == "seq":
            # not checking for network_settings.txt but there should always be both pkl and txt files
            if os.path.exists(os.path.join(self.ckpt_path, "network_settings.pkl")):
                self._load_sequential_net_settings()
            else:
                self._save_sequential_net_settings()
        elif self.nn.net_type == "tr":
            if os.path.exists(os.path.join(self.ckpt_path, "network_settings.pkl")):
                self._load_transformer_net_settings()
            else:
                self._save_transformer_net_settings()
        else:
            raise SystemExit('\nERROR: Network type not recognized!\n')

    def _save_sequential_net_settings(self):
        txt_settings_path = os.path.join(self.ckpt_path, "network_settings.txt")
        # check if file exists done outside!
        with open(txt_settings_path, "w") as f:
            with redirect_stdout(f):
                print(f"Model name: {self.model_name}")
                print(f"Config: {self.ode.config}")
                print(f"Network type: {self.nn.net_type}")
                print(f"Coupling layers: {self.nn.n_coupling_layers}")
                print(f"Summary net settings: {self.nn.summary_net_settings}")
                print(f"Summary net internal settings: {self.nn.snet_internal_settings}")

        saved_settings_path = os.path.join(self.ckpt_path, "network_settings.pkl")
        with open(saved_settings_path, "wb") as f:
            pickle.dump((self.ode.config, self.nn.n_coupling_layers, self.nn.net_type, self.nn.summary_net_settings,
                         self.nn.snet_internal_settings), f)
        print(f"Settings saved to: {saved_settings_path}")

    def _save_transformer_net_settings(self):
        txt_settings_path = os.path.join(self.ckpt_path, "network_settings.txt")
        # check if file exists done outside!
        with open(txt_settings_path, "w") as f:
            with redirect_stdout(f):
                print(f"Model name: {self.model_name}")
                print(f"Config: {self.ode.config}")
                print(f"Network type: {self.nn.net_type}")
                print(f"Coupling layers: {self.nn.n_coupling_layers}")
                print(f"Summary net settings: {self.nn.summary_net_settings}")
                print(f"Attention settings: {self.nn.attention_settings}")
                print(f"Dense settings: {self.nn.dense_settings}")

        saved_settings_path = os.path.join(self.ckpt_path, "network_settings.pkl")
        with open(saved_settings_path, "wb") as f:
            pickle.dump((self.ode.config, self.nn.n_coupling_layers, self.nn.net_type, self.nn.summary_net_settings,
                         self.nn.attention_settings, self.nn.dense_settings), f)
        print(f"Settings saved to: {saved_settings_path}")

    def _load_sequential_net_settings(self):
        saved_settings_path = os.path.join(self.ckpt_path, "network_settings.pkl")
        with open(saved_settings_path, "rb") as f:
            config, n_coupling_layers, net_type, summary_net_settings, snet_internal_settings = pickle.load(f)

        if self.ode.config != config:
            print("\nERROR: config dictionary in ODE model and in checkpoint do not match!\n")
            exit()

        # self.ode.config = config
        if (self.nn.n_coupling_layers != n_coupling_layers or
            self.nn.summary_net_settings != summary_net_settings or
            self.nn.snet_internal_settings != snet_internal_settings):

            self.nn.n_coupling_layers = n_coupling_layers
            self.nn.summary_net_settings = summary_net_settings
            self.nn.snet_internal_settings = snet_internal_settings

            self.nn.summary_net = self.nn.get_summary_net(len(config["ts_vars"]))
            print("Summary network overwritten with settings stored in checkpoint folder!")

    def _load_transformer_net_settings(self):
        saved_settings_path = os.path.join(self.ckpt_path, "network_settings.pkl")
        with open(saved_settings_path, "rb") as f:
            config, n_coupling_layers, net_type, summary_net_settings, attention_settings, dense_settings = pickle.load(f)

        if self.ode.config != config:
            print("\nERROR: config dictionary in ODE model and in checkpoint do not match!\n")
            exit()

        # self.ode.config = config
        # Overwrite config in ODE model with the one in the checkpoint
        if (self.nn.n_coupling_layers != n_coupling_layers or
            self.nn.summary_net_settings != summary_net_settings or
            self.nn.attention_settings != attention_settings or
            self.nn.dense_settings != dense_settings):

            self.nn.n_coupling_layers = n_coupling_layers
            self.nn.summary_net_settings = summary_net_settings
            self.nn.attention_settings = attention_settings
            self.nn.dense_settings = dense_settings

            self.nn.summary_net = self.nn.get_summary_net(len(config["ts_vars"]))
            print("Summary network overwritten with settings stored in checkpoint folder!")

    def generate_validation_sims(self, regen=False, batch_size=500, n_samples=1000):
        if not hasattr(self, "validation_sims") or regen:
            self.validation_sims = self.trainer.configurator(self.model(batch_size=batch_size))
            self.norm_post_samples = self.amortizer.sample(self.validation_sims, n_samples=n_samples)

            self.denorm_validation_sims_params = de_normalize_post_samples(self.validation_sims["parameters"], self.ode.param_norm)
            self.denorm_post_samples = de_normalize_post_samples(self.norm_post_samples, self.ode.param_norm)

    def draw_params_and_visualize(self, visualize=True):
        self.params = self.ode.prior(1)["prior_draws"].reshape(-1)
        self.sim = self.ode.sir_simulator(self.params, return_dict=True)
        # redundant but simplifies multi-features TS case
        self.sim_input = self.ode.sir_simulator(self.params, return_dict=False)

        s_label = "S_h" if "S_h" in self.sim.keys() else "S"
        if visualize:
            self.plt_trajectory(y_c=["C"], y_norm=[s_label])
            print(f"Cases normalized and scaled by: {self.ode.config['rescale']['C']:.0e}")
        print("Parameters:")
        return self.params_to_df()

    def plt_trajectory(self, y_c=["C"], y_norm=["S"]):
        plt.figure(figsize=(6, 3))
        for y in y_c:
            plt.plot(self.sim[y], marker="o", markersize=1.5, linestyle="None", label=y)
        plt.gca().ticklabel_format(axis="y", style="sci", scilimits=(0,0))
        plt.ylabel("Cases")
        plt.xlabel("T")

        lines, labels = plt.gca().get_legend_handles_labels()
        ax2 = plt.twinx()
        i = len(y_c)

        for y in y_norm:
            ax2.plot(self.sim[y], marker="o", markersize=1.5, linestyle="None", label=f"{y} (norm)", color="C{}".format(i))
            i += 1
        ax2.set_ylabel("Normalized vars")
        ax2.set_ylim(0,1)

        lines2, labels2 = ax2.get_legend_handles_labels()
        plt.legend(lines + lines2, labels + labels2, loc="upper right")
        ax2.spines['right'].set_visible(False)
        ax2.grid(visible=False)
        plt.show()

    def params_to_df(self, params=None):
        if params is None:
            return pd.DataFrame(self.params.T, index=self.ode.param_names)
        else:
            return pd.DataFrame(params.T, index=self.ode.param_names)


def configure_input(forward_dict, param_norm, inference=False):
    """Function to configure the simulated quantities (i.e., simulator outputs)
    into a neural network-friendly (BayesFlow) format.
    if inference == True, no forward_dict["prior_draws"] is needed
    """

    # Prepare placeholder dict
    out_dict = {}

    # for testing with log1p transformed data without changing too much
    if "log1p" in param_norm.keys():
        if param_norm["log1p"]:
            logdata = np.log1p(forward_dict["sim_data"]).astype(np.float32)
        else:
            logdata = forward_dict["sim_data"].astype(np.float32)
    else:
        logdata = forward_dict["sim_data"].astype(np.float32)

    # Remove a batch if it contains nan, inf or -inf
    idx_keep = np.all(np.isfinite(logdata), axis=(1, 2))
    if not np.all(idx_keep):
        print("Invalid value encountered...removing from batch")

    # Add to keys
    out_dict["summary_conditions"] = logdata[idx_keep]

    # during inference, no prior draws are needed/present,
    # but still use configurator to transform observed data
    if not inference:
        # Extract prior draws and z-standardize with previously computed means
        params = forward_dict["prior_draws"].astype(np.float32)

        if param_norm["normalize"]:
            params = (params - param_norm["prior_means"]) / param_norm["prior_stds"]

        out_dict["parameters"] = params[idx_keep]

    return out_dict



# ----------------- Functions ---------------------
# model is a BayesFlow_net object

def plt_prior_distr(model, plots_per_row=4, n=10000):
    prior_draws = model.ode.prior(n)["prior_draws"].T
    n_rows = int(np.ceil(len(model.ode.param_names) / plots_per_row))

    plt.figure(figsize=(12, 2.5*n_rows))
    for i, param in enumerate(model.ode.param_names):
        plt.subplot(n_rows, plots_per_row, i+1)
        # log = (True, False) if param == "$I_{h0}$" else (False, False)
        sns.histplot(prior_draws[i], stat="percent")  #, log_scale=log)
        plt.gca().tick_params(axis='both', labelsize=13)
        plt.title(param, fontsize=17)

    plt.suptitle("Prior distributions", fontsize=20)
    plt.tight_layout()


def visualize_trajectories(model, y_norm=[], y_c=["C"], n=6, use_cache=False, sci_y=True):

    if not use_cache or model.cached_prior_draws is None:
        model.cached_prior_draws = model.ode.prior(n)["prior_draws"]

    prior_draws = model.cached_prior_draws

    # overwrite n with number of draws (can be different in cached draws)
    n = prior_draws.shape[0]

    nrows = int(np.ceil(n/3))
    plt.figure(figsize=(12, 3*nrows))
    plt.suptitle("Simulated Trajectories")

    for i in range(1, n+1):
        plt.subplot(nrows, 3, i)
        sim = model.ode.sir_simulator(prior_draws[i-1], return_dict=True)

        for y in y_c:
            plt.plot(sim[y], marker="o", markersize=1.5, linestyle="None", label=y)

        if sci_y:
            plt.gca().ticklabel_format(axis="y", style="sci", scilimits=(0,0))
        plt.ylabel("Count")
        plt.xlabel("T")
        plt.title(f"Sim {i-1}")

        if len(y_norm) > 0:
            lines, labels = plt.gca().get_legend_handles_labels()
            ax2 = plt.twinx()
            j = len(y_c)

            for y in y_norm:
                ax2.plot(sim[y], marker="o", markersize=1.5, linestyle="None", label=f"{y} (norm)", color="C{}".format(j))
                j += 1
            ax2.set_ylabel("Normalized vars")
            ax2.set_ylim(0,1)

            lines2, labels2 = ax2.get_legend_handles_labels()
            plt.legend(lines + lines2, labels + labels2, loc="upper right", fontsize="small")
            ax2.spines['right'].set_visible(False)
            ax2.grid(visible=False)
        else:
            plt.legend(loc="upper right", fontsize="small")

    plt.tight_layout(rect=[0, 0, 1, 0.99])
    if "C" in y_c:
        print(f"Cases normalized and scaled by: {model.ode.config['rescale']['C']:.0e}")
    if "N_m" in y_c and "N_m" in model.ode.config['rescale'].keys():
        print(f"N_m upscaled by {model.ode.config['rescale']['N_m']} - in training, not in plot")
    print("Parameters:")
    return model.params_to_df(prior_draws)


def plt_loss(model, y_lim=None, n=5):
    # y_lim = tuple of y limits, eg (-5, 30)
    loss = model.trainer.loss_history.get_plottable()

    f = diag.plot_losses(loss["train_losses"], loss["val_losses"], moving_average=True)
    f.axes[0].set_ylim(y_lim) if y_lim is not None else None

    print(f"Average validation loss for last {n} epochs: {np.mean(loss['val_losses'][-n:]):.3f}")


def plt_sbc_hist(model, n_bins=50, regen=False, batch_size=500, n_samples=1000):
    model.generate_validation_sims(regen=regen, batch_size=batch_size, n_samples=n_samples)
    f = diag.plot_sbc_histograms(model.norm_post_samples, model.validation_sims["parameters"],
                                 param_names=model.ode.prior.param_names, num_bins=n_bins)
    # return f

def plt_sbc_ecdf(model, stacked=False, difference=False, regen=False, batch_size=500, n_samples=1000):
    model.generate_validation_sims(regen=regen, batch_size=batch_size, n_samples=n_samples)
    fig_size = (6, 5) if stacked else None  # set my figsize goof for jpt notebook

    f = my_plot_sbc_ecdf(model.norm_post_samples, model.validation_sims["parameters"],
                         param_names=model.ode.prior.param_names,
                         stacked=stacked, difference=difference, fig_size=fig_size)
    # return f


def plt_recovery(model, normalized=True, regen=False, batch_size=500, n_samples=1000):
    model.generate_validation_sims(regen=regen, batch_size=batch_size, n_samples=n_samples)
    if normalized:
        f = diag.plot_recovery(model.norm_post_samples, model.validation_sims["parameters"],
                               param_names=model.ode.prior.param_names)
    else:
        f = diag.plot_recovery(model.denorm_post_samples, model.denorm_validation_sims_params,
                               param_names=model.ode.prior.param_names)

def plt_z_score_contraction(model, regen=False, batch_size=500, n_samples=1000):
    normalized = True
    model.generate_validation_sims(regen=regen, batch_size=batch_size, n_samples=n_samples)
    if normalized:
        f = diag.plot_z_score_contraction(model.norm_post_samples, model.validation_sims["parameters"],
                               param_names=model.ode.prior.param_names)
    else:
        f = diag.plot_z_score_contraction(model.denorm_post_samples, model.denorm_validation_sims_params,
                               param_names=model.ode.prior.param_names)


def de_normalize_post_samples(post_samples, param_norm):
    if param_norm["normalize"]:
        post_samples = param_norm["prior_means"] + post_samples * param_norm["prior_stds"]
    return post_samples


def compare_posterior_prior(model, obs_data=None, regen=False):
    # obs_data must have shape (1, T, features)
    plot_true_params = False
    # draw params if needed/desired
    if (not hasattr(model, "params") or regen) and obs_data is None:
        model.draw_params_and_visualize(visualize=True)

    if obs_data is None:
        obs_data = model.sim_input[np.newaxis]
        plot_true_params = True

    # Transform data for network through configurator
    obs_data_for_net = model.configurator({"sim_data": obs_data}, inference=True)["summary_conditions"]

    # Obtain 500 posterior draws given real data
    norm_post_samples = model.amortizer.sample({"summary_conditions": obs_data_for_net}, 500)
    # Undo standardization to get parameters on their original scales
    post_samples = de_normalize_post_samples(norm_post_samples, model.ode.param_norm)

    n_params = len(model.ode.prior.param_names)
    f = diag.plot_posterior_2d(post_samples, prior=model.ode.prior, height=1.5, legend_fontsize=12)

    if plot_true_params:
        # add true params to plot if data is simulated
        for i, ax in enumerate(f.axes[-n_params:]):
            ax.axvline(x=model.params[i], color="g", linestyle='--', linewidth=1.5)


def plt_ppc(model, obs_data=None, regen=False, preview=False, logscale=False, color="Blue", figsize=(9, 5), font_size=18):
    # obs_data must have shape (1, T, features)

    # draw params if needed/desired
    if (not hasattr(model, "params") or regen) and obs_data is None:
        _ = model.draw_params_and_visualize(visualize=preview)
        print(model.params_to_df())

    # Simulate data if not provided
    if obs_data is None:
        obs_data = model.sim_input[np.newaxis]

    # Transform data for network through configurator
    obs_data_for_net = model.configurator({"sim_data": obs_data}, inference=True)["summary_conditions"]

    # Obtain 500 posterior draws given real data
    norm_post_samples = model.amortizer.sample({"summary_conditions": obs_data_for_net}, 500)
    # Undo standardization to get parameters on their original scales
    post_samples = de_normalize_post_samples(norm_post_samples, model.ode.param_norm)

    # Remove parameters < 0 (ARE NOT POSSIBLE)
    samples = post_samples[np.sum(post_samples < 0, axis=1) == 0]

    plt.rcParams["font.size"] = font_size
    f, ax = plt.subplots(1, 1, figsize=figsize)
    # Re-simulations
    sims = []
    for i in range(samples.shape[0]):
        sim_cases = model.ode.sir_simulator(samples[i], return_dict=False)
        sims.append(sim_cases)
    sims = np.array(sims)[:,:,0]  # select cases only, i.e. first feature dimension

    # Compute quantiles for each t = 1,...,T
    qs_50 = np.quantile(sims, q=[0.25, 0.75], axis=0)
    qs_90 = np.quantile(sims, q=[0.05, 0.95], axis=0)
    qs_95 = np.quantile(sims, q=[0.025, 0.975], axis=0)

    # Plot median predictions and observed data
    ax.plot(np.median(sims, axis=0), label="Median predicted cases", color=color)
    ax.plot(obs_data[:,:,0].reshape(-1), marker="o", label="Reported cases", color="black", linestyle="dashed", alpha=0.8)

    # Add compatibility intervals (credible intervals)
    T_fill = obs_data.shape[1]
    ax.fill_between(range(T_fill), qs_50[0], qs_50[1], color=color, alpha=0.3, label="50% CI")
    ax.fill_between(range(T_fill), qs_90[0], qs_90[1], color=color, alpha=0.2, label="90% CI")
    ax.fill_between(range(T_fill), qs_95[0], qs_95[1], color=color, alpha=0.1, label="95% CI")

    # Grid and schmuck
    ax.grid(color="grey", linestyle="-", linewidth=0.25, alpha=0.5)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.set_xlabel("Days since pandemic onset")
    ax.set_ylabel("Number of cases")
    ax.minorticks_off()
    if logscale:
        ax.set_yscale("log")
    ax.legend(fontsize=font_size)


def visualize_trajectories_m(model, y_norm=[], y_c=["C"], y_m=["N_m"]):
    n = 3
    prior_draws = model.ode.prior(n)["prior_draws"]

    nrows = 2
    plt.figure(figsize=(12, 3*nrows))
    plt.suptitle("Simulated Trajectories")

    for i in range(1, n+1):
        plt.subplot(nrows, 3, i)
        sim = model.ode.sir_simulator(prior_draws[i-1], return_dict=True)
        if "N_m" in y_m:
            sim["N_m"] = sim["S_m"] + sim["E_m"] + sim["I_m"]

        for y in y_c:
            plt.plot(sim[y], marker="o", markersize=1.5, linestyle="None", label=y)

        plt.gca().ticklabel_format(axis="y", style="sci", scilimits=(0,0))
        plt.ylabel("Cases")
        plt.xlabel("T")
        plt.title(f"Sim {i-1}")

        if len(y_norm) > 0:
            lines, labels = plt.gca().get_legend_handles_labels()
            ax2 = plt.twinx()
            j = len(y_c)

            for y in y_norm:
                ax2.plot(sim[y], marker="o", markersize=1.5, linestyle="None", label=f"{y} (norm)", color="C{}".format(j))
                j += 1
            ax2.set_ylabel("Normalized vars")
            ax2.set_ylim(0,1)

            lines2, labels2 = ax2.get_legend_handles_labels()
            plt.legend(lines + lines2, labels + labels2, loc="upper right")
            ax2.spines['right'].set_visible(False)
            ax2.grid(visible=False)
        else:
            plt.legend(loc="upper right")

        plt.subplot(nrows, 3, i+3)
        for y in y_m:
            plt.plot(sim[y], marker="o", markersize=1.5, linestyle="None", label=y, color="C{}".format(j))
            j += 1
        plt.ylabel("Mosquitoes per human")
        plt.xlabel("T")
        plt.legend(loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.99])
    print(f"Cases normalized and scaled by: {model.ode.config['rescale']['C']:.0e}")
    if "N_m" in y_c and "N_m" in model.ode.config['rescale'].keys():
        print(f"N_m upscaled by {model.ode.config['rescale']['N_m']} - in training, not in plot")
    print("Parameters:")
    return model.params_to_df(prior_draws)


def visualize_trajectories_stacked(model, y="C", n=1000, sci_y=True):

    prior_draws = model.ode.prior(n)["prior_draws"]

    plt.figure(figsize=(7, 4))
    plt.title("Simulated Trajectories")

    for i in range(n):
        sim = model.ode.sir_simulator(prior_draws[i], return_dict=True)
        # plt.plot(sim[y], marker="o", markersize=1.5, linestyle="None", label=y)
        plt.plot(sim[y], color="gray", alpha=0.1)

    if sci_y:
        plt.gca().ticklabel_format(axis="y", style="sci", scilimits=(0,0))
    plt.ylabel("Count")
    plt.xlabel("T")


    if "C" in y:
        print(f"Cases normalized and scaled by: {model.ode.config['rescale']['C']:.0e}")
    if "N_m" in y and "N_m" in model.ode.config['rescale'].keys():
        print(f"N_m upscaled by {model.ode.config['rescale']['N_m']} - in training, not in plot")
    plt.show()


from bayesflow.computational_utilities import simultaneous_ecdf_bands
from bayesflow.helper_functions import check_posterior_prior_shapes

def my_plot_sbc_ecdf(
        post_samples,
        prior_samples,
        difference=False,
        stacked=False,
        fig_size=None,
        param_names=None,
        label_fontsize=16,
        legend_fontsize=14,
        title_fontsize=18,
        tick_fontsize=12,
        rank_ecdf_color="#a34f4f",
        fill_color="grey",
        n_row=None,
        n_col=None,
        **kwargs,
):
    # modified diag.plot_sbc_ecdf to add color coding to stacked parameters

    """Creates the empirical CDFs for each marginal rank distribution and plots it against
    a uniform ECDF. ECDF simultaneous bands are drawn using simulations from the uniform,
    as proposed by [1].

    For models with many parameters, use `stacked=True` to obtain an idea of the overall calibration
    of a posterior approximator.

    [1] Säilynoja, T., Bürkner, P. C., & Vehtari, A. (2022). Graphical test for discrete uniformity and
    its applications in goodness-of-fit evaluation and multiple sample comparison. Statistics and Computing,
    32(2), 1-21. https://arxiv.org/abs/2103.10522

    Parameters
    ----------
    post_samples      : np.ndarray of shape (n_data_sets, n_post_draws, n_params)
        The posterior draws obtained from n_data_sets
    prior_samples     : np.ndarray of shape (n_data_sets, n_params)
        The prior draws obtained for generating n_data_sets
    difference        : bool, optional, default: False
        If `True`, plots the ECDF difference. Enables a more dynamic visualization range.
    stacked           : bool, optional, default: False
        If `True`, all ECDFs will be plotted on the same plot. If `False`, each ECDF will
        have its own subplot, similar to the behavior of `plot_sbc_histograms`.
    param_names       : list or None, optional, default: None
        The parameter names for nice plot titles. Inferred if None. Only relevant if `stacked=False`.
    fig_size          : tuple or None, optional, default: None
        The figure size passed to the matplotlib constructor. Inferred if None.
    label_fontsize    : int, optional, default: 16
        The font size of the y-label and y-label texts
    legend_fontsize   : int, optional, default: 14
        The font size of the legend text
    title_fontsize    : int, optional, default: 18
        The font size of the title text. Only relevant if `stacked=False`
    tick_fontsize     : int, optional, default: 12
        The font size of the axis ticklabels
    rank_ecdf_color   : str, optional, default: '#a34f4f'
        The color to use for the rank ECDFs
    fill_color        : str, optional, default: 'grey'
        The color of the fill arguments.
    n_row             : int, optional, default: None
        The number of rows for the subplots. Dynamically determined if None.
    n_col             : int, optional, default: None
        The number of columns for the subplots. Dynamically determined if None.
    **kwargs          : dict, optional, default: {}
        Keyword arguments can be passed to control the behavior of ECDF simultaneous band computation
        through the ``ecdf_bands_kwargs`` dictionary. See `simultaneous_ecdf_bands` for keyword arguments

    Returns
    -------
    f : plt.Figure - the figure instance for optional saving

    Raises
    ------
    ShapeError
        If there is a deviation form the expected shapes of `post_samples` and `prior_samples`.
    """

    # Sanity checks
    check_posterior_prior_shapes(post_samples, prior_samples)

    # Store reference to number of parameters
    n_params = post_samples.shape[-1]

    # Compute fractional ranks (using broadcasting)
    ranks = np.sum(post_samples < prior_samples[:, np.newaxis, :], axis=1) / post_samples.shape[1]

    # Prepare figure
    if stacked:
        n_row, n_col = 1, 1
        f, ax = plt.subplots(1, 1, figsize=fig_size)
    else:
        # Determine number of rows and columns for subplots based on inputs
        if n_row is None and n_col is None:
            n_row = int(np.ceil(n_params / 6))
            n_col = int(np.ceil(n_params / n_row))
        elif n_row is None and n_col is not None:
            n_row = int(np.ceil(n_params / n_col))
        elif n_row is not None and n_col is None:
            n_col = int(np.ceil(n_params / n_row))

        # Determine fig_size dynamically, if None
        if fig_size is None:
            fig_size = (int(5 * n_col), int(5 * n_row))

        # Initialize figure
        f, ax = plt.subplots(n_row, n_col, figsize=fig_size)
        ax = np.atleast_1d(ax)

    # Plot individual ecdf of parameters
    for j in range(ranks.shape[-1]):
        ecdf_single = np.sort(ranks[:, j])
        xx = ecdf_single
        yy = np.arange(1, xx.shape[-1] + 1) / float(xx.shape[-1])

        # Difference, if specified
        if difference:
            yy -= xx

        if stacked:
            ax.plot(xx, yy, alpha=0.95, label=param_names[j])  # *1+ color code for parameters (auto color)
            # if j == 0:  # *1-
            #     ax.plot(xx, yy, color=rank_ecdf_color, alpha=0.95, label="Rank ECDFs")  # *1-
            # else:  # *1-
            #     ax.plot(xx, yy, color=rank_ecdf_color, alpha=0.95)  # *1-
        else:
            ax.flat[j].plot(xx, yy, color=rank_ecdf_color, alpha=0.95, label="Rank ECDF")

    # Compute uniform ECDF and bands
    alpha, z, L, H = simultaneous_ecdf_bands(post_samples.shape[0], **kwargs.pop("ecdf_bands_kwargs", {}))

    # Difference, if specified
    if difference:
        L -= z
        H -= z
        ylab = "ECDF difference"
    else:
        ylab = "ECDF"

    # Add simultaneous bounds
    if stacked:
        # titles = [None]  # *1-
        titles = ["Rank ECDFs"]  # *1+
        axes = [ax]
    else:
        axes = ax.flat
        if param_names is None:
            titles = [f"$\\theta_{{{i}}}$" for i in range(1, n_params + 1)]
        else:
            titles = param_names

    for _ax, title in zip(axes, titles):
        _ax.fill_between(z, L, H, color=fill_color, alpha=0.2, label=rf"{int((1-alpha) * 100)}$\%$ Confidence Bands")

        handles, labels = _ax.get_legend_handles_labels()  # *1+
        if stacked:  # *1+
            # Reorder handles and labels (moving the last entry to the first position)  # *1+
            handles = [handles[-1]] + handles[:-1]  # *1+
            labels = [labels[-1]] + labels[:-1]  # *1+

        # Prettify plot
        sns.despine(ax=_ax)
        _ax.grid(alpha=0.35)
        # _ax.legend(fontsize=legend_fontsize)  # *1-
        if stacked:  # *1+
            _ax.legend(handles, labels, fontsize=legend_fontsize, framealpha=0.4)  # *1+
        else:  # *1+
            _ax.legend(handles, labels, fontsize=legend_fontsize)  # *1+

        _ax.set_title(title, fontsize=title_fontsize)
        _ax.tick_params(axis="both", which="major", labelsize=tick_fontsize)
        _ax.tick_params(axis="both", which="minor", labelsize=tick_fontsize)

    # Only add x-labels to the bottom row
    if stacked:
        bottom_row = [ax]
    else:
        bottom_row = ax if n_row == 1 else ax[-1, :]
    for _ax in bottom_row:
        _ax.set_xlabel("Fractional rank statistic", fontsize=label_fontsize)

    # Only add y-labels to right left-most row
    if n_row == 1:  # if there is only one row, the ax array is 1D
        axes[0].set_ylabel(ylab, fontsize=label_fontsize)
    else:  # if there is more than one row, the ax array is 2D
        for _ax in ax[:, 0]:
            _ax.set_ylabel(ylab, fontsize=label_fontsize)

    # Remove unused axes entirely
    for _ax in axes[n_params:]:
        _ax.remove()

    f.tight_layout()
    return f
