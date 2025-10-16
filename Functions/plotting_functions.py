import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker

import bayesflow.diagnostics as diag
from bayesflow.computational_utilities import simultaneous_ecdf_bands
from Functions.hf_vector_sir import de_normalize_post_samples
from bayesflow.helper_functions import check_posterior_prior_shapes

from scipy.stats import binom, median_abs_deviation
from sklearn.metrics import confusion_matrix, r2_score

import Functions.default_settings as d_set
import Functions.ode_functions as std

""" 
Plotting functions for final plots
"""

RNG = np.random.default_rng()

FIGURES_FOLDER = "Plots"
MAX_WIDTH = 5.5
S_WIDTH = 2.25
SINGLE_HEIGHT = 2.5

SEC_PREFIX = "TEST"


PARAMS_UNITS = {
    # Mosquito compartment
    "beta_m": r"$day^{-1}$",  # Mosquito birth rate - notation in eq Lambda_m!!
    "a": r"$day^{-1}$",  # Mosquito biting rate
    "b_m": None,  # Vector competence
    "mu_m": r"$day^{-1}$",  # Mosquito mortality rate
    "alpha_m": r"$day^{-1}$",  # Extrinsic incubation rate
    "N_m_MAX": None,  # Mosquito carrying capacity per person

    # Human compartment
    "b_h": None,  # Mosquito-to-human infection probability
    "alpha_h": r"$day^{-1}$",  # Intrinsic incubation rate
    "gamma_h": r"$day^{-1}$",  # Human recovery rate

    # Initial conditions
    "N0_m": None,  # Mosquitos per person at t=0
    "I0_m": None,  # Fraction of N0_m  # 1.8e-5
    "I0_h": None,  # Fraction of N  # 1.8e-5
    "R0_h": None,  # Fraction of N

    # Noise
    "psi": None,  # Dispersion parameter

    # Others
    "r": None,  # Fraction of observed cases
}

def save_plot(name, save, fig, plot_type="TEST"):
    if save and name is not None:
        save_path = os.path.join(FIGURES_FOLDER, f"{SEC_PREFIX}{name}_{plot_type}.pdf")
        fig.savefig(save_path, bbox_inches='tight', format='pdf')
        print(f"Saved plot as {save_path}")


def get_sim_dict(model, return_prior=False):
    prior_draw = model.ode.prior(1)["prior_draws"]
    sim = model.ode.sir_simulator(prior_draw[0], return_dict=True)

    if return_prior:
        return sim, model.params_to_df(prior_draw)
    else:
        return sim

def draw_from_prior(params=[], to_dict=True, n=10000):
    # returns np array where raw is parameter and column is draw
    draws = []
    for _ in range(n):
        draws.append(std._params_prior(params))
    if to_dict:
        return {params[i]: np.array(draws).T[i] for i in range(len(params))}
    else:
        return np.array(draws).T

def plot_prior(params, legend_loc=0, figsize=None, n=10000, ticks=None, sci=False, name=None, save=False, ncols=2):
    if legend_loc is None:
        legend_loc = ["upper right"]*len(params)
    elif type(legend_loc) != list:
        legend_loc = [legend_loc]*len(params)
    
    if ticks is not None:
        if type(ticks) != list:
            ticks = [ticks]*len(params)

    n_params = len(params)
    ncols = 1 if len(params) == 1 else ncols
    nrows = int(np.ceil(n_params/ncols))

    distr = draw_from_prior(params, to_dict=True, n=n)

    if figsize is None:
        figsize = (ncols*S_WIDTH, nrows*S_WIDTH)

    fig, axs = plt.subplots(nrows, ncols, sharey='row', figsize=figsize)
    # Handle case where axs is not an array (i.e., nrows=ncols=1)
    if not isinstance(axs, np.ndarray):
        axs = [axs]  # Convert single Axes to a list for consistency
    else:
        axs = axs.flatten()

    for i, p in enumerate(params):
        sns.histplot(distr[p], alpha=0.6, stat="percent", ax=axs[i], color="cornflowerblue")
        axs[i].set_xlabel("Value")
        if p == "I0_m" or p == "I0_h":
            label = r"Fixed = $10^{-5}$"
        elif p == "N_m_MAX" or p == "N0_m" or p == "psi":
            label = "Fixed = {:.0f}".format(std.STD_PARAMS[p])
        else:
            label = "Fixed = {:.1f}".format(std.STD_PARAMS[p])
        axs[i].axvline(std.STD_PARAMS[p], color="orangered", linestyle="--", label=label)

        if PARAMS_UNITS[p] is not None:
            units_title = f" [{PARAMS_UNITS[p]}]"
        else:
            units_title = ""
        axs[i].set_title(f"{d_set.RAW_PARAM_NAMES[p]}{units_title}")

        axs[i].legend(loc=legend_loc[i], fontsize="xx-small")
        axs[i].set_ylim([0, 6.5])
        # axs[i].xaxis.set_major_locator(ticker.MaxNLocator(nbins=nbins[i]))
        if ticks is not None:
            axs[i].set_xticks(ticks[i])
        if sci:
            axs[i].ticklabel_format(axis='x', style='sci', scilimits=(0,0))

    if i+1 < len(axs):
        for ax in axs[i+1:]:
            ax.axis("off")
    plt.tight_layout()
    save_plot(name, save, fig, plot_type="prior")

    plt.show()


def plot_sim_all_vars(sim_dict, title="TEST", figsize=(5.5,4), save=False, name=None):

    T = np.arange(1, sim_dict["C"].shape[0]+1, 1)
    p = ["C", "S_h", "N_m", "I_m"]
    label = [r"$\hat{c}_{obs}$", r"$s_h$", r"$n_{m,obs}$", r"$i_{m,obs}$"]
    colors = ["#FF7000", "royalblue", "seagreen", "orchid"]
    titles = ["Human Cases", "Susceptible Population", "Mosquito Population", "Infected Mosquitoes"]

    f, axs = plt.subplots(2, 2, figsize=figsize)
    axs = axs.flatten()

    f.suptitle(title)

    for i, ax in enumerate(axs):
        scale = 1e-5 if p[i] == "I_m" else 1
        sns.scatterplot(x=T, y=sim_dict[p[i]].reshape(-1)*scale, ax=ax,
                        label=label[i], alpha=.9,
                        marker="o", s=3, edgecolor="none", color=colors[i])
        ax.set_title(titles[i])
        ax.set_ylabel(label[i])
        ax.set_xlabel("Days")
        ax.set_xticks([0, 30, 60, 90])
        if p[i] == "S_h":
            ax.set_ylim(0,1)
        elif p[i] == "I_m":
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
        ax.legend().remove()

    f.tight_layout()
    save_plot(name, save, f, plot_type="var_trajectories")


def plot_trajectories_f(model, n=6, ncols=1, prior_draws=None, sci=True, left_ax="S_h", save=False, name=None, width=5.5, row_height=3.5, c1="#FF7000", c2="royalblue"):
    """
    prior draws: np.array of shape (n, params)
    """
    c_label = r"$\hat{c}_{obs}$"
    if left_ax == "S_h":
        r_label = r"$s_h$"
    elif left_ax == "N_m":
        r_label = r"$n_m$"
    elif left_ax == "I_m":
        r_label = r"$i_m$"
    else:
        print("Invalid left axis, should be 'S_h' or 'N_m' or 'I_m'")
        return None

    if prior_draws is None:
        prior_draws = model.ode.prior(n)["prior_draws"]
        return_df = True
    else:
        n = prior_draws.shape[0]
        return_df = False

    # ncols = 1
    nrows = int(np.ceil(n/ncols))

    figsize = (width, nrows*row_height)
    f, axs = plt.subplots(nrows, ncols, figsize=figsize)
    if not isinstance(axs, np.ndarray):
        axs = [axs]  # Convert single Axes to a list for consistency
    else:
        axs = axs.flatten()

    if n > 1:
        plt.suptitle("Simulated Trajectories")

    T = np.arange(1, model.ode.config["T"]+1, 1)
    for i, ax in enumerate(axs):
        sim = model.ode.sir_simulator(prior_draws[i], return_dict=True)

        sns.scatterplot(x=T, y=sim["C"].reshape(-1), data=sim, ax=ax, label=c_label, alpha=.9,
                        marker="o", s=3, edgecolor="none", color=c1)
        ax.set_ylabel(c_label)
        ax.set_xlabel("Days")
        if n>1:
            ax.set_title(f"Simulation {i+1}")
        else:
            ax.set_title("Simulation")
        ax.set_xticks([0, 30, 60, 90])
        if sci:
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0,0))

        lines, labels = ax.get_legend_handles_labels()
        ax2 = ax.twinx()
        sns.scatterplot(x=T, y=sim[left_ax].reshape(-1), ax=ax2, label=r_label, color=c2, alpha=.7,
                        marker="o", s=3, linestyle="None", edgecolor="none")  # color="C{}".format(1)
        ax2.set_ylabel(r_label)
        if left_ax == "S_h":
            ax2.set_ylim(0,1)
        elif left_ax == "N_m":
            ax2.set_ylim(ymin=0)
        elif left_ax == "I_m":
            # ax2.set_ylim(ymin=0)
            pass

        lines2, labels2 = ax2.get_legend_handles_labels()

        ax.legend(lines + lines2, labels + labels2, loc=0, fontsize="xx-small")
        
        ax2.spines['right'].set_visible(False)
        ax2.grid(visible=False)
        ax2.legend().remove()
        # plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.tight_layout()

    save_plot(name, save, f, plot_type="S_C_trajectories")

    if return_df:
        print("Parameters:")
        return model.params_to_df(prior_draws)


def plot_trajectories_stacked(model, n=500, sci=True, save=False, name=None, width=4.5, height=3):

    prior_draws = model.ode.prior(n)["prior_draws"]
    figsize = (width, height)
    f, ax = plt.subplots(1, 1, figsize=figsize)

    ax.set_title("Simulated Trajectories")
    for i in range(n):
        sim = model.ode.sir_simulator(prior_draws[i], return_dict=True)
        ax.plot(sim["C"], color="gray", alpha=0.1)

    if sci:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0,0))
    ax.set_xticks([0, 30, 60, 90])
    plt.ylabel(r"$\hat{c}_{obs}$")
    plt.xlabel("Days")

    save_plot(name, save, f, plot_type="stacked_trajectories")
    plt.show()


def compute_R0(p):
    # from next-generation approach should be ^(1/4) (?)
    # N_h cancels out with N_m_MAX being in units of N_h, basically K = N_m_MAX * N_h
    p1 = p["a"]**2 * p["b_m"] * p["b_h"] / (p["mu_m"] * p["gamma_h"])
    p2 = p["alpha_m"] / (p["alpha_m"] + p["mu_m"])
    p3 = p["N_m_MAX"] * (p["beta_m"] - p["mu_m"]) / p["beta_m"]
    R0 = p1 * p2 * p3
    return np.maximum(0., R0)


def plt_R0_distr(model, xlim=None, binwidth=0.5, n=1000, width=4.5, height=3, name=None, save=False):

    p = model.ode.ode_f.STD_PARAMS.copy()
    prior_draws = model.ode.prior(n)["prior_draws"]
    R0 = []
    for j in range(n):
        for i, key in enumerate(model.ode.var_params):
            p[key] = prior_draws[j][i]
        R0.append(compute_R0(p))

    R0 = np.array(R0)
    figsize = (width, height)
    f, ax = plt.subplots(1, 1, figsize=figsize)
    sns.histplot(R0, alpha=0.8, stat="percent", ax=ax, binwidth=binwidth, color="cornflowerblue")
    ax.set_title(r"$R_0$ Distribution")
    ax.set_xlim(xlim)
    ax.set_xlabel(r"$R_0$")

    ax.axvline(1, color="red", linestyle="--", label=r"$R_0 = 1$", alpha=.8, lw=1.)
    quantiles = [25, 50, 75]
    quantile_values = np.percentile(R0, quantiles)
    for quantile, value in zip(quantiles, quantile_values):
        ax.axvline(value, linestyle='--', color='dimgrey', label=f'Quantile {quantile}', alpha=.8, lw=1)
    ax.legend()
    f.tight_layout()

    save_plot(name, save, f, plot_type="R0_distr")


def pca_summary_net(model, n=1000):
    prior_draws = model.ode.prior(n)["prior_draws"]

    sims = []
    for i in range(n):
        sim = model.ode.sir_simulator(prior_draws[i], return_dict=False)
        sims.append(sim)

    batch = np.array(sims)
    batch_for_net = model.configurator({"sim_data": batch}, inference=True)["summary_conditions"]
    batch_summary_out, _ = model.amortizer._compute_summary_condition(batch_for_net, direct_conditions=None)

    # Perform PCA
    n_components = model.nn.summary_net_settings["sum_dim"]
    pca = PCA(n_components=n_components)
    pca.fit(batch_summary_out)

    # Get the explained variance ratio for each principal component
    explained_variance_ratio = pca.explained_variance_ratio_

    return explained_variance_ratio


def plot_pca_summary_net(explained_variance_ratio, save=False, name=None,
                         width=5.5, height=3, legend_fontsize="x-small", loc="center right"):
    """
    Get the explained variance ratio from pca_summary_net first
    :param explained_variance_ratio:
    :param save:
    :param name:
    :param width:
    :param height:
    :return:
    """
    # explained_variance_ratio = pca_summary_net(model, n)
    # Compute the cumulative explained variance
    cumulative_explained_variance = np.cumsum(explained_variance_ratio)

    total_information_matrix = pd.DataFrame({
        'Component': np.arange(1, explained_variance_ratio.shape[0]+1),
        'Cumulative Explained Variance': cumulative_explained_variance
    })

    f, ax = plt.subplots(1, 1, figsize=(width, height))

    sns.lineplot(x=total_information_matrix['Component'],
                 y=total_information_matrix['Cumulative Explained Variance'],
                 drawstyle='steps-post', color='cornflowerblue', alpha=1, ax=ax,
                 label='Cumulative explained variance')

    ax.bar(total_information_matrix['Component'], explained_variance_ratio,
           alpha=0.7, align='center', color='lightsteelblue',
           label='Individual explained variance')

    ax.set_title('PCA Explained Variance')
    ax.set_xlabel('Number of Components')
    ax.set_ylabel('Explained Variance')
    ax.legend(fontsize=legend_fontsize, loc=loc, framealpha=1)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    # ax.minorticks_on()
    # ax.tick_params(which='minor', length=4, color='gray')
    # ax.set_grid(True)
    f.tight_layout()

    save_plot(name, save, f, plot_type="pca")
    plt.show()


def plot_loss_f(model, save=False, name=None, width=5.5, height=3.5, ylim=None, ms=3):
    """
    prior draws: np.array of shape (n, params)
    """
    loss = model.trainer.loss_history.get_plottable()
    train_losses = loss["train_losses"].Loss
    val_losses = loss["val_losses"].Loss

    train_step_index = np.arange(1, len(train_losses) + 1)
    val_step = int(np.floor(len(train_losses) / len(val_losses)))
    val_step_index = train_step_index[(val_step - 1) :: val_step]

    ma_window_fraction = 0.01
    moving_average_window = int(train_losses.shape[0] * ma_window_fraction)
    smoothed_loss = train_losses.rolling(window=moving_average_window).mean()

    figsize = (width, height)
    f, ax = plt.subplots(1, 1, figsize=figsize)

    ax.set_title("Loss")

    sns.lineplot(x=train_step_index, y=train_losses, ax=ax, label="Training", lw=.5, alpha=.8, color="cornflowerblue")
    sns.lineplot(x=val_step_index, y=val_losses, ax=ax, label="Validation", alpha=.9, color="black", marker="o", markersize=ms, mew=0, linestyle="--", lw=.8)
    sns.lineplot(x=train_step_index, y=smoothed_loss, ax=ax, label="Training (Moving Average)", lw=.8, alpha=.9, color="grey")

    ax.set_ylim(ylim)
    ax.set_xlim(-1500, len(train_losses) + 1500)

    ax.set_ylabel("Value")
    ax.set_xlabel("Training step")
    ax.legend(fontsize="x-small", loc="upper right")

    plt.tight_layout()

    save_plot(name, save, f, plot_type="loss")


def visualize_trajectories_stacked_f(model, n=500, sci=False, width=5.5, height=3.4, save=False, name="test"):

    prior_draws = model.ode.prior(n)["prior_draws"]

    f, ax = plt.subplots(1, 1, figsize=(width, height))
    ax.set_title("Simulated Trajectories")

    T = np.arange(1, model.ode.config["T"]+1, 1)
    for i in range(n):
        sim = model.ode.sir_simulator(prior_draws[i], return_dict=True)
        sns.lineplot(x=T, y=sim["C"].reshape(-1), color="gray", alpha=0.15)

    if sci:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0,0))

    ax.set_ylabel(r"$\hat{c}_{obs}$")
    ax.set_xlabel("T")

    save_plot(name, save, f, plot_type="n_trajectories")


def get_latent_spaces(model, n=1000):
    n = int(n)
    prior_draws = model.ode.prior(n)["prior_draws"]

    sims = []
    for i in range(n):
        sim = model.ode.sir_simulator(prior_draws[i], return_dict=False)
        sims.append(sim)

    batch = np.array(sims)
    batch_for_net = model.configurator({"sim_data": batch, "prior_draws":prior_draws}, inference=False)
    summary_out, _ = model.amortizer._compute_summary_condition(batch_for_net["summary_conditions"], direct_conditions=None)
    net_out = model.amortizer.inference_net(batch_for_net["parameters"], summary_out)[0].numpy()
    summary_out = summary_out.numpy()
    return {"sum_net": summary_out, "inn": net_out}


def plot_latent_space(latent_space, title="Latent Space", width=4.5, height=2.5, save=False, name=None):
    normal = RNG.normal(0, 1, int(1e7))
    figsize = (width, height)
    binwidth = 0.1
    f, ax = plt.subplots(1, 1, figsize=figsize)
    for i in range(latent_space.shape[1]):
        sns.histplot(latent_space[:,i], alpha=0.2, stat="percent", ax=ax, binwidth=binwidth)
    sns.histplot(normal, alpha=0, stat="percent", ax=ax, binwidth=binwidth, element="poly", color="red", label="Standard Normal", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("x")

    # Customize the legend to show a line instead of a square
    line = Line2D([0], [0], color='red', linestyle='-', linewidth=1)
    ax.legend(handles=[line], labels=["Std. Normal"],
              loc="upper right", fontsize="x-small")

    save_plot(name, save, f, plot_type="latent_space")
    plt.tight_layout()

    plt.show()


def _my_plot_sbc_ecdf(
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
            ax.plot(xx, yy, alpha=0.8, label=param_names[j])  # color code for parameters (auto color)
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
        titles = ["Rank ECDFs"]
        axes = [ax]
    else:
        axes = ax.flat
        if param_names is None:
            titles = [f"$\\theta_{{{i}}}$" for i in range(1, n_params + 1)]
        else:
            titles = param_names

    for _ax, title in zip(axes, titles):
        _ax.fill_between(z, L, H, color=fill_color, alpha=0.2, label=rf"{int((1-alpha) * 100)}$\%$ Confidence Bands")

        handles, labels = _ax.get_legend_handles_labels()
        if stacked:
            # Reorder handles and labels (moving the last entry to the first position)
            handles = [handles[-1]] + handles[:-1] 
            labels = [labels[-1]] + labels[:-1]

        # Prettify plot
        sns.despine(ax=_ax)
        _ax.grid(alpha=0.35)
        if stacked:
            _ax.legend(handles, labels, fontsize=legend_fontsize, framealpha=0.4)
        else:
            _ax.legend(handles, labels, fontsize=legend_fontsize)

        _ax.set_title(title)
        _ax.tick_params(axis="both", which="major")
        _ax.tick_params(axis="both", which="minor")

    # Only add x-labels to the bottom row
    if stacked:
        bottom_row = [ax]
    else:
        bottom_row = ax if n_row == 1 else ax[-1, :]
    for _ax in bottom_row:
        _ax.set_xlabel("Fractional rank statistic")

    # Only add y-labels to right left-most row
    if n_row == 1:  # if there is only one row, the ax array is 1D
        axes[0].set_ylabel(ylab)
    else:  # if there is more than one row, the ax array is 2D
        for _ax in ax[:, 0]:
            _ax.set_ylabel(ylab)

    # Remove unused axes entirely
    for _ax in axes[n_params:]:
        _ax.remove()

    f.tight_layout()
    return f


def _my_plot_sbc_ecdf_stacked_f(
        post_samples,
        prior_samples,
        difference=True,
        fig_size=None,
        param_names=None,
        legend_fontsize=14,
        fill_color="grey",
        leged_ci_first=True,
        legend_outside = True,
        **kwargs
):

    # Sanity checks
    check_posterior_prior_shapes(post_samples, prior_samples)

    # Store reference to number of parameters
    n_params = post_samples.shape[-1]

    # Compute fractional ranks (using broadcasting)
    ranks = np.sum(post_samples < prior_samples[:, np.newaxis, :], axis=1) / post_samples.shape[1]

    n_row, n_col = 1, 1
    f, ax = plt.subplots(1, 1, figsize=fig_size)

    # f.suptitle("Rank ECDFs", fontsize=12)

    # Plot individual ecdf of parameters
    for j in range(ranks.shape[-1]):
        ecdf_single = np.sort(ranks[:, j])
        xx = ecdf_single
        yy = np.arange(1, xx.shape[-1] + 1) / float(xx.shape[-1])
        # Difference, if specified
        if difference:
            yy -= xx

        ax.plot(xx, yy, alpha=0.7, label=param_names[j], linewidth=1)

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
    titles = ["Rank ECDFs"]
    axes = [ax]

    for _ax, title in zip(axes, titles):
        _ax.fill_between(z, L, H, color=fill_color, alpha=0.15, label=rf"{int((1-alpha) * 100)}$\%$ CI")

        handles, labels = _ax.get_legend_handles_labels()
        # Reorder handles and labels (moving the last entry to the first position)
        if leged_ci_first:
            handles = [handles[-1]] + handles[:-1]
            labels = [labels[-1]] + labels[:-1]

        # Prettify plot
        sns.despine(ax=_ax)
        _ax.grid(alpha=0.35)

        if legend_outside:
            _ax.legend(handles=handles, labels=labels, loc="upper left",
                     bbox_to_anchor=(1, 1), fontsize=legend_fontsize, framealpha=1)
        else:
            _ax.legend(handles, labels,loc=0, fontsize=legend_fontsize)
        if not difference:
            _ax.set_aspect("equal")

        _ax.set_title(title)
        _ax.tick_params(axis="both", which="major")
        _ax.tick_params(axis="both", which="minor")

    bottom_row = [ax]
    for _ax in bottom_row:
        _ax.set_xlabel("Fractional rank statistic")

    # Only add y-labels to right left-most row
    axes[0].set_ylabel(ylab)

    # Remove unused axes entirely
    for _ax in axes[n_params:]:
        _ax.remove()

    f.tight_layout()
    return f


def _ranks_plot_sbc_ecdf_stacked_f(
        post_samples,
        prior_samples,
        difference=True,
        fig_size=None,
        param_names=None,
        legend_fontsize=14,
        fill_color="grey",
        leged_ci_first=True,
        legend_outside = True,
        **kwargs
):

    # Sanity checks
    check_posterior_prior_shapes(post_samples, prior_samples)

    # Store reference to number of parameters
    n_params = post_samples.shape[-1]

    # compute pit
    pit = np.sum(post_samples <= prior_samples[:, np.newaxis, :], axis=1) / post_samples.shape[1]
    ranks = np.sum(prior_samples[np.newaxis, :, :] <= prior_samples[:, np.newaxis, :], axis=1) / prior_samples.shape[0]


    n_row, n_col = 1, 1
    f, ax = plt.subplots(1, 1, figsize=fig_size)

    # Plot individual ecdf of parameters
    for j in range(ranks.shape[-1]):
        sorted_rank = np.sort(ranks[:, j])
        ecdf_single = np.sum(pit[np.newaxis, :, j] <= sorted_rank[:, np.newaxis], axis=1)/sorted_rank.shape[0]
        xx = sorted_rank
        yy = ecdf_single

        # Difference, if specified
        if difference:
            yy -= xx

        ax.plot(xx, yy, alpha=0.8, label=param_names[j], linewidth=1)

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
    titles = ["Rank ECDFs"]
    axes = [ax]

    for _ax, title in zip(axes, titles):
        _ax.fill_between(z, L, H, color=fill_color, alpha=0.2, label=rf"{int((1-alpha) * 100)}$\%$ Confidence Bands")

        handles, labels = _ax.get_legend_handles_labels()  
        # Reorder handles and labels (moving the last entry to the first position)
        if leged_ci_first:
            handles = [handles[-1]] + handles[:-1]
            labels = [labels[-1]] + labels[:-1]

        # Prettify plot
        sns.despine(ax=_ax)
        _ax.grid(alpha=0.35)

        if legend_outside:
            f.legend(handles=handles, labels=labels, loc="upper left",
                     bbox_to_anchor=(.97, .9), fontsize=legend_fontsize, framealpha=1)


        _ax.set_title(title)
        _ax.tick_params(axis="both", which="major")
        _ax.tick_params(axis="both", which="minor")


    bottom_row = [ax]
    for _ax in bottom_row:
        _ax.set_xlabel("Fractional rank statistic")

    # Only add y-labels to right left-most row
    axes[0].set_ylabel(ylab)

    # Remove unused axes entirely
    for _ax in axes[n_params:]:
        _ax.remove()

    f.tight_layout()
    return f


def plt_sbc_ecdf_f(model, stacked=False, difference=False, regen=False, figsize=None,
                   batch_size=500, n_samples=1000, ncol=None, legend_fontsize="x-small",
                   save=False, name="test", legend_outside=True, leged_ci_first=True):

    model.generate_validation_sims(regen=regen, batch_size=batch_size, n_samples=n_samples)

    if stacked:
        ncol = 1
    elif ncol is None:
        ncol = 2

    nrow = int(np.ceil(len(model.ode.prior.param_names)/ncol))
    if figsize is None:
        figsize = (4.5, nrow*2) if not stacked else (4.5, 4)

    if stacked:
        f = _my_plot_sbc_ecdf_stacked_f(model.norm_post_samples,
                                        model.validation_sims["parameters"],
                                        difference=difference,
                                        fig_size=figsize,
                                        param_names=model.ode.prior.param_names,
                                        legend_fontsize=legend_fontsize,
                                        fill_color="grey",
                                        leged_ci_first=leged_ci_first,
                                        legend_outside = legend_outside)
    else:
        f = _my_plot_sbc_ecdf(model.norm_post_samples,
                              model.validation_sims["parameters"],
                              param_names=model.ode.prior.param_names,
                              stacked=stacked, difference=difference, fig_size=figsize, n_row=nrow,
                              n_col=ncol, legend_fontsize=legend_fontsize)

    save_plot(name, save, f, plot_type="sbc_ecdf")


def _my_plot_recovery(
        post_samples,
        prior_samples,
        point_agg=np.median,
        uncertainty_agg=median_abs_deviation,
        param_names=None,
        fig_size=None,
        metric_fontsize=7,
        add_corr=True,
        add_r2=True,
        color="#8f2727",
        n_col=None,
        n_row=None,
        xlabel="Ground truth",
        ylabel="Estimated",
        ms=2,
        lw=2,
        hspace=0.0,
        **kwargs
):
    # Sanity check
    check_posterior_prior_shapes(post_samples, prior_samples)

    # Compute point estimates and uncertainties
    est = point_agg(post_samples, axis=1)
    if uncertainty_agg is not None:
        u = uncertainty_agg(post_samples, axis=1)

    # Determine n params and param names if None given
    n_params = prior_samples.shape[-1]
    if param_names is None:
        param_names = [f"$\\theta_{{{i}}}$" for i in range(1, n_params + 1)]

    # Determine number of rows and columns for subplots based on inputs
    if n_row is None and n_col is None:
        n_row = int(np.ceil(n_params / 6))
        n_col = int(np.ceil(n_params / n_row))
    elif n_row is None and n_col is not None:
        n_row = int(np.ceil(n_params / n_col))
    elif n_row is not None and n_col is None:
        n_col = int(np.ceil(n_params / n_row))

    # Initialize figure
    if fig_size is None:
        fig_size = (int(4 * n_col), int(4 * n_row))

    f, axarr = plt.subplots(n_row, n_col, figsize=fig_size, layout="constrained")

    f.suptitle("Recovery Plots", fontsize=12)

    # f.suptitle("Recovery Plots", fontsize=12, y=y)
    # turn axarr into 1D list
    axarr = np.atleast_1d(axarr)
    if n_col > 1 or n_row > 1:
        axarr_it = axarr.flat
    else:
        axarr_it = axarr

    for i, ax in enumerate(axarr_it):
        if i >= n_params:
            break

        # Add scatter and error bars
        if uncertainty_agg is not None:
            _ = ax.errorbar(prior_samples[:, i], est[:, i], yerr=u[:, i], fmt="o", alpha=0.3, color=color, ms=ms, lw=lw, **kwargs)
        else:
            _ = ax.scatter(prior_samples[:, i], est[:, i], alpha=0.3, color=color, **kwargs)

        # Make plots quadratic to avoid visual illusions
        lower = min(prior_samples[:, i].min(), est[:, i].min())
        upper = max(prior_samples[:, i].max(), est[:, i].max())
        eps = (upper - lower) * 0.1
        ax.set_xlim([lower - eps, upper + eps])
        ax.set_ylim([lower - eps, upper + eps])
        ax.plot(
            [ax.get_xlim()[0], ax.get_xlim()[1]],
            [ax.get_ylim()[0], ax.get_ylim()[1]],
            color="black",
            alpha=0.9,
            linestyle="dashed",
            lw=.7
        )

        # Add optional metrics and title
        if add_r2:
            r2 = r2_score(prior_samples[:, i], est[:, i])
            ax.text(
                0.025,
                0.94,
                "$R^2$ = {:.3f}".format(r2),
                horizontalalignment="left",
                verticalalignment="center",
                transform=ax.transAxes,
                size=metric_fontsize,
            )
        if add_corr:
            corr = np.corrcoef(prior_samples[:, i], est[:, i])[0, 1]
            ax.text(
                0.025,
                0.82,
                "$r$ = {:.3f}".format(corr),
                horizontalalignment="left",
                verticalalignment="center",
                transform=ax.transAxes,
                size=metric_fontsize,
            )
        ax.set_title(param_names[i], fontsize=10)
        if param_names[i] == "$i_{m0}$" or param_names[i] == "$i_{h0}$":
            ax.ticklabel_format(axis='both', style='sci', scilimits=(0,0))
        # Prettify
        sns.despine(ax=ax)
        ax.grid(alpha=0.35)
        ax.tick_params(axis="both", which="major")
        ax.tick_params(axis="both", which="minor")


    # Only add x-labels to the bottom row
    bottom_row = axarr if n_row == 1 else axarr[0] if n_col == 1 else axarr[n_row - 1, :]
    for _ax in bottom_row:
        _ax.set_xlabel(xlabel, labelpad=12)

    # Only add y-labels to right left-most row
    if n_row == 1:  # if there is only one row, the ax array is 1D
        axarr[0].set_ylabel(ylabel)
    # If there is more than one row, the ax array is 2D
    else:
        for _ax in axarr[:, 0]:
            _ax.set_ylabel(ylabel)

    # Remove unused axes entirely
    for _ax in axarr_it[n_params:]:
        _ax.remove()

    # f.tight_layout()
    f.get_layout_engine().set(hspace=hspace, wspace=0.1)

    return f


def my_plt_recovery(model, normalized=True, regen=False, batch_size=500, n_samples=1000,
                    ncols=2, save=False, name=None, figsize=None,
                    ms=2, lw=2, hspace=0.0, **kwargs):

    nrows = int(np.ceil(len(model.ode.prior.param_names) / ncols))
    if figsize is None:
        figsize = (ncols*1.8, nrows*1.8)
    model.generate_validation_sims(regen=regen, batch_size=batch_size, n_samples=n_samples)
    if normalized:
        f = _my_plot_recovery(model.norm_post_samples, model.validation_sims["parameters"],
                              param_names=model.ode.prior.param_names, fig_size=figsize,
                              n_col=ncols, n_row=nrows, ms=ms, lw=lw, hspace=hspace, **kwargs)
    else:
        f = _my_plot_recovery(model.denorm_post_samples, model.denorm_validation_sims_params,
                              param_names=model.ode.prior.param_names, fig_size=figsize,
                              n_col=ncols, n_row=nrows, ms=ms, lw=lw, hspace=hspace, **kwargs)

    save_plot(name, save, f, plot_type="inf_rec_plt")


def ___plt_n_ppc(model, prior_draws=None, n=1, plt_per_col=2, logscale=False, color="Blue",
              width=5.5, row_height=3.5, save=False, name=None):

    if prior_draws is None:
        prior_draws = model.ode.prior(n)["prior_draws"]
    else:
        n = prior_draws.shape[0]
    print(model.params_to_df(prior_draws))

    obs_data_n = []
    for i in range(n):
        obs_data = model.ode.sir_simulator(prior_draws[i], return_dict=False)
        obs_data_n.append(obs_data)

    n_features = obs_data.shape[-1]
    obs_data_n = np.array(obs_data_n)  #.reshape(n, -1, n_features)
    obs_data_for_net = model.configurator({"sim_data": obs_data_n}, inference=True)["summary_conditions"]

    # obs_data must have shape (1, T, features)
    nrows = int(np.ceil(n/plt_per_col))
    figsize = (width, nrows*row_height)

    l_samples = []
    l_sims = []
    for j in range(n):
        # Obtain 500 posterior draws given real data
        norm_post_samples = model.amortizer.sample({"summary_conditions": obs_data_for_net[j].reshape(1,-1,1)}, 500)
        # Undo standardization to get parameters on their original (unstandardized) scales
        post_samples = de_normalize_post_samples(norm_post_samples, model.ode.param_norm)

        # Remove parameters < 0 (ARE NOT POSSIBLE)
        samples = post_samples[np.sum(post_samples < 0, axis=1) == 0]
        l_samples.append(samples)

        # Re-simulations
        sims = []
        for i in range(samples.shape[0]):
            # Note - simulator returns 2D arrays of shape (T, 1), so we remove trailing dim
            sim_cases = model.ode.sir_simulator(samples[i], return_dict=False)
            sims.append(sim_cases)
        sims = np.array(sims)[:,:,0]  # select cases only, i.e. first feature dimension
        l_sims.append(sims)

    f, axs = plt.subplots(nrows, plt_per_col, figsize=figsize)
    plt.suptitle("Re-simulations")
    axs = axs.flatten()

    for i in range(n):
        # Compute quantiles for each t = 1,...,T
        qs_50 = np.quantile(l_sims[i], q=[0.25, 0.75], axis=0)
        qs_90 = np.quantile(l_sims[i], q=[0.05, 0.95], axis=0)
        qs_95 = np.quantile(l_sims[i], q=[0.025, 0.975], axis=0)

        # Plot median predictions and observed data
        axs[i].plot(np.median(l_sims[i], axis=0), label="Median predicted cases", color=color)
        axs[i].plot(obs_data_n[i,:,0], marker=".", label="Reported cases", color="black", linestyle="dashed", alpha=0.8, ms=2, lw=.8)

        # Add compatibility intervals (also called credible intervals)
        T_fill = l_sims[i].shape[1]
        axs[i].fill_between(range(T_fill), qs_50[0], qs_50[1], color=color, alpha=0.3, label="50% CI")
        axs[i].fill_between(range(T_fill), qs_90[0], qs_90[1], color=color, alpha=0.2, label="90% CI")
        axs[i].fill_between(range(T_fill), qs_95[0], qs_95[1], color=color, alpha=0.1, label="95% CI")

        # Grid and schmuck
        axs[i].grid(color="grey", linestyle="-", linewidth=0.25, alpha=0.35)
        axs[i].spines["right"].set_visible(False)
        axs[i].spines["top"].set_visible(False)
        axs[i].set_xlabel("Days")
        axs[i].set_ylabel(r"$\hat{c}_{obs}$")
        axs[i].minorticks_off()
        if logscale:
            axs[i].set_yscale("log")
        axs[i].legend(fontsize="x-small")
    plt.tight_layout()

    save_plot(name, save, f, plot_type="ppc")


def my_plt_n_ppc_f(model, prior_draws=None, n=1, plt_per_col=2, logscale=False, color="Blue",
                   width=5.5, row_height=3.5, save=False, name=None):

    if prior_draws is None:
        prior_draws = model.ode.prior(n)["prior_draws"]
    else:
        n = prior_draws.shape[0]
    print(model.params_to_df(prior_draws))

    obs_data_n = []
    for i in range(n):
        obs_data = model.ode.sir_simulator(prior_draws[i], return_dict=False)
        obs_data_n.append(obs_data)

    n_features = obs_data.shape[-1]
    obs_data_n = np.array(obs_data_n)  # shape (n, -1, n_features)
    obs_data_for_net = model.configurator({"sim_data": obs_data_n}, inference=True)["summary_conditions"]

    # obs_data must have shape (1, T, features)
    nrows = int(np.ceil(n/plt_per_col))
    figsize = (width, nrows*row_height)

    l_samples = []
    l_sims = []
    for j in range(n):
        # Obtain 500 posterior draws given real data
        # must keep dimension of observed data as (batch=1, T, features)
        norm_post_samples = model.amortizer.sample({"summary_conditions": obs_data_for_net[j][np.newaxis,:,:]}, 500)
        # Undo standardization to get parameters on their original (unstandardized) scales
        post_samples = de_normalize_post_samples(norm_post_samples, model.ode.param_norm)

        # Remove parameters < 0 (ARE NOT POSSIBLE)
        samples = post_samples[np.sum(post_samples < 0, axis=1) == 0]
        l_samples.append(samples)

        # Re-simulations
        sims = []
        for i in range(samples.shape[0]):
            # Note - simulator returns 2D arrays of shape (T, 1), so we remove trailing dim
            sim_cases = model.ode.sir_simulator(samples[i], return_dict=False)
            sims.append(sim_cases)
        sims = np.array(sims)[:,:,0]  # select cases only, i.e. first feature dimension
        l_sims.append(sims)

    f, axs = plt.subplots(nrows, plt_per_col, figsize=figsize)
    plt.suptitle("Re-Simulations")
    axs = axs.flatten()

    for i in range(n):
        # Compute quantiles for each t = 1,...,T
        qs_50 = np.quantile(l_sims[i], q=[0.25, 0.75], axis=0)
        qs_90 = np.quantile(l_sims[i], q=[0.05, 0.95], axis=0)
        qs_95 = np.quantile(l_sims[i], q=[0.025, 0.975], axis=0)

        # Plot median predictions and observed data
        axs[i].plot(np.median(l_sims[i], axis=0), label="Median predicted cases", color=color)
        axs[i].plot(obs_data_n[i,:,0], marker=".", label="Observed cases", color="black", linestyle="dashed", alpha=0.8, ms=2, lw=.8)

        # Add compatibility intervals (also called credible intervals)
        T_fill = l_sims[i].shape[1]
        axs[i].fill_between(range(T_fill), qs_50[0], qs_50[1], color=color, alpha=0.3, label="50% Confidence Interval")
        axs[i].fill_between(range(T_fill), qs_90[0], qs_90[1], color=color, alpha=0.2, label="90% Confidence Interval")
        axs[i].fill_between(range(T_fill), qs_95[0], qs_95[1], color=color, alpha=0.1, label="95% Confidence Interval")

        # Grid and schmuck
        axs[i].grid(color="grey", linestyle="-", linewidth=0.25, alpha=0.5)
        axs[i].set_xticks([0, 30, 60, 90])
        axs[i].spines["right"].set_visible(False)
        axs[i].spines["top"].set_visible(False)
        axs[i].set_xlabel("Days")
        axs[i].set_ylabel(r"$\hat{c}_{obs}$")
        axs[i].minorticks_off()
        if logscale:
            axs[i].set_yscale("log")
        if n % 2 != 0 and n > 1:
            if i == 0:
                lines, labels = axs[i].get_legend_handles_labels()
        else:
            axs[i].legend(fontsize="x-small")
        axs[i].set_title(f"Simulation {i+1}")

    if n % 2 != 0 and n > 1:
        axs[-1].axis("off")
        axs[-1].legend(lines, labels, loc="center left", fontsize="x-small")
        f.tight_layout()
        # Now we'll swap their positions after they've been created.
        pos = []
        for ax in axs:
            pos.append(ax.get_position())
        new_legend_pos = pos.pop(1)   # Remove the last item
        pos.append(new_legend_pos)
        for i, ax in enumerate(axs):
            ax.set_position(pos[i])
    else:
        f.tight_layout()

    save_plot(name, save, f, plot_type="ppc")
