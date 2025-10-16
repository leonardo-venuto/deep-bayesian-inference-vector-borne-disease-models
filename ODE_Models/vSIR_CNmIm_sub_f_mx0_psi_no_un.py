import numpy as np
from bayesflow.simulation import Prior, Simulator
from functools import partial
from Functions.my_base_functions import clean_import_module

d_set = clean_import_module("Functions.default_settings", "d_set")
ode_f = clean_import_module("Functions.ode_functions", "ode_f")

RNG = np.random.default_rng()

"""
Model description:
"""

# Simulation settings

var_params = ["beta_m", "a", "mu_m", "alpha_m",
              "N0_m", "I0_m", "I0_h", "R0_h", "psi"]

config = {"T": 90, "N": 1e6, "ts_vars": ["C", "N_m", "I_m"], "rescale": {"C": 1e5, "I_m": 1e5},
          "noise": True, "normalize_params": True, "log1p": True,
          "reduce_to_weekly": False, "var_params": var_params
          }

# all_params = ["beta_m", "a", "b_m", "mu_m", "alpha_m", "N_m_MAX",
#               "b_h", "alpha_h", "gamma_h",
#               "N0_m", "I0_m", "I0_h", "R0_h"]

param_names = [d_set.RAW_PARAM_NAMES[key] for key in var_params]

params_prior = partial(ode_f._params_prior, draw_params=var_params)

sir_simulator = partial(ode_f._sir_simulator, p_dict=ode_f.STD_PARAMS, p_to_set=var_params,
                        N=config["N"], T=config["T"], rescale=config["rescale"],
                        ts_vars=config["ts_vars"], noise=config["noise"],
                        weekly_ts=config["reduce_to_weekly"])

# declaration of Prior and Simulator objects
prior = Prior(prior_fun=params_prior, param_names=param_names)
simulator = Simulator(simulator_fun=sir_simulator)

param_norm = ode_f.get_normalization_dict(config["normalize_params"], prior)
param_norm["log1p"] = config["log1p"]  # add log1p to normalization dict for configurator function
