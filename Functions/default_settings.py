import os

MAIN_DIR = "deep-bayesian-inference-vector-borne-disease-models"  # Main directory name for training scripts running on cluster
SAVED_MODELS_PATH = os.path.join(".", "Saved_Models")
ODE_MODELS_FOLDER_NAME = "ODE_Models"
NET_SETTINGS_FOLDER_NAME = "Network_Settings"
LOSS_LOG_FILE = os.path.join(".", MAIN_DIR, "loss_log.csv")

RAW_PARAM_NAMES = {
    "beta_m": r"$\Lambda_m$",
    "a": r"$a$",
    "b_m": r"$b_m$",
    "mu_m": r"$\mu_m$",
    "alpha_m": r"$\alpha_m$",
    "N_m_MAX": r"$k$",
    "b_h": r"$b_h$",
    "alpha_h": r"$\alpha_h$",
    "gamma_h": r"$\gamma_h$",
    "N0_m": r"$n_{m0}$",
    "I0_m": r"$i_{m0}$",
    "I0_h": r"$i_{h0}$",
    "R0_h": r"$r_{h0}$",
    "psi": r"$\psi$"
}
