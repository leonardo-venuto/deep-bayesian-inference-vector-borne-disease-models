import numpy as np
from scipy.integrate import solve_ivp

""" 
All ODE realted functions, simulation code and full ode model, sub-model specified in ODE_Model file
"""

RNG = np.random.default_rng()

STD_PARAMS = {
    # Mosquito compartment
    "beta_m": 0.15,  # Mosquito birth rate - notation in eq Lambda_m!!
    "a": 0.2,  # Mosquito biting rate
    "b_m": 0.6,  # Vector competence
    "mu_m": 0.1,  # Mosquito mortality rate
    "alpha_m": 0.1,  # Extrinsic incubation rate
    "N_m_MAX": 50,  # Mosquito carrying capacity per person

    # Human compartment
    "b_h": 0.6,  # Mosquito-to-human infection probability
    "alpha_h": 0.2,  # Intrinsic incubation rate
    "gamma_h": 0.2,  # Human recovery rate

    # Initial conditions
    "N0_m": 10,  # Mosquitos per person at t=0
    # "I0_m": 1.8e-5,  # Fraction of N0_m  # 1.8e-5
    # "I0_h": 1.8e-5,  # Fraction of N  # 1.8e-5
    "I0_m": 1e-5,  # Fraction of N0_m  # 1.8e-5
    "I0_h": 1e-5,  # Fraction of N  # 1.8e-5
    "R0_h": 0.5,  # Fraction of N

    # Noise
    "psi": 20.,  # Dispersion parameter

    # Others
    "r": 0.4,  # Fraction of observed cases
}

STD_PARAMS["E0_m"] = STD_PARAMS["I0_m"]
STD_PARAMS["E0_h"] = STD_PARAMS["I0_h"]

def _params_prior(draw_params=[]):

    p_from_distr = {
        # mosquito compartment
        "beta_m": RNG.lognormal(np.log(.15), .4),  # Mosquito birth rate - notation in eq Lambda_m!!
        "a": RNG.beta(3, 4) * 0.5,  # Biting rate
        "b_m": RNG.beta(2., 1.5),  # Vector competence
        "mu_m": RNG.lognormal(np.log(0.1), 0.4),  # Mosquito mortality rate
        "alpha_m": RNG.beta(2, 4) * 0.4,  # Extrinsic incubation rate
        "N_m_MAX": RNG.uniform(5, 100),  # Mosquito carrying capacity per person

        # # human compartment
        "b_h": RNG.beta(2., 1.5),  # Mosquito-to-human infection prob
        "alpha_h": RNG.beta(2, 3) * 0.5,  # Intrinsic incubation rate
        "gamma_h": RNG.lognormal(np.log(.18), .3),  # Human recovery rate

        # initial conditions
        "N0_m": RNG.uniform(0.5, 100),  # Mosquitos per person at t=0
        # "I0_m": RNG.uniform(0., 5e-4),  # Fraction of N0_m  # RNG.uniform(0., 5e-4)
        "I0_m": RNG.uniform(0., 1e-4),  # Fraction of N0_m  # RNG.uniform(0., 5e-4)
        "I0_h": RNG.uniform(1e-6, 1e-4),  # Fraction of N  # RNG.uniform(1e-6, 5e-4)
        "R0_h": RNG.uniform(0., 0.75),  # Fraction of N

        # noise
        "psi": RNG.uniform(0.1, 30),  # Dispersion parameter ---------------- TESTING FROM [0,100] - [0.1,30]
    }

    return np.array([p_from_distr[key] for key in draw_params])


def sir_ode(t, x, N, p_dict):
    p_dict = p_dict.copy()
    t = int(np.floor(t))

    # unpack parameters
    S_m, E_m, I_m, S_h, E_h, I_h, R_h, C, N_m = x

    tot_N_m_MAX = p_dict["N_m_MAX"] * N

    # Compute cross compartment parameters
    lambda_m = p_dict["a"] * p_dict["b_m"] * I_h / N
    lambda_h = p_dict["a"] * p_dict["b_h"] * I_m / N

    # Mosquito SEI
    S_m_new = p_dict["beta_m"] * (N_m) * (1 - (N_m / tot_N_m_MAX))
    E_m_new = lambda_m * S_m
    I_m_new = p_dict["alpha_m"] * E_m

    dS_m = np.clip(S_m_new - E_m_new - p_dict["mu_m"] * S_m, -S_m, tot_N_m_MAX)
    dE_m = np.clip(E_m_new - I_m_new - p_dict["mu_m"] * E_m, -E_m, tot_N_m_MAX)
    dI_m = np.clip(I_m_new - p_dict["mu_m"] * I_m, -I_m, tot_N_m_MAX)

    # Human SEIR
    E_h_new = lambda_h * S_h
    I_h_new = p_dict["alpha_h"] * E_h
    R_h_new = p_dict["gamma_h"] * I_h

    dS_h = np.clip(- E_h_new, -S_h, N)
    dE_h = np.clip(E_h_new - I_h_new, -E_h, N)
    dI_h = np.clip(I_h_new - R_h_new, -I_h, N)
    dR_h = np.clip(R_h_new, -R_h, N)

    dC = p_dict["r"] * I_h_new - C  # new cases as dC
    dN_m = dS_m + dE_m + dI_m

    return dS_m, dE_m, dI_m, dS_h, dE_h, dI_h, dR_h, dC, dN_m


def _sir_simulator(params_draws, p_dict, p_to_set, N=1e6, T=52, rescale={}, ts_vars=["C"],
                   noise=False, return_dict=False, weekly_ts=False, m="RK23", eps=1e-5):
    # set drawn parameters in parameter dictionary
    p_dict = p_dict.copy()
    for i, var in enumerate(p_to_set):
        p_dict[var] = params_draws[i]

    # Compute initial values from percentages
    R0_h = N * p_dict["R0_h"]
    E0_h = N * p_dict["E0_h"]
    I0_h = N * p_dict["I0_h"]

    # Mosquito population in absolute numbers
    N0_m = p_dict["N0_m"] * N
    E0_m = N0_m * p_dict["E0_m"]
    I0_m = N0_m * p_dict["I0_m"]

    # ODE initial values
    S0_m = N0_m - E0_m - I0_m
    S0_h = N - E0_h - I0_h - R0_h
    C0 = 0.

    x0 = S0_m, E0_m, I0_m, S0_h, E0_h, I0_h, R0_h, C0, N0_m

    # Vector of time points to evaluate
    t_vec = np.linspace(1, T, T)

    # Integrate using scipy
    sim = solve_ivp(sir_ode, (0., T), x0, t_eval=t_vec, args=(N, p_dict), method=m).y

    scale_c = 1 if "C" not in rescale.keys() else rescale["C"]
    scale_i_m = 1 if "I_m" not in rescale.keys() else rescale["I_m"]
    # scale_N_m = 1 if "N_m" not in rescale.keys() else rescale["N_m"]  # +++ N_m

    # Get cases
    C_obs = sim[7]
    I_m_obs = sim[2]  # +++ I_m
    N_m_obs = sim[8]  # +++ N_m
    # Add noise if desired
    if noise:
        reparam = convert_params(np.clip(C_obs, 0, N) + eps, p_dict["psi"])
        C_obs = RNG.negative_binomial(reparam[0], reparam[1])

        reparam_I_m = convert_params(I_m_obs + eps, p_dict["psi"])  # +++ I_m
        I_m_obs = RNG.negative_binomial(reparam_I_m[0], reparam_I_m[1])  # +++ I_m
        I_m_obs = I_m_obs / N_m_obs  # N_m_obs still noise less here # +++ I_m

        reparam_N_m = convert_params(N_m_obs + eps, p_dict["psi"])  # +++ N_m
        N_m_obs = RNG.negative_binomial(reparam_N_m[0], reparam_N_m[1])  # +++ N_m
    else:  # +++ I_m
        I_m_obs = I_m_obs / N_m_obs  # +++ I_m

    # Normalize and scale
    C_obs = C_obs.reshape(-1, 1) / N * scale_c
    N_m_obs = N_m_obs.reshape(-1, 1) / N  # +++ N_m
    I_m_obs = I_m_obs.reshape(-1, 1) * scale_i_m  # +++ I_m   -------------  ADD SCALE 10^5, 10^6?

    sim_dict = {
        "S_m": sim[0].reshape(-1,1),
        "E_m": sim[1].reshape(-1,1),
        "I_m": I_m_obs,
        "S_h": sim[3].reshape(-1,1) / N,
        "E_h": sim[4].reshape(-1,1) / N * scale_c,
        "I_h": sim[5].reshape(-1,1) / N * scale_c,
        "R_h": sim[6].reshape(-1,1) / N,
        "C": C_obs,
        "N_m": N_m_obs  # +++ N_m
    }

    if weekly_ts:
        sim_dict = reduce_to_weekly(sim_dict)

    if return_dict:
        return sim_dict
    else:
        return np.concatenate([sim_dict[var] for var in ts_vars], axis=1)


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

    if not inference:
        # Extract prior draws and z-standardize with previously computed means
        params = forward_dict["prior_draws"].astype(np.float32)

        if param_norm["normalize"]:
            params = (params - param_norm["prior_means"]) / param_norm["prior_stds"]

        out_dict["parameters"] = params[idx_keep]

    return out_dict


def get_normalization_dict(normalize, prior):
    dict = {"normalize": normalize}
    if normalize:
        prior_means, prior_stds = prior.estimate_means_and_stds()
        dict["prior_means"] = prior_means
        dict["prior_stds"] = prior_stds
    return dict


def reduce_to_weekly(data):
    """
    :param data: np.array or dict of np.arrays
    :return: data reduced to weekly (i.e. summed over 7 days)
    """
    # get the max idx that is a multiple of 7 to reduce to weekly
    ts_len = data["C"].shape[0] if type(data) is dict else data.shape[0]

    n_weeks = ts_len // 7
    n_weeks = n_weeks + 1 if (n_weeks + 1) * 7 <= ts_len else n_weeks
    max_t = n_weeks * 7

    # sum over the week
    if type(data) is dict:
        for key in data.keys():
            data[key] = data[key][:max_t].reshape(-1, n_weeks, 7).sum(axis=2).reshape(-1, 1)
            if "_m" and "C" not in key:  # not "_m" works also for SIR without mosquito compartments
                data[key] /= 7  # re-normalize human compartment over week
    else:
        data = data[:max_t].reshape(-1, n_weeks, 7).sum(axis=2).reshape(-1, 1)
    return data


def convert_params(mu, phi):
    """Helper function to convert mean/dispersion parameterization of a negative binomial to N and p,
    as expected by numpy.

    See https://en.wikipedia.org/wiki/Negative_binomial_distribution#Alternative_formulations
    """

    r = phi
    p = r / (r + mu)
    return r, p


def get_param_t_array(param_n:[], tn:[], delta_tn:[], T=50, include_t0=False):
    """Returns array of length T with param values at time t
    Must be len(param) == len(tn)+1 == len(delta_tn)+1
    :param param_n: list of param values at time tn
    :param tn: list of change points tn
    :param delta_tn: list of durations of change points
    :param T: max time
    :param include_t0: if the parameter value for t0 should be included
    :return:
    """
    # add max time to tn
    tn_ = tn.copy()
    tn_.append(T)

    param_t = []

    if include_t0:
        param_t.append(np.array([param_n[0]]))

    # initial parameter value up to first change point t[0] == t1
    p0 = np.array([param_n[0]] * int(tn_[0]))
    param_t.append(p0)

    for i in range(len(tn_)-1):

        if delta_tn[i] == 1:
            ptn = np.array([param_n[i+1]] * int(tn_[i+1] - tn_[i]))
        else:
            ptn = np.linspace(param_n[i], param_n[i+1], int(delta_tn[i]))
            ptn = np.append(ptn, np.array([param_n[i+1]] * int(tn_[i+1] - tn_[i] - delta_tn[i])))
        param_t.append(ptn)

    return np.concatenate(param_t, axis=0)
