import os
import tensorflow as tf
from bayesflow.networks import TimeSeriesTransformer

net_type = "tr"
# net_specific = os.path.basename(__file__).split("Sum_net_tuning_")[-1].split('.')[0]
net_summary = f"{net_type}_f"  # f"{net_type}_{net_specific}"

n_coupling_layers = 6

summary_net_settings = {
    "n_fc": 2,  # number of fully connected dense layers - default 2
    "sum_dim": 20,  # dimension of summary - default 10 - A -- SET TO 20
    "n_attention_blocks": 8,  # number of attention blocks - default 2 - B
}

attention_settings = {
    "key_dim": 32,
    "num_heads": 4,
    "dropout": 0.01
}

dense_settings = {
    "units": 64,
    "activation": "relu",
    "kernel_initializer": "glorot_uniform"
}
coupling_settings = {
    # default units=128, activation="relu"
    "dense_args": dict(units=128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    "num_dense": 2,  # default 2
}
# net_summary = f"{net_type}_{n_coupling_layers}cl_nfc{summary_net_settings['n_fc']}_sd{summary_net_settings['sum_dim']}_nab{summary_net_settings['n_attention_blocks']}_kd{attention_settings['key_dim']}_nh{attention_settings['num_heads']}_u{dense_settings['units']}"


def get_summary_net(input_dim=1):
    net = TimeSeriesTransformer(input_dim=input_dim,
                                attention_settings=attention_settings,
                                dense_settings=dense_settings,
                                num_dense_fc=summary_net_settings["n_fc"],
                                summary_dim=summary_net_settings["sum_dim"],
                                num_attention_blocks=summary_net_settings["n_attention_blocks"],
                                template_type="lstm",
                                bidirectional=False,
                                template_dim=64)

    return net


# if imput dimension > 1, summery_net MUST be overwritten
# by calling get_summary_net(input_dim) before passing to amortizer
summary_net = get_summary_net(input_dim=1)