# Training settings

# ODE model file name
current_model = "vSIR_CNmIm_sub_f_mx0_psi_no_un"

# Summary network configuration file
net_settings = "Sum_net_final"

manual_addition = ""

manual_selection = ""

epochs = 50
batch_size = 32
mini_batches = 500
# multiplier for cosine lr decay - avoids lr to zero
M = 1.5
# optimizer
initial_lr = 0.0005
