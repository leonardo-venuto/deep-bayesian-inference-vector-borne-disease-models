import sys
import Training_settings_interactive as t_set  # SPECIAL----
import Functions.hf_vector_sir as vsir_f
import Functions.default_settings as d_set
import datetime
import numpy as np
import csv
import tensorflow as tf

# Tuning of summary network
# t_set.net_settings = f"{t_set.net_settings}{sys.argv[1]}"  # for summary network tuning
t_set.current_model = f"{t_set.current_model}{sys.argv[1]}"

# Print tf version and available devices
print("TensorFlow Version " + tf.__version__)
for dev in tf.config.list_physical_devices(): print(dev)

bf_model = vsir_f.clean_import_bf_net(model_name=t_set.current_model,
                                      alias="bf_model",
                                      nn_file=t_set.net_settings,
                                      configure_input=vsir_f.configure_input,
                                      check_settings=True,
                                      name_add=t_set.manual_addition,
                                      main_dir=d_set.MAIN_DIR)

# Calculate decay steps for default cosine decay
# optimizer = tf.keras.optimizers.Adam(t_set.initial_lr, global_clipnorm=1.0)
schedule = tf.keras.optimizers.schedules.CosineDecay(t_set.initial_lr,
                                                     t_set.M * t_set.mini_batches * t_set.epochs,
                                                     name="lr_decay")
optimizer = tf.keras.optimizers.Adam(schedule, global_clipnorm=1.0)

# Training
print(f"Starting training for {bf_model.model_name} - {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

h = bf_model.trainer.train_online(epochs=t_set.epochs, iterations_per_epoch=t_set.mini_batches,
                                  batch_size=t_set.batch_size, validation_sims=200, optimizer=optimizer)

print(f"Finished training for {bf_model.model_name} - {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Print average validation loss for last n epochs
last_n_epochs = 5
avg_final_val_loss = np.round(np.mean(h['val_losses'][-last_n_epochs:]), 4)

print(f"Average validation loss for last {last_n_epochs} epochs: {avg_final_val_loss:.3f}")

# Write average validation loss to loss log file
with open(d_set.LOSS_LOG_FILE, 'a', newline='') as csvfile:
    csv_writer = csv.writer(csvfile)
    # Write a new row with variables
    csv_writer.writerow([bf_model.model_name, avg_final_val_loss])
