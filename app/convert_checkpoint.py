import tensorflow as tf
from modelutil import load_model

# 1. Build the model architecture
model = load_model()

# 2. Load the checkpoint weights
checkpoint_path = "../models/checkpoint"   # path to the folder containing checkpoint, .data, .index
ckpt = tf.train.Checkpoint(model=model)
ckpt.restore(checkpoint_path).expect_partial()   # partial restore is fine

# 3. Save as a Keras 3 model file
model.save("../models/lipnet_model.keras")
print("✅ Saved Keras model as lipnet_model.keras")
