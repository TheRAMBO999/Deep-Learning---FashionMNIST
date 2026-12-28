"""Train a conditional VAE (CVAE) on Fashion-MNIST.

Run from the repo root:  python src/train_cvae.py
Saves the encoder and decoder to models/ and the training history to results/.
"""
import json

import tensorflow as tf

from config import LATENT_DIM, MODEL_DIR, PROJECT_ROOT, RANDOM_SEED
from data import load_fashion_mnist

RESULTS_DIR = PROJECT_ROOT / "results"
EPOCHS = 40
BATCH_SIZE = 128


@tf.keras.utils.register_keras_serializable(package="cvae")
class Sampling(tf.keras.layers.Layer):
    """Reparameterization trick: z = mean + sigma * epsilon."""

    def call(self, inputs):
        mean, log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * epsilon


def build_models():
    # Encoder: (image, one-hot label) -> (z_mean, z_log_var, z)
    image_input = tf.keras.Input(shape=(28, 28, 1))
    label_input = tf.keras.Input(shape=(10,))
    x = tf.keras.layers.Rescaling(1 / 255)(image_input)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Concatenate()([x, label_input])
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    z_mean = tf.keras.layers.Dense(LATENT_DIM)(x)
    z_log_var = tf.keras.layers.Dense(LATENT_DIM)(x)
    z = Sampling()([z_mean, z_log_var])
    encoder = tf.keras.Model(
        [image_input, label_input],
        [z_mean, z_log_var, z],
        name="cvae_encoder",
    )

    # Decoder: (latent vector, one-hot label) -> image with values in [0, 1]
    latent_input = tf.keras.Input(shape=(LATENT_DIM,))
    decoder_label = tf.keras.Input(shape=(10,))
    x = tf.keras.layers.Concatenate()([latent_input, decoder_label])
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dense(784, activation="sigmoid")(x)
    output = tf.keras.layers.Reshape((28, 28, 1))(x)
    decoder = tf.keras.Model(
        [latent_input, decoder_label], output, name="cvae_decoder"
    )
    return encoder, decoder


class CVAE(tf.keras.Model):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def train_step(self, data):
        images, labels = data
        with tf.GradientTape() as tape:
            mean, log_var, z = self.encoder([images, labels], training=True)
            reconstruction = self.decoder([z, labels], training=True)

            # Per-image reconstruction loss (sum over pixels)
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(
                    tf.keras.losses.binary_crossentropy(
                        images / 255.0, reconstruction
                    ),
                    axis=(1, 2),
                )
            )
            # KL divergence between q(z|x, y) and N(0, I)
            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(
                    1 + log_var - tf.square(mean) - tf.exp(log_var),
                    axis=1,
                )
            )
            total_loss = reconstruction_loss + kl_loss

        gradients = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_weights))
        return {
            "loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "kl_loss": kl_loss,
        }


def main():
    # Fix all seeds for reproducibility
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    (x_train, y_train), _ = load_fashion_mnist()
    x_train = x_train.astype("float32")[..., None]
    y_train = tf.keras.utils.to_categorical(y_train, 10)

    encoder, decoder = build_models()
    cvae = CVAE(encoder, decoder)
    cvae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3))

    history = cvae.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[
            # Halve the learning rate when the loss stops improving
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="loss", factor=0.5, patience=3, min_lr=1e-5
            ),
            # Stop early and keep the best weights
            tf.keras.callbacks.EarlyStopping(
                monitor="loss", patience=6, restore_best_weights=True
            ),
        ],
    )

    # Save training curves for the report
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "cvae_history.json", "w") as f:
        json.dump(
            {k: [float(v) for v in vals] for k, vals in history.history.items()},
            f,
            indent=2,
        )

    # Save the models (the app only needs the decoder)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    encoder.save(MODEL_DIR / "cvae_encoder.keras")
    decoder.save(MODEL_DIR / "cvae_decoder.keras")
    print(f"CVAE models saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()