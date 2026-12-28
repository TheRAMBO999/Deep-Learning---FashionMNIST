import tensorflow as tf


def build_tuned_model(params):
    layers = [
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Rescaling(1.0 / 255),
    ]
    if params["augment"]:
        layers += [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomTranslation(0.08, 0.08),
            tf.keras.layers.RandomRotation(0.05),
        ]
    for block in range(params["n_blocks"]):
        filters = params["base_filters"] * (2**block)
        for _ in range(params["conv_per_block"]):
            layers += [
                tf.keras.layers.Conv2D(
                    filters, (3, 3), padding="same", use_bias=False
                ),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Activation("relu"),
            ]
        layers += [
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(params["dropout"]),
        ]
    layers.append(tf.keras.layers.GlobalAveragePooling2D())
    if params["dense_units"] > 0:
        layers += [
            tf.keras.layers.Dense(params["dense_units"], activation="relu"),
            tf.keras.layers.Dropout(params["dropout"]),
        ]
    layers.append(tf.keras.layers.Dense(10, activation="softmax"))

    model = tf.keras.Sequential(layers)
    if params["optimizer"] == "adamw":
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=params["lr"],
            weight_decay=params["weight_decay"],
        )
    else:
        optimizer = tf.keras.optimizers.SGD(
            learning_rate=params["lr"],
            momentum=0.9,
            nesterov=True,
            weight_decay=params["weight_decay"],
        )
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
