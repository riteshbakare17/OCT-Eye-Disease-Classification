"""Model definition: MobileNetV3Large transfer-learning classifier (4 classes).

Architecture
------------
Input (224x224x3, raw 0-255 pixels)
  -> MobileNetV3Large backbone (ImageNet weights, include_top=False,
     contains its own rescaling layer, output = 7x7x960 feature map)
  -> GlobalAveragePooling2D        (7x7x960 -> 960 numbers)
  -> Dropout(0.3)                  (regularisation)
  -> Dense(4, softmax)             (class probabilities)

The backbone is kept as ONE named layer so Grad-CAM can read its final
convolutional feature map directly (see gradcam.py).
"""
from __future__ import annotations

from tensorflow import keras

import config


def build_model(weights: str | None = "imagenet") -> keras.Model:
    """Create the classifier. Use weights=None only for offline code tests."""
    inputs = keras.Input(shape=config.INPUT_SHAPE, name="oct_image")

    backbone = keras.applications.MobileNetV3Large(
        input_shape=config.INPUT_SHAPE,
        include_top=False,            # drop the 1000-class ImageNet classifier
        weights=weights,
        include_preprocessing=True,   # rescaling is part of the backbone
        name=config.BACKBONE_NAME,
    )
    backbone.trainable = False        # stage 1: train only the new head

    # training=False keeps BatchNorm layers in inference mode, even when the
    # backbone is later unfrozen. This is the recommended fine-tuning recipe.
    x = backbone(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(config.DROPOUT_RATE, name="dropout")(x)
    outputs = keras.layers.Dense(config.NUM_CLASSES, activation="softmax",
                                 name="predictions")(x)
    return keras.Model(inputs, outputs, name="oct_mobilenetv3")


def compile_model(model: keras.Model, learning_rate: float) -> None:
    """Adam optimiser + cross-entropy loss for integer class labels."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )


def unfreeze_top_layers(model: keras.Model, num_layers: int) -> int:
    """Fine-tuning: make the last `num_layers` backbone layers trainable.

    BatchNormalization layers stay frozen because small batches make their
    statistics unstable. Returns the number of backbone layers now trainable.
    """
    backbone = model.get_layer(config.BACKBONE_NAME)
    backbone.trainable = True
    for layer in backbone.layers[:-num_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    return sum(1 for layer in backbone.layers if layer.trainable)


def count_parameters(model: keras.Model) -> dict:
    trainable = sum(int(w.numpy().size) for w in model.trainable_weights)
    total = int(model.count_params())
    return {"total": total, "trainable": trainable, "non_trainable": total - trainable}
