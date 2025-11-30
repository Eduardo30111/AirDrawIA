import os
import numpy as np
import tensorflow as tf
try:
    from tensorflow.keras import layers, models, callbacks, optimizers
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.datasets import mnist
except Exception:
    # Fallback para entornos con Keras standalone 3+
    from keras import layers, models, callbacks, optimizers
    from keras.preprocessing.image import ImageDataGenerator
    from keras.utils import to_categorical
    from keras.datasets import mnist

# --- Configuración ---
MODEL_PATH = "mnist_1_9_cnn.h5"
BATCH_SIZE = 128
EPOCHS = 20
IMG_SHAPE = (28, 28, 1)
NUM_CLASSES = 9

# --- Modelo CNN ligero (Buena relación precisión/latencia) ---
def build_model(input_shape=IMG_SHAPE, num_classes=NUM_CLASSES):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inp, out)
    return model

# --- Función de inferencia (para integrar en Kivy) ---
def predict_digit(loaded_model, image_28x28):
    """
    image_28x28: array numpy (28,28) con valores 0..1 (fondo=0, trazo=1)
    Devuelve: (digit, confidence) -> digit en 1..9
    """
    img = image_28x28.astype("float32")
    if img.ndim == 2:
        img = np.expand_dims(img, -1)
    img = np.expand_dims(img, 0)  # (1,28,28,1)
    preds = loaded_model.predict(img, verbose=0)[0]
    idx = np.argmax(preds)
    confidence = preds[idx]
    return int(idx + 1), float(confidence)

# --- Pipeline de entrenamiento encapsulado ---
def train():
    # Cargar y filtrar MNIST (1..9)
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    mask_train = (y_train >= 1) & (y_train <= 9)
    mask_test  = (y_test  >= 1) & (y_test  <= 9)

    x_train, y_train = x_train[mask_train], y_train[mask_train]
    x_test,  y_test  = x_test[mask_test],  y_test[mask_test]

    # Remap labels: 1->0, 2->1, ..., 9->8
    y_train = y_train - 1
    y_test  = y_test - 1

    # Normalizar y reshape
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test  = np.expand_dims(x_test, -1)

    # Data augmentation simple
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.08
    )
    datagen.fit(x_train)

    # Construir y compilar modelo
    model = build_model()
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    # Callbacks
    cb = [
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1)
    ]

    # Preparar etiquetas one-hot
    y_train_oh = to_categorical(y_train, NUM_CLASSES)
    y_test_oh  = to_categorical(y_test, NUM_CLASSES)

    # Entrenamiento con generator
    train_gen = datagen.flow(x_train, y_train_oh, batch_size=BATCH_SIZE)

    history = model.fit(
        train_gen,
        steps_per_epoch=max(1, len(x_train) // BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=(x_test, y_test_oh),
        callbacks=cb,
        verbose=2
    )

    # Evaluación final
    loss, acc = model.evaluate(x_test, y_test_oh, verbose=0)
    print(f"Evaluación final: loss={loss:.4f}, accuracy={acc*100:.2f}%")

    # Guardar modelo
    model.save(MODEL_PATH)
    print(f"Modelo guardado en {MODEL_PATH}")

    return model, (x_test, y_test_oh)


# Si se ejecuta como script, realiza el entrenamiento y una demo de predicción
if __name__ == "__main__":
    model, (x_test, y_test_oh) = train()
    # Demo de predicción usando el primer ejemplo de test
    sample = x_test[0].squeeze()  # (28,28)
    digit, conf = predict_digit(model, sample)
    print(f"Ejemplo: predicho {digit} con confianza {conf*100:.2f}%")
