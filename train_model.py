import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

DATA_PATH = "data/sequences"

X = []
y = []

print("Loading dataset...")

for gesture in os.listdir(DATA_PATH):

    gesture_path = os.path.join(DATA_PATH, gesture)

    if not os.path.isdir(gesture_path):
        continue

    for file in os.listdir(gesture_path):

        if file.endswith(".npy"):

            sample = np.load(
                os.path.join(gesture_path, file)
            )

            X.append(sample)
            y.append(gesture)

X = np.array(X)
y = np.array(y)

print("Dataset loaded")
print("X shape:", X.shape)
print("y shape:", y.shape)

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

y_cat = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_cat,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("Building model...")

model = Sequential([
    LSTM(
        64,
        return_sequences=True,
        input_shape=(30,63)
    ),

    Dropout(0.2),

    LSTM(
        128,
        return_sequences=False
    ),

    Dropout(0.2),

    Dense(
        64,
        activation="relu"
    ),

    Dense(
        y_cat.shape[1],
        activation="softmax"
    )
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

print("Training started...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    batch_size=16,
    callbacks=[early_stop]
)

os.makedirs("model", exist_ok=True)

model.save("model/lstm_gesture.h5")

np.save(
    "model/labels.npy",
    encoder.classes_
)

print("\nModel Saved!")
print("Labels Saved!")