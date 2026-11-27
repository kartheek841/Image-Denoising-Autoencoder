import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from skimage.metrics import structural_similarity as ssim
from skimage.filters import median
from skimage.morphology import disk


# ============================================================
# 1. Reproducibility
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# 2. Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)


# ============================================================
# 3. Load MNIST
# ============================================================

print("Loading MNIST dataset...")

(x_train, _), (x_test, _) = mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = x_train[..., np.newaxis]
x_test = x_test[..., np.newaxis]

# Manageable dataset size for CPU training
x_train = x_train[:20000]
x_test = x_test[:3000]

print(f"Training images: {len(x_train)}")
print(f"Test images: {len(x_test)}")


# ============================================================
# 4. Noise generation
# ============================================================

def add_gaussian_noise(images, sigma=0.25):
    noisy = images + np.random.normal(
        0,
        sigma,
        images.shape
    )

    return np.clip(
        noisy,
        0,
        1
    ).astype("float32")


def add_salt_pepper_noise(images, amount=0.12):
    noisy = images.copy()

    random_values = np.random.random(images.shape)

    noisy[random_values < amount / 2] = 0.0
    noisy[random_values > 1 - amount / 2] = 1.0

    return noisy.astype("float32")


def add_poisson_noise(images):
    vals = 2 ** 8

    noisy = np.random.poisson(
        images * vals
    ) / float(vals)

    return np.clip(
        noisy,
        0,
        1
    ).astype("float32")


def make_noisy(images, noise_type):

    if noise_type == "gaussian":
        return add_gaussian_noise(images)

    elif noise_type == "salt_pepper":
        return add_salt_pepper_noise(images)

    elif noise_type == "poisson":
        return add_poisson_noise(images)

    else:
        raise ValueError(
            f"Unknown noise type: {noise_type}"
        )


# ============================================================
# 5. Build Denoising Autoencoder
# ============================================================

def build_autoencoder():

    inp = layers.Input(
        shape=(28, 28, 1)
    )

    # ========================================================
    # Encoder
    # ========================================================

    x = layers.Conv2D(
        16,
        (3, 3),
        activation="relu",
        padding="same",
        strides=2
    )(inp)

    x = layers.Conv2D(
        8,
        (3, 3),
        activation="relu",
        padding="same",
        strides=2
    )(x)

    # ========================================================
    # Decoder
    # ========================================================

    x = layers.Conv2DTranspose(
        8,
        kernel_size=3,
        activation="relu",
        padding="same",
        strides=2
    )(x)

    x = layers.Conv2DTranspose(
        16,
        kernel_size=3,
        activation="relu",
        padding="same",
        strides=2
    )(x)

    out = layers.Conv2D(
        1,
        kernel_size=(3, 3),
        activation="sigmoid",
        padding="same"
    )(x)

    model = models.Model(
        inp,
        out,
        name="denoising_autoencoder"
    )

    # SAME LOSS FOR ALL THREE NOISE TYPES
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="mse"
    )

    return model


# ============================================================
# 6. Evaluation metrics
# ============================================================

def mse_score(clean, predicted):

    return float(
        np.mean(
            (clean - predicted) ** 2
        )
    )


def psnr_score(clean, predicted):

    mse = np.mean(
        (clean - predicted) ** 2
    )

    if mse == 0:
        return float("inf")

    return float(
        10 * np.log10(1.0 / mse)
    )


def mean_ssim(clean, predicted):

    scores = []

    for i in range(len(clean)):

        score = ssim(
            clean[i, ..., 0],
            predicted[i, ..., 0],
            data_range=1.0
        )

        scores.append(score)

    return float(
        np.mean(scores)
    )


# ============================================================
# 7. Median filter baseline
# ============================================================

def median_filter_batch(images):

    output = np.empty_like(images)

    for i in range(len(images)):

        output[i, ..., 0] = median(
            images[i, ..., 0],
            footprint=disk(1)
        )

    return output


# ============================================================
# 8. Train and evaluate
# ============================================================

noise_types = [
    "gaussian",
    "salt_pepper",
    "poisson"
]

results = []
examples = {}


for noise_index, noise_type in enumerate(noise_types):

    print("\n")
    print("=" * 75)
    print(f"TRAINING AUTOENCODER FOR: {noise_type.upper()}")
    print("=" * 75)

    # --------------------------------------------------------
    # Clear previous TensorFlow model/session
    # --------------------------------------------------------

    tf.keras.backend.clear_session()

    # Use a different deterministic seed for each experiment
    current_seed = SEED + noise_index

    random.seed(current_seed)
    np.random.seed(current_seed)
    tf.random.set_seed(current_seed)

    # --------------------------------------------------------
    # Generate training data
    # --------------------------------------------------------

    train_noisy = make_noisy(
        x_train,
        noise_type
    )

    train_clean = x_train.copy()

    # --------------------------------------------------------
    # Print noise statistics
    # --------------------------------------------------------

    print("\nTraining noisy-data statistics:")
    print(f"Minimum : {train_noisy.min():.6f}")
    print(f"Maximum : {train_noisy.max():.6f}")
    print(f"Mean    : {train_noisy.mean():.6f}")
    print(f"Std     : {train_noisy.std():.6f}")

    # --------------------------------------------------------
    # Explicit train/validation split
    # --------------------------------------------------------

    validation_size = 2000

    train_input = train_noisy[:-validation_size]
    train_target = train_clean[:-validation_size]

    validation_input = train_noisy[-validation_size:]
    validation_target = train_clean[-validation_size:]

    print("\nTraining samples :", len(train_input))
    print("Validation samples:", len(validation_input))

    # --------------------------------------------------------
    # Build fresh model
    # --------------------------------------------------------

    model = build_autoencoder()

    print("\nModel architecture:")
    model.summary()

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print("\nStarting training...\n")

    history = model.fit(
        train_input,
        train_target,

        validation_data=(
            validation_input,
            validation_target
        ),

        epochs=25,
        batch_size=128,
        shuffle=True,

        callbacks=[
            early_stopping
        ],

        verbose=1
    )

    # --------------------------------------------------------
    # Print final training information
    # --------------------------------------------------------

    best_epoch = int(
        np.argmin(
            history.history["val_loss"]
        )
    ) + 1

    best_val_loss = min(
        history.history["val_loss"]
    )

    print("\nTraining completed.")
    print(f"Best epoch     : {best_epoch}")
    print(f"Best val loss  : {best_val_loss:.8f}")

    # --------------------------------------------------------
    # Generate test noise
    # --------------------------------------------------------

    noisy_test = make_noisy(
        x_test,
        noise_type
    )

    print("\nTest noisy-data statistics:")
    print(f"Minimum : {noisy_test.min():.6f}")
    print(f"Maximum : {noisy_test.max():.6f}")
    print(f"Mean    : {noisy_test.mean():.6f}")
    print(f"Std     : {noisy_test.std():.6f}")

    # --------------------------------------------------------
    # Autoencoder prediction
    # --------------------------------------------------------

    predicted_autoencoder = model.predict(
        noisy_test,
        batch_size=128,
        verbose=0
    )

    print("\nAutoencoder prediction statistics:")
    print(
        f"Minimum : {predicted_autoencoder.min():.6f}"
    )
    print(
        f"Maximum : {predicted_autoencoder.max():.6f}"
    )
    print(
        f"Mean    : {predicted_autoencoder.mean():.6f}"
    )
    print(
        f"Std     : {predicted_autoencoder.std():.6f}"
    )

    # --------------------------------------------------------
    # Median filter prediction
    # --------------------------------------------------------

    predicted_median = median_filter_batch(
        noisy_test
    )

    # ========================================================
    # Autoencoder metrics
    # ========================================================

    ae_mse = mse_score(
        x_test,
        predicted_autoencoder
    )

    ae_psnr = psnr_score(
        x_test,
        predicted_autoencoder
    )

    ae_ssim = mean_ssim(
        x_test,
        predicted_autoencoder
    )

    # ========================================================
    # Median filter metrics
    # ========================================================

    median_mse = mse_score(
        x_test,
        predicted_median
    )

    median_psnr = psnr_score(
        x_test,
        predicted_median
    )

    median_ssim = mean_ssim(
        x_test,
        predicted_median
    )

    # ========================================================
    # Store results
    # ========================================================

    results.append({
        "noise_type": noise_type,
        "method": "Denoising Autoencoder",
        "mse": ae_mse,
        "psnr_db": ae_psnr,
        "ssim": ae_ssim
    })

    results.append({
        "noise_type": noise_type,
        "method": "Median Filter",
        "mse": median_mse,
        "psnr_db": median_psnr,
        "ssim": median_ssim
    })

    # ========================================================
    # Store examples
    # ========================================================

    examples[noise_type] = {
        "clean": x_test[:5],
        "noisy": noisy_test[:5],
        "autoencoder": predicted_autoencoder[:5],
        "median": predicted_median[:5]
    }

    # ========================================================
    # Print current noise results
    # ========================================================

    print("\n")
    print("-" * 75)
    print(f"RESULTS FOR {noise_type.upper()}")
    print("-" * 75)

    print(
        f"Autoencoder | "
        f"MSE: {ae_mse:.6f} | "
        f"PSNR: {ae_psnr:.4f} dB | "
        f"SSIM: {ae_ssim:.6f}"
    )

    print(
        f"Median Filter | "
        f"MSE: {median_mse:.6f} | "
        f"PSNR: {median_psnr:.4f} dB | "
        f"SSIM: {median_ssim:.6f}"
    )


# ============================================================
# 9. Save metrics
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    RESULTS / "metrics.csv",
    index=False
)


# ============================================================
# 10. Print final results
# ============================================================

print("\n")
print("=" * 75)
print("FINAL RESULTS")
print("=" * 75)

print(
    results_df.to_string(
        index=False
    )
)

print("\n")
print(
    f"Metrics saved to: "
    f"{RESULTS / 'metrics.csv'}"
)


# ============================================================
# 11. Reconstruction visualization
# ============================================================

fig, axes = plt.subplots(
    3,
    4,
    figsize=(10, 8)
)

for row, noise_type in enumerate(
    noise_types
):

    example = examples[noise_type]

    axes[row, 0].imshow(
        example["clean"][0, ..., 0],
        cmap="gray"
    )

    axes[row, 0].set_title(
        f"{noise_type}\nClean"
    )

    axes[row, 1].imshow(
        example["noisy"][0, ..., 0],
        cmap="gray"
    )

    axes[row, 1].set_title(
        "Noisy"
    )

    axes[row, 2].imshow(
        example["autoencoder"][0, ..., 0],
        cmap="gray"
    )

    axes[row, 2].set_title(
        "Autoencoder"
    )

    axes[row, 3].imshow(
        example["median"][0, ..., 0],
        cmap="gray"
    )

    axes[row, 3].set_title(
        "Median Filter"
    )

    for col in range(4):

        axes[row, col].axis(
            "off"
        )


plt.tight_layout()

plt.savefig(
    RESULTS / "reconstruction_examples.png",
    dpi=180
)

plt.close()


# ============================================================
# 12. Metric comparison plot
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 4)
)

metrics = [
    ("mse", "MSE"),
    ("psnr_db", "PSNR (dB)"),
    ("ssim", "SSIM")
]

for ax, (metric, title) in zip(
    axes,
    metrics
):

    pivot = results_df.pivot(
        index="noise_type",
        columns="method",
        values=metric
    )

    pivot.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("Noise Type")
    ax.set_ylabel(title)

    ax.legend(
        fontsize=8
    )

    ax.tick_params(
        axis="x",
        rotation=0
    )


plt.tight_layout()

plt.savefig(
    RESULTS / "metric_comparison.png",
    dpi=180
)

plt.close()


# ============================================================
# 13. Finish
# ============================================================

print(
    f"Figures saved to: {RESULTS}"
)

print("\nExperiment completed successfully.")