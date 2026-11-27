# Image Denoising Using Autoencoders

An end-to-end deep-learning project that investigates how effectively a convolutional denoising autoencoder can recover clean handwritten images from noisy inputs, compared with a traditional median-filtering approach.

## Project Question

How effectively can a neural network learn to reconstruct clean images from noisy observations, and how does its performance compare with a traditional image-processing technique?

## Dataset

The project uses the **MNIST handwritten digit dataset**.

Three types of synthetic noise were applied to the images:

- Gaussian noise
- Salt-and-pepper noise
- Poisson noise

The same denoising autoencoder architecture and training approach were used across the different noise types to enable a consistent comparison.

## Approach

### Denoising Autoencoder

A convolutional autoencoder was trained to map noisy images to their corresponding clean MNIST images.

The model learns a lower-dimensional representation of the corrupted input and reconstructs the clean image from that representation.

### Baseline

The neural-network approach was compared against a traditional **median filter**, which serves as a non-learning image-processing baseline.

### Evaluation Metrics

The methods were evaluated using:

- **Mean Squared Error (MSE)** — measures pixel-level reconstruction error
- **Peak Signal-to-Noise Ratio (PSNR)** — measures reconstruction quality based on signal-to-noise ratio
- **Structural Similarity Index (SSIM)** — evaluates structural similarity between reconstructed and original images

## Results

The denoising autoencoder outperformed the median-filter baseline across all three noise types.

| Noise Type | Method | MSE | PSNR (dB) | SSIM |
|---|---|---:|---:|---:|
| Gaussian | Denoising Autoencoder | 0.004674 | 23.30 | 0.919 |
| Gaussian | Median Filter | 0.016192 | 17.91 | 0.606 |
| Salt-and-Pepper | Denoising Autoencoder | 0.004979 | 23.03 | 0.934 |
| Salt-and-Pepper | Median Filter | 0.010086 | 19.96 | 0.901 |
| Poisson | Denoising Autoencoder | 0.001147 | 29.40 | 0.983 |
| Poisson | Median Filter | 0.001835 | 27.36 | 0.979 |

For example, under Gaussian noise, the autoencoder reduced MSE from **0.016192** with median filtering to **0.004674**, while improving PSNR from **17.91 dB** to **23.30 dB**.

## Key Takeaways

This project demonstrates:

- Representation learning using neural networks
- Convolutional autoencoders for image reconstruction
- Application of deep learning to image denoising
- Comparison between a learned model and a classical image-processing baseline
- Quantitative evaluation using multiple image-quality metrics
- Debugging and iterative improvement of a machine-learning implementation
- Reproducible Python experimentation

## Project Structure

```text
image-denoising-autoencoder/
├── results/
│   ├── metrics.csv
│   ├── metric_comparison.png
│   └── reconstruction_examples.png
├── src/
│   └── train_and_evaluate.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Results and Visualizations

The `results/` directory contains:

- `metrics.csv` — quantitative evaluation results
- `metric_comparison.png` — comparison of MSE, PSNR, and SSIM
- `reconstruction_examples.png` — examples of noisy inputs and reconstructed images

## Run Locally

Create and activate a Python virtual environment:

```bash
python -m venv .venv
```

### Windows

```bash
.venv\Scripts\activate
```

### macOS/Linux

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the experiment:

```bash
python src/train_and_evaluate.py
```

The script downloads the MNIST dataset through Keras, generates the different noise types, trains the denoising autoencoder, evaluates the model against the median-filter baseline, and writes the resulting metrics and figures to the `results/` directory.

## Reproducibility

The implementation sets NumPy and TensorFlow random seeds where supported. Training time may vary depending on the hardware and TensorFlow environment.
