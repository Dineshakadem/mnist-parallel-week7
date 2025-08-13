# MNIST Parallel — Classifier + Generator (Week 7)

## Overview

This project contains:
-Baseline CNN classifier and tiny GAN (generator + discriminator).
-Experiments measuring the impact of DataLoader `num_workers` and optional `nn.DataParallel`.
-Utilities to time epochs and save generator samples.

## Quickstart

```bash
git clone <repo-url>
cd mnist-parallel-week7
python -m venv .venv
source .venv/bin/activate    # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt

# Quick demo: 1 epoch classifier + 1 epoch GAN
python mnist_parallel.py --demo

# Sweep num_workers (example)
python mnist_parallel.py --sweep --workers 0 1 2 4

# Full training
python src/train_classifier.py --epochs 5 --batch-size 256 --num-workers 4
or run python -m src.train_classifier

python src/train_gan.py --epochs 10 --batch-size 256 --num-workers 4
or run python -m src.train_gan

Create a virtual environment and install dependencies

python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows

📌 How to Run the Project
1️⃣ Install Dependencies (Mandatory)
Make sure you have Python 3.10+ and install requirements:

pip install -r requirements.txt
2️⃣ Train the GAN (Mandatory)
This will train a Generative Adversarial Network to generate MNIST digits.

python -m src.train_gan
Output:

Shows epoch-by-epoch Discriminator (D) loss and Generator (G) loss.

Saves trained GAN model and generated sample images in outputs/samples/.

3️⃣ Train the Classifier (Mandatory)
This will train a neural network classifier for MNIST digits.

python -m src.train_classifier
Output:

Shows training/validation accuracy and loss per epoch.

Saves trained classifier model in outputs/models/.

📌 Important Notes
Do NOT run src/mnist_parallel.py directly — it’s a helper file for multi-GPU/parallel training.

outputs/ folder will be created automatically after training.

If you want to change batch size, learning rate, or epochs, edit the config variables in src/train_classifier.py or src/train_gan.py.

Training times:

Classifier: ~5–10 mins on GPU

GAN: ~15–20 mins on GPU (depending on epochs)
