import argparse
import os
from pathlib import Path

from src.data import get_dataloaders
from src.models import SimpleCNN, Generator, Discriminator
from src.train_classifier import train_classifier
from src.train_gan import train_gan
from src.utils import set_seed, ensure_dir

def demo(device, batch_size=512, num_workers=2):
    print("Demo: small classifier + GAN run")
    train_loader, test_loader = get_dataloaders(batch_size=batch_size, num_workers=num_workers)
    # classifier
    model = SimpleCNN()
    train_classifier(model, train_loader, test_loader, device=device, epochs=2, batch_size=batch_size)
    # GAN
    gen = Generator()
    disc = Discriminator()
    train_gan(gen, disc, device=device, epochs=1, batch_size=batch_size, num_workers=num_workers)

def sweep_workers(device, workers_list, batch_size=512):
    results = []
    for w in workers_list:
        print(f"\n=== Sweeping: num_workers={w} ===")
        train_loader, test_loader = get_dataloaders(batch_size=batch_size, num_workers=w)
        model = SimpleCNN()
        stats = train_classifier(model, train_loader, test_loader, device=device, epochs=1, batch_size=batch_size, return_stats=True)
        results.append({"workers": w, **stats})
    print("\nSweep results:")
    for r in results:
        print(r)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--workers", nargs="+", type=int, default=[0,1,2,4])
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    set_seed(42)
    ensure_dir("outputs/samples")
    device = "cuda" if (os.environ.get("CUDA_VISIBLE_DEVICES") and os.getenv("CUDA_VISIBLE_DEVICES") != "") else "cpu"
    print("Device:", device)

    if args.demo:
        demo(device, batch_size=args.batch_size, num_workers=2)
    elif args.sweep:
        sweep_workers(device, args.workers, batch_size=args.batch_size)
    else:
        print("Run with --demo or --sweep. Example: python mnist_parallel.py --demo")

if __name__ == "__main__":
    main()
