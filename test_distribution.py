import numpy as np
from src.data_loader import MNISTPartition
import sys

def print_distribution(loader, worker_id):
    # On compte combien d'exemples de chaque chiffre (0-9) possède ce worker
    labels = []
    for _, targets in loader:
        labels.extend(targets.numpy())
    
    counts = np.bincount(labels, minlength=10)
    print(f"Worker {worker_id} distribution: {counts}")

print("--- TEST SCENARIO IID (Équilibré) ---")
handler = MNISTPartition(num_workers=3)
loaders = handler.get_worker_loaders(scenario="IID")
for i, loader in enumerate(loaders):
    print_distribution(loader, i)

print("\n--- TEST SCENARIO NON-IID (Biaisé) ---")
loaders_non_iid = handler.get_worker_loaders(scenario="NON-IID")
for i, loader in enumerate(loaders_non_iid):
    print_distribution(loader, i)