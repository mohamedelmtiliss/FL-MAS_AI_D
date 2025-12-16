import torch
from torchvision import datasets, transforms
import numpy as np
from torch.utils.data import DataLoader, Subset

class MNISTPartition:
    def __init__(self, num_workers=3, batch_size=32):
        self.num_workers = num_workers
        self.batch_size = batch_size
        
        # Transformation standard pour MNIST (Normalisation)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        # Téléchargement unique des données d'entraînement et de test
        # root='./data' stockera les fichiers dans le dossier data à la racine
        self.train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=self.transform)
        self.test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=self.transform)

    def get_test_loader(self):
        """Retourne le DataLoader pour l'évaluation globale (Aggregator)"""
        return DataLoader(self.test_dataset, batch_size=1000, shuffle=False)

    def get_worker_loaders(self, scenario="IID"):
        """
        Découpe le dataset d'entraînement en N parts selon le scénario.
        Retourne une liste de N DataLoaders.
        """
        targets = self.train_dataset.targets
        num_items = len(self.train_dataset)
        indices = np.arange(num_items)

        if scenario == "IID":
            # Mélange aléatoire complet
            np.random.shuffle(indices)
            # Division en parts égales
            parts = np.array_split(indices, self.num_workers)
            
        elif scenario == "NON-IID":
            # Tri par label (000...111...222...)
            # Cela crée un biais fort : le worker 1 aura des 0,1,2, le worker 2 des 3,4,5, etc.
            indices_sorted = np.argsort(targets.numpy())
            parts = np.array_split(indices_sorted, self.num_workers)
            
        else:
            raise ValueError("Scenario doit être 'IID' ou 'NON-IID'")

        # Création des DataLoaders pour chaque worker
        loaders = []
        for i in range(self.num_workers):
            subset = Subset(self.train_dataset, parts[i])
            loader = DataLoader(subset, batch_size=self.batch_size, shuffle=True)
            loaders.append(loader)
            
        return loaders