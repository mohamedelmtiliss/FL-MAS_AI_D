import torch
import pickle
import codecs
import io
import zlib  # <--- AJOUT : Pour la compression

def model_to_string(model_state_dict):
    """
    Séquence : Poids -> Bytes -> Compression Zlib -> Base64 -> String
    """
    # 1. Sérialisation en bytes via Pickle
    buffer = io.BytesIO()
    torch.save(model_state_dict, buffer)
    buffer.seek(0)
    model_bytes = buffer.read()
    
    # 2. Compression (Réduit la taille de 3x à 10x)
    compressed_bytes = zlib.compress(model_bytes)
    
    # 3. Encodage en Base64
    model_b64 = codecs.encode(compressed_bytes, "base64").decode()
    
    return model_b64

def string_to_model(model_b64_string):
    """
    Séquence : String -> Base64 -> Décompression Zlib -> Bytes -> Poids
    """
    # 1. Décodage Base64
    compressed_bytes = codecs.decode(model_b64_string.encode(), "base64")
    
    # 2. Décompression
    model_bytes = zlib.decompress(compressed_bytes)
    
    # 3. Chargement PyTorch
    buffer = io.BytesIO(model_bytes)
    state_dict = torch.load(buffer)
    
    return state_dict

def average_weights(weights_list):
    """
    Algorithme FedAvg : Fait la moyenne des poids reçus.
    """
    avg_weights = {}
    
    # On prend les clés du premier modèle
    for key in weights_list[0].keys():
        # Attention : pour les scalaires (int/float) ou LongTensor (labels), il faut gérer le type
        # Ici on suppose que tous les poids sont des FloatTensors (cas standard des CNN)
        avg_weights[key] = sum(w[key] for w in weights_list) / len(weights_list)
        
    return avg_weights