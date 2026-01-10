"""
Dataset for loading pre-extracted embeddings with images, similar to ImageFolder.
"""
import os
import torch
from torch.utils.data import Dataset
from PIL import Image


class EmbeddingDataset(Dataset):
    """
    Returns (image, embedding, label) like ImageFolder but with pre-extracted embeddings.
    Loads from chunked shards created by extract_embeddings.py.
    
    Args:
        embedding_dir: Directory containing shard_*_chunk_*.pt, index.pt
        transform: Transform to apply to images
    """
    def __init__(self, embedding_dir: str, transform=None):
        self.embedding_dir = embedding_dir
        self.transform = transform
        
        # Load index
        index = torch.load(os.path.join(embedding_dir, 'index.pt'), weights_only=True)
        self.img_paths = index['img_paths']
        self.labels = index['labels']
        n_shards = index['n_shards']
        chunks_per_rank = index.get('chunks_per_rank', None)
        
        # Load all chunks and merge
        all_emb, all_idx = [], []
        
        if chunks_per_rank is not None:
            # New chunked format
            for shard_idx in range(n_shards):
                for chunk_idx in range(chunks_per_rank[shard_idx]):
                    chunk_path = os.path.join(embedding_dir, f'shard_{shard_idx:02d}_chunk_{chunk_idx:04d}.pt')
                    chunk = torch.load(chunk_path, weights_only=True)
                    all_emb.append(chunk['embeddings'])
                    all_idx.append(chunk['indices'])
        else:
            # Old single-shard format (backward compatible)
            for shard_idx in range(n_shards):
                shard_path = os.path.join(embedding_dir, f'shard_{shard_idx:02d}.pt')
                shard = torch.load(shard_path, weights_only=True)
                all_emb.append(shard['embeddings'])
                all_idx.append(shard['indices'])
        
        all_emb = torch.cat(all_emb, dim=0)
        all_idx = torch.cat(all_idx, dim=0)
        
        # Sort by index
        order = torch.argsort(all_idx)
        self.embeddings = all_emb[order]  # (N, seq_len, dim), bf16
        
        print(f"Loaded {len(self)} samples, embedding shape {self.embeddings.shape}")
    
    def __len__(self):
        return len(self.embeddings)
    
    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        emb = self.embeddings[idx]
        label = self.labels[idx]
        return img, emb, label
