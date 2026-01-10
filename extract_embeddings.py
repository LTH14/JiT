"""
Extract Qwen3VL encoder embeddings and save to disk.
Uses all 8 GPUs for parallel processing with distributed data parallelism.
Saves incrementally to avoid OOM on large datasets.
"""
import argparse
import os
import torch
import torch.distributed as dist
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, DistributedSampler, Dataset
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from encoder import Encoder
from util.crop import center_crop_arr


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--encoder_path', type=str, default='/vast/le/models/Qwen3-VL-2B')
    parser.add_argument('--encoder_type', type=str, default='qwen3vl')
    parser.add_argument('--encoder_input_size', type=int, default=512)
    parser.add_argument('--img_size', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--save_interval', type=int, default=100, help='Save every N batches')
    return parser.parse_args()


def init_distributed():
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_rank(), dist.get_world_size()


class IndexedImageFolder(Dataset):
    """Wrapper that returns (image, label, global_index)."""
    def __init__(self, root, transform):
        self.dataset = ImageFolder(root, transform=transform)
        self.samples = self.dataset.samples
        self.class_to_idx = self.dataset.class_to_idx
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img, label, idx


def save_chunk(output_dir, rank, chunk_idx, embeddings, labels, indices):
    """Save a chunk of embeddings to disk."""
    chunk_path = os.path.join(output_dir, f'shard_{rank:02d}_chunk_{chunk_idx:04d}.pt')
    torch.save({
        'embeddings': torch.cat(embeddings, dim=0),
        'labels': torch.cat(labels, dim=0),
        'indices': torch.cat(indices, dim=0),
    }, chunk_path)
    return chunk_path


def main():
    args = parse_args()
    local_rank, rank, world_size = init_distributed()
    device = torch.device(f'cuda:{local_rank}')
    
    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
    dist.barrier()
    
    # Create encoder
    encoder = Encoder(
        encoder_type=args.encoder_type,
        encoder_path=args.encoder_path,
        encoder_input_size=args.encoder_input_size,
        noise_tau=0.0,
    )
    encoder.to(device)
    encoder.eval()
    
    # Data
    transform = transforms.Compose([
        transforms.Lambda(lambda img: center_crop_arr(img, args.img_size)),
        transforms.PILToTensor()
    ])
    dataset = IndexedImageFolder(args.data_path, transform=transform)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
    )
    
    if rank == 0:
        print(f"Dataset: {len(dataset)} images, {len(dataloader)} batches/GPU")
        print(f"Saving every {args.save_interval} batches")
    
    # Running stats: batched Welford's algorithm on (seq_len, dim)
    n = 0
    mean: torch.Tensor = torch.tensor(0.0, device=device)
    m2: torch.Tensor = torch.tensor(0.0, device=device)
    
    # Buffers for incremental saving
    chunk_embeddings = []
    chunk_labels = []
    chunk_indices = []
    chunk_idx = 0
    chunk_paths = []
    all_metadata = []  # (idx, img_path, label)
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'GPU {rank}', disable=rank != 0)
        for batch_idx, (images, labels, indices) in enumerate(pbar):
            images = images.to(device, dtype=torch.float32) / 255.0
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                with torch.no_grad():
                    embeddings = encoder(images)  # (B, seq_len, dim)
            
            # Batched Welford: process entire batch at once
            B = embeddings.size(0)
            emb_f32 = embeddings.float()
            
            batch_mean = emb_f32.mean(dim=0)  # (seq_len, dim)
            batch_m2 = ((emb_f32 - batch_mean) ** 2).sum(dim=0)  # (seq_len, dim)
            
            if n == 0:
                mean = batch_mean
                m2 = batch_m2
            else:
                n_new = n + B
                delta = batch_mean - mean
                mean = mean + delta * B / n_new
                m2 = m2 + batch_m2 + delta ** 2 * n * B / n_new
            n += B
            
            # Buffer embeddings (bf16, cpu)
            chunk_embeddings.append(embeddings.bfloat16().cpu())
            chunk_labels.append(labels)
            chunk_indices.append(indices)
            
            # Collect metadata
            for i, idx in enumerate(indices):
                all_metadata.append((int(idx), dataset.samples[int(idx)][0], int(labels[i])))
            
            # Save chunk periodically
            if (batch_idx + 1) % args.save_interval == 0:
                path = save_chunk(args.output_dir, rank, chunk_idx, 
                                  chunk_embeddings, chunk_labels, chunk_indices)
                chunk_paths.append(path)
                chunk_embeddings, chunk_labels, chunk_indices = [], [], []
                chunk_idx += 1
    
    # Save remaining data
    if chunk_embeddings:
        path = save_chunk(args.output_dir, rank, chunk_idx,
                          chunk_embeddings, chunk_labels, chunk_indices)
        chunk_paths.append(path)
        chunk_idx += 1
    
    if rank == 0:
        print(f"Saved {chunk_idx} chunks per GPU")
    
    # Gather stats across GPUs using parallel Welford
    n_tensor = torch.tensor([n], dtype=torch.long, device=device)
    mean_tensor = mean.to(device)
    m2_tensor = m2.to(device)
    
    n_list = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(world_size)]
    mean_list = [torch.zeros_like(mean_tensor) for _ in range(world_size)]
    m2_list = [torch.zeros_like(m2_tensor) for _ in range(world_size)]
    
    dist.all_gather(n_list, n_tensor)
    dist.all_gather(mean_list, mean_tensor)
    dist.all_gather(m2_list, m2_tensor)
    
    if rank == 0:
        # Combine using parallel variance formula
        n_total = n_list[0].item()
        mean_total = mean_list[0].clone()
        m2_total = m2_list[0].clone()
        
        for i in range(1, world_size):
            n_b = n_list[i].item()
            mean_b = mean_list[i]
            m2_b = m2_list[i]
            
            n_new = n_total + n_b
            delta = mean_b - mean_total
            mean_total = mean_total + delta * n_b / n_new
            m2_total = m2_total + m2_b + delta ** 2 * n_total * n_b / n_new
            n_total = n_new
        
        var_total = m2_total / n_total
        
        stats = {
            'mean': mean_total.cpu(),  # (seq_len, dim)
            'var': var_total.cpu(),
            'n_samples': n_total,
        }
        torch.save(stats, os.path.join(args.output_dir, 'stats.pt'))
        print(f"Stats saved: mean/var shape {stats['mean'].shape}, n={n_total}")
    
    # Gather metadata and chunk info
    local_info = {'metadata': all_metadata, 'n_chunks': chunk_idx}
    all_info: list = [None] * world_size
    dist.all_gather_object(all_info, local_info)
    
    if rank == 0:
        # Flatten metadata and sort
        meta_flat = []
        for info in all_info:
            if info is not None:
                meta_flat.extend(info['metadata'])
        meta_flat.sort(key=lambda x: x[0])
        
        # Collect chunk counts per rank
        chunks_per_rank = [info['n_chunks'] for info in all_info if info is not None]
        
        # Save index
        index = {
            'indices': [m[0] for m in meta_flat],
            'img_paths': [m[1] for m in meta_flat],
            'labels': [m[2] for m in meta_flat],
            'n_shards': world_size,
            'chunks_per_rank': chunks_per_rank,
        }
        torch.save(index, os.path.join(args.output_dir, 'index.pt'))
        torch.save(dataset.class_to_idx, os.path.join(args.output_dir, 'class_to_idx.pt'))
        print(f"Index saved: {len(meta_flat)} samples, chunks_per_rank={chunks_per_rank}")
    
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print("Done!")


if __name__ == '__main__':
    main()
