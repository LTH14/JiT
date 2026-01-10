from torch import nn
import torch
from math import *
from pathlib import Path
import os
from transformers import AutoImageProcessor, Qwen3VLForConditionalGeneration


class Encoder(nn.Module):
    def __init__(
        self,
        encoder_path: str,
        encoder_type: str = "qwen3vl",  # "qwen3vl" or "dinov3"
        encoder_input_size: int = 256,
        noise_tau: float = 0.8,
        reshape_to_2d: bool = False,
        normalization_stat_path: str = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.encoder_type = encoder_type.lower()
        
        if self.encoder_type == "qwen3vl":
            self.encoder = Qwen3VL(encoder_path)
            try:
                proc = AutoImageProcessor.from_pretrained(encoder_path)
                self.encoder_mean = torch.tensor(proc.image_mean).view(1, 3, 1, 1)
                self.encoder_std = torch.tensor(proc.image_std).view(1, 3, 1, 1)
            except Exception:
                self.encoder_mean = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
                self.encoder_std = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
        elif "dinov3" in self.encoder_type:
            self.encoder = DINOv3(
                model_name=self.encoder_type,
                ckpt_path=encoder_path,
            )
            self.encoder_mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
            self.encoder_std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}. Must be 'qwen3vl' or 'dinov3'")
        
        self.encoder_input_size = encoder_input_size
        self.noise_tau = noise_tau
        self.reshape_to_2d = reshape_to_2d
        self.eps = eps
        if normalization_stat_path is not None:
            stats = torch.load(normalization_stat_path, map_location='cpu')
            self.latent_mean = stats.get('mean', None)
            self.latent_var = stats.get('var', None)
            self.do_normalization = True
            self.eps = eps
            print(f"Loaded normalization stats from {normalization_stat_path}")
        else:
            self.do_normalization = False
    
    def noising(self, x: torch.Tensor) -> torch.Tensor:
        noise_sigma = self.noise_tau * torch.rand((x.size(0),) + (1,) * (len(x.shape) - 1), device=x.device)
        noise = noise_sigma * torch.randn_like(x)
        return x + noise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # normalize input
        _, _, h, w = x.shape
        if h != self.encoder_input_size or w != self.encoder_input_size:
            x = nn.functional.interpolate(x, size=(self.encoder_input_size, self.encoder_input_size), mode='bicubic', align_corners=False)
        x = (x - self.encoder_mean.to(x.device)) / self.encoder_std.to(x.device)
        z = self.encoder(x)
        if self.training and self.noise_tau > 0:
            z = self.noising(z)
        if self.reshape_to_2d:
            b, n, c = z.shape
            h = w = int(sqrt(n))
            z = z.transpose(1, 2).view(b, c, h, w)
        if self.do_normalization:
            latent_mean = self.latent_mean.to(z.device) if self.latent_mean is not None else 0
            latent_var = self.latent_var.to(z.device) if self.latent_var is not None else 1
            z = (z - latent_mean) / torch.sqrt(latent_var + self.eps)
        return z

class Qwen3VL(nn.Module):
    def __init__(
        self,
        qwen3_vl_path: str,
    ):
        super().__init__()
        self.encoder = Qwen3VLForConditionalGeneration.from_pretrained(qwen3_vl_path, attn_implementation="flash_attention_2").visual
        self.encoder.requires_grad_(False)
        self.patch_size = self.encoder.config.patch_size
        self.hidden_size = self.encoder.config.out_hidden_size
        self.spatial_merge_size = self.encoder.config.spatial_merge_size
        self.temporal_patch_size = self.encoder.config.temporal_patch_size
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channel, height, width = x.shape

        x = x.unsqueeze(1).repeat_interleave(self.temporal_patch_size, dim=1)
        
        # Calculate number of patches
        grid_t = 1
        grid_h = height // self.patch_size  # 224 // 16 = 14
        grid_w = width // self.patch_size    # 224 // 16 = 14
        
        # Reshape with spatial_merge_size to group patches for merging
        x = x.view(
            batch_size,
            grid_t,
            self.temporal_patch_size,
            channel,
            grid_h // self.spatial_merge_size,
            self.spatial_merge_size,
            self.patch_size,
            grid_w // self.spatial_merge_size,
            self.spatial_merge_size,
            self.patch_size,
        )
        # Reorder: (batch, grid_t, grid_h, grid_w, merge_h, merge_w, channel, temp_patch, patch_h, patch_w)
        x = x.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
        
        # Flatten to expected input shape
        x = x.contiguous().view(
            batch_size,
            grid_t * grid_h * grid_w,
            channel * self.temporal_patch_size * self.patch_size * self.patch_size
        )

        # For static images (not videos), temporal dimension is 1
        # grid_thw shape: (batch_size, 3) where 3 = [temporal, height, width]
        image_grid_thw = torch.tensor(
            [[1, grid_h, grid_w]] * batch_size,
            dtype=torch.long,
            device=x.device
        )
        
        image_embeds, _ = self.encoder(x, grid_thw=image_grid_thw)
        split_sizes = (image_grid_thw.prod(-1) // self.spatial_merge_size**2).tolist()
        image_embeds = torch.split(image_embeds, split_sizes)
        image_embeds = [emb.unsqueeze(0) for emb in image_embeds]
        image_embeds = torch.cat(image_embeds, dim=0).to(x.device, x.dtype)

        return image_embeds


class DINOv3(nn.Module):
    def __init__(
        self,
        model_name: str,
        ckpt_path: str,
        repo_dir: str = "/vast/le/dinov3",
    ):
        super().__init__()
        self.encoder = torch.hub.load(
            repo_dir,
            model_name,
            source='local',
            weights=ckpt_path
        ).eval()
        self.hidden_size = self.encoder.embed_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W), already normalized
        Returns:
            Patch tokens of shape (B, N, D) where N is number of patches
        """
        out = self.encoder.forward_features(x)
        patch_tokens = out.get('x_norm_patchtokens')
        return patch_tokens