import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from model_jit import JiT_models

from util.lpips import LPIPS


class DCTFreqLoss(nn.Module):
    """
    DCT-based frequency loss with JPEG perceptual weighting.
    Uses 8x8 block DCT (like JPEG) with quantization tables as visual priors.
    Frequencies with smaller quantization values are more perceptually important.
    """
    def __init__(self, quality=85):
        super().__init__()
        self.block_size = 8
        self.register_buffer('dct_mat', self._create_dct_matrix(8))
        self.register_buffer('freq_weight', self._build_freq_weight(quality))
    
    def _create_dct_matrix(self, N):
        """Create NxN DCT-II matrix."""
        n = torch.arange(N, dtype=torch.float32)
        k = torch.arange(N, dtype=torch.float32).unsqueeze(1)
        C = torch.cos(math.pi * (2*n + 1) * k / (2.0 * N))
        alpha = torch.sqrt(torch.tensor(2.0 / N)) * torch.ones(N)
        alpha[0] = math.sqrt(1.0 / N)
        return alpha.unsqueeze(1) * C
    
    def _build_freq_weight(self, quality):
        """Build perceptual weights from JPEG quantization tables."""
        # JPEG luminance quantization table
        lum_q = torch.tensor([
            [16,11,10,16,24,40,51,61],
            [12,12,14,19,26,58,60,55],
            [14,13,16,24,40,57,69,56],
            [14,17,22,29,51,87,80,62],
            [18,22,37,56,68,109,103,77],
            [24,35,55,64,81,104,113,92],
            [49,64,78,87,103,121,120,101],
            [72,92,95,98,112,100,103,99]], dtype=torch.float32)
        
        # JPEG chrominance quantization table
        chr_q = torch.tensor([
            [17,18,24,47,99,99,99,99],
            [18,21,26,66,99,99,99,99],
            [24,26,56,99,99,99,99,99],
            [47,66,99,99,99,99,99,99],
            [99,99,99,99,99,99,99,99],
            [99,99,99,99,99,99,99,99],
            [99,99,99,99,99,99,99,99],
            [99,99,99,99,99,99,99,99]], dtype=torch.float32)
        
        # Scale by quality (JPEG standard)
        def scale_q(base_q, q):
            q = max(1, min(100, q))
            scale = 5000 / q if q < 50 else 200 - 2*q
            return ((base_q * scale + 50) / 100).clamp(1, 255)
        
        Q_y = scale_q(lum_q, quality)
        Q_c = scale_q(chr_q, quality)
        
        # Weight = normalized reciprocal (smaller Q = more important = higher weight)
        def q_to_weight(Q):
            w = 1.0 / Q
            return w / w.mean()
        
        w_y = q_to_weight(Q_y)
        w_cb = q_to_weight(Q_c)
        w_cr = q_to_weight(Q_c)
        
        # Stack: (1, 3, 1, 1, 8, 8)
        return torch.stack([w_y, w_cb, w_cr], dim=0).unsqueeze(0).unsqueeze(2).unsqueeze(3)
    
    def _rgb_to_ycbcr(self, x):
        """Convert RGB to YCbCr."""
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y = 0.299*r + 0.587*g + 0.114*b
        cb = -0.168736*r - 0.331264*g + 0.5*b
        cr = 0.5*r - 0.418688*g - 0.081312*b
        return torch.cat([y, cb, cr], dim=1)
    
    def _block_dct(self, x):
        """Apply 8x8 block DCT. Returns (B, C, Bh, Bw, 8, 8)."""
        bs = self.block_size
        B, C, H, W = x.shape
        
        # Pad to multiple of block_size
        pad_h = (-H) % bs
        pad_w = (-W) % bs
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        
        H2, W2 = x.shape[2], x.shape[3]
        Bh, Bw = H2 // bs, W2 // bs
        
        # Extract 8x8 blocks
        blocks = x.unfold(2, bs, bs).unfold(3, bs, bs)  # (B, C, Bh, Bw, 8, 8)
        blocks = blocks.contiguous().view(-1, bs, bs)
        
        # Apply 2D DCT: D = C @ block @ C^T
        Cmat = self.dct_mat.to(x.dtype)
        dct = torch.matmul(Cmat.unsqueeze(0), blocks)
        dct = torch.matmul(dct, Cmat.t().unsqueeze(0))
        
        return dct.view(B, C, Bh, Bw, bs, bs)
    
    def forward(self, pred, target):
        """
        pred, target: [B, C, H, W] in [-1, 1]
        Returns: [B, C, Bh, Bw, 8, 8] weighted squared error in DCT domain
        """
        # Convert to float32 for numerical stability
        pred = pred.float()
        target = target.float()
        
        # RGB -> YCbCr
        pred_ycbcr = self._rgb_to_ycbcr(pred)
        target_ycbcr = self._rgb_to_ycbcr(target)
        
        # Block DCT
        pred_dct = self._block_dct(pred_ycbcr)
        target_dct = self._block_dct(target_ycbcr)
        
        # Weighted L2 loss in DCT domain
        w = self.freq_weight.to(pred.dtype)
        return w * (pred_dct - target_dct) ** 2

class Denoiser(nn.Module):
    def __init__(
        self,
        args
    ):
        super().__init__()
        self.net = JiT_models[args.model](
            input_size=args.img_size,
            in_channels=3,
            num_classes=args.class_num,
            attn_drop=args.attn_dropout,
            proj_drop=args.proj_dropout,
            latents_len=args.latents_len,
            latents_dim=args.latents_dim,
            axes_dim=list(map(int, args.axes_dim.split(','))),
            pt_seq_len=list(map(int, args.pt_seq_len.split(','))),
        )
        self.img_size = args.img_size
        self.num_classes = args.class_num

        self.label_drop_prob = args.label_drop_prob
        self.time_sampler = getattr(args, 'time_sampler', 'logitnormal')
        self.P_mean = args.P_mean
        self.P_std = args.P_std
        self.t_eps = args.t_eps
        self.noise_scale = args.noise_scale

        # ema
        self.ema_decay1 = args.ema_decay1
        self.ema_decay2 = args.ema_decay2
        self.ema_params1 = None
        self.ema_params2 = None

        # generation hyper params
        self.method = args.sampling_method
        self.steps = args.num_sampling_steps
        self.cfg_scale = args.cfg
        self.cfg_interval = (args.interval_min, args.interval_max)

        # perceptual loss
        if args.lpips_weight > 0:
            self.lpips_fn = LPIPS().eval().requires_grad_(False)
        else:
            self.lpips_fn = None
        
        # frequency loss (DCT-based with JPEG perceptual weighting)
        self.freq_weight = args.freq_weight
        self.freq_fn = DCTFreqLoss(quality=args.freq_quality) if self.freq_weight > 0 else None

    def drop_labels(self, labels):
        drop = torch.rand(labels.shape[0], device=labels.device) < self.label_drop_prob
        out = torch.where(drop, torch.full_like(labels, self.num_classes), labels)
        return out

    def sample_t(self, n: int, device=None):
        if self.time_sampler == 'uniform':
            return torch.rand(n, device=device)
        else:  # logitnormal
            z = torch.randn(n, device=device) * self.P_std + self.P_mean
            return torch.sigmoid(z)

    def forward(self, x, labels, latents):
        labels_dropped = self.drop_labels(labels) if self.training else labels

        t = self.sample_t(x.size(0), device=x.device).view(-1, *([1] * (x.ndim - 1)))
        e = torch.randn_like(x) * self.noise_scale

        z = t * x + (1 - t) * e
        v = (x - z) / (1 - t).clamp_min(self.t_eps)

        x_pred = self.net(z, t.flatten(), labels_dropped, latents)
        v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)

        # l2 loss
        l2_loss = (v - v_pred) ** 2
        l2_loss = l2_loss.mean(dim=(1, 2, 3)).mean()

        # perceptual loss
        if self.lpips_fn is not None:
            lpips_loss = self.lpips_fn(x, x_pred) * t
            lpips_loss = lpips_loss.mean(dim=(1, 2, 3)).mean()
        else:
            lpips_loss = torch.zeros_like(l2_loss)
        
        # frequency loss (weighted by t like lpips)
        if self.freq_fn is not None:
            # DCT loss: (B, C, Bh, Bw, 8, 8) -> (B,) per-sample loss
            freq_loss = self.freq_fn(x_pred, x).mean(dim=(1, 2, 3, 4, 5))
            freq_loss = freq_loss.mean()
        else:
            freq_loss = torch.zeros_like(l2_loss)

        return l2_loss, lpips_loss, freq_loss

    @torch.no_grad()
    def generate(self, labels, latents=None):
        device = labels.device
        bsz = labels.size(0)
        z = self.noise_scale * torch.randn(bsz, 3, self.img_size, self.img_size, device=device)
        timesteps = torch.linspace(0.0, 1.0, self.steps+1, device=device).view(-1, *([1] * z.ndim)).expand(-1, bsz, -1, -1, -1)

        if self.method == "euler":
            stepper = self._euler_step
        elif self.method == "heun":
            stepper = self._heun_step
        else:
            raise NotImplementedError

        # ode
        for i in range(self.steps - 1):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            z = stepper(z, t, t_next, labels, latents)
        # last step euler
        z = self._euler_step(z, timesteps[-2], timesteps[-1], labels, latents)
        return z

    @torch.no_grad()
    def _forward_sample(self, z, t, labels, latents=None):
        # conditional
        x_cond = self.net(z, t.flatten(), labels, latents)
        v_cond = (x_cond - z) / (1.0 - t).clamp_min(self.t_eps)

        if self.cfg_scale != 1.0:

            # unconditional
            x_uncond = self.net(z, t.flatten(), torch.full_like(labels, self.num_classes), latents)
            v_uncond = (x_uncond - z) / (1.0 - t).clamp_min(self.t_eps)

            # cfg interval
            low, high = self.cfg_interval
            interval_mask = (t < high) & ((low == 0) | (t > low))
            cfg_scale_interval = torch.where(interval_mask, self.cfg_scale, 1.0)

            return v_uncond + cfg_scale_interval * (v_cond - v_uncond)
        
        return v_cond

    @torch.no_grad()
    def _euler_step(self, z, t, t_next, labels, latents=None):
        v_pred = self._forward_sample(z, t, labels, latents)
        z_next = z + (t_next - t) * v_pred
        return z_next

    @torch.no_grad()
    def _heun_step(self, z, t, t_next, labels, latents=None):
        v_pred_t = self._forward_sample(z, t, labels, latents)

        z_next_euler = z + (t_next - t) * v_pred_t
        v_pred_t_next = self._forward_sample(z_next_euler, t_next, labels, latents)

        v_pred = 0.5 * (v_pred_t + v_pred_t_next)
        z_next = z + (t_next - t) * v_pred
        return z_next

    @torch.no_grad()
    def update_ema(self):
        source_params = list(self.parameters())
        for targ, src in zip(self.ema_params1, source_params):
            targ.detach().mul_(self.ema_decay1).add_(src, alpha=1 - self.ema_decay1)
        if self.ema_decay2:
            for targ, src in zip(self.ema_params2, source_params):
                targ.detach().mul_(self.ema_decay2).add_(src, alpha=1 - self.ema_decay2)
