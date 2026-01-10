import torch
import torch.nn as nn
from model_jit import JiT_models

from util.lpips import LPIPS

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

    def drop_labels(self, labels):
        drop = torch.rand(labels.shape[0], device=labels.device) < self.label_drop_prob
        out = torch.where(drop, torch.full_like(labels, self.num_classes), labels)
        return out

    def sample_t(self, n: int, device=None):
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
            lpips_loss = torch.zeros_like(l2_loss, device=l2_loss.device, dtype=l2_loss.dtype)

        return l2_loss, lpips_loss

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
