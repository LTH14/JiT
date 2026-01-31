# --------------------------------------------------------
# References:
# SiT: https://github.com/willisma/SiT
# Lightning-DiT: https://github.com/hustvl/LightningDiT
# --------------------------------------------------------
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from util.model_util import VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed, RMSNorm


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class BottleneckPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, pca_dim=768, embed_dim=768, bias=True):
        super().__init__()
        img_size = (img_size, img_size)
        patch_size = (patch_size, patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj1 = nn.Conv2d(in_chans, pca_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.proj2 = nn.Conv2d(pca_dim, embed_dim, kernel_size=1, stride=1, bias=bias)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)
        return x


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels):
        embeddings = self.embedding_table(labels)
        return embeddings


def scaled_dot_product_attention(query, key, value, dropout_p=0.0) -> torch.Tensor:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1))
    attn_bias = torch.zeros(query.size(0), 1, L, S, dtype=query.dtype).cuda()

    with torch.cuda.amp.autocast(enabled=False):
        attn_weight = query.float() @ key.float().transpose(-2, -1) * scale_factor
    attn_weight += attn_bias
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, qk_norm=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.q_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, rope):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = rope(q)
        k = rope(k)

        x = scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)

        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        drop=0.0,
        bias=True
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(self.ffn_dropout(hidden))


class FinalLayer(nn.Module):
    """
    The final layer of JiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    @torch.compile
    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class ConvFinalLayer(nn.Module):
    """
    Convolutional final layer with PixelShuffle upsampling.
    Conv -> GELU -> PixelShuffle -> Conv -> PixelShuffle
    """
    def __init__(self, hidden_size, patch_size, out_channels, mid_channels=256):
        super().__init__()
        self.patch_size = patch_size
        self.out_channels = out_channels
        
        # Determine upscale factors based on patch_size
        # patch_size=16: 4x4=16, patch_size=32: 4x8=32
        if patch_size == 16:
            self.up1, self.up2 = 4, 4
        elif patch_size == 32:
            self.up1, self.up2 = 4, 8
        else:
            # General case: try to factorize
            import math
            sqrt = int(math.sqrt(patch_size))
            if sqrt * sqrt == patch_size:
                self.up1, self.up2 = sqrt, sqrt
            else:
                self.up1, self.up2 = 4, patch_size // 4
        
        # AdaLN modulation
        self.norm_final = RMSNorm(hidden_size)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        
        # Project to conv channels
        self.proj_in = nn.Linear(hidden_size, mid_channels, bias=True)
        
        # Conv -> GELU -> PixelShuffle(up1) -> Conv -> PixelShuffle(up2)
        self.conv1 = nn.Conv2d(mid_channels, mid_channels * self.up1 * self.up1, 3, padding=1)
        self.shuffle1 = nn.PixelShuffle(self.up1)
        self.conv2 = nn.Conv2d(mid_channels, out_channels * self.up2 * self.up2, 3, padding=1)
        self.shuffle2 = nn.PixelShuffle(self.up2)
        self.act = nn.GELU()

    def forward(self, x, c):
        B, N, _ = x.shape
        H = W = int(N ** 0.5)
        P = self.patch_size
        
        # AdaLN modulation
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        
        # Project and reshape to 2D
        x = self.proj_in(x)  # (B, N, mid_channels)
        x = x.transpose(1, 2).reshape(B, -1, H, W)  # (B, mid_channels, H, W)
        
        # Conv -> GELU -> PixelShuffle -> Conv -> PixelShuffle
        x = self.shuffle1(self.act(self.conv1(x)))  # (B, mid_channels, H*up1, W*up1)
        x = self.shuffle2(self.conv2(x))  # (B, out_channels, H*P, W*P)
        
        # Reshape to patch sequence format: (B, N, P*P*C)
        x = x.reshape(B, self.out_channels, H, P, W, P)
        x = x.permute(0, 2, 4, 3, 5, 1)  # (B, H, W, P, P, C)
        x = x.reshape(B, N, P * P * self.out_channels)
        
        return x


class ResBlock(nn.Module):
    """Residual block with two convolutions."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x):
        return x + self.conv2(self.act(self.conv1(x)))


class NeuralFieldFinalLayer(nn.Module):
    """
    Neural field decoding head following INFD/CLIF approach.
    
    For each output pixel:
    1. Look up nearest patch feature (nearest neighbor)
    2. Compute relative coordinate within the patch
    3. Apply Fourier encoding to relative coordinate
    4. Concatenate [feat, rel_coord_encoded] and decode with conv
    
    Reference: Image Neural Field Diffusion Models (https://arxiv.org/abs/2406.07480)
    """
    def __init__(self, hidden_size, patch_size, out_channels, feat_channels=256, 
                 coord_dim=32, coord_w_max=16, num_res_blocks=2):
        super().__init__()
        self.patch_size = patch_size
        self.out_channels = out_channels
        self.coord_dim = coord_dim
        self.coord_w_max = coord_w_max
        
        # AdaLN modulation
        self.norm_final = RMSNorm(hidden_size)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        
        # Project to feature channels
        self.proj_in = nn.Linear(hidden_size, feat_channels, bias=True)
        
        # Precompute relative coordinates within a patch (range [-0.5, 0.5])
        self.register_buffer('rel_coord', self._make_rel_coord(patch_size))
        
        # Precompute Fourier frequency weights
        self.register_buffer('freq_w', torch.exp(torch.linspace(0, math.log(coord_w_max), coord_dim // 2)))
        
        # CLIF-style renderer: feat + coord_encoded -> RGB
        coord_encoded_dim = 2 * coord_dim  # 2D coord, each with coord_dim
        in_channels = feat_channels + coord_encoded_dim
        self.conv_in = nn.Conv2d(in_channels, feat_channels, 3, padding=1)
        self.res_blocks = nn.ModuleList([ResBlock(feat_channels) for _ in range(num_res_blocks)])
        self.conv_out = nn.Conv2d(feat_channels, out_channels, 3, padding=1)
        self.act = nn.SiLU()

    def _make_rel_coord(self, patch_size):
        """
        Create relative coordinates within a patch.
        Each pixel's relative position to its patch center, in range [-0.5, 0.5].
        """
        # Pixel centers within patch, normalized to [-0.5, 0.5]
        coords = (torch.arange(patch_size) + 0.5) / patch_size - 0.5
        grid_y, grid_x = torch.meshgrid(coords, coords, indexing='ij')
        rel_coord = torch.stack([grid_y, grid_x], dim=-1)  # (P, P, 2)
        return rel_coord

    def forward(self, x, c):
        """
        Args:
            x: (B, N, hidden_size) - sequence of patch tokens
            c: (B, hidden_size) - conditioning vector
        Returns:
            (B, N, patch_size * patch_size * out_channels)
        """
        B, N, _ = x.shape
        H = W = int(N ** 0.5)
        P = self.patch_size
        
        # AdaLN modulation
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        
        # Project to feature channels
        x = self.proj_in(x)  # (B, N, C)
        
        # Reshape to 2D: (B, H, W, C)
        x = x.reshape(B, H, W, -1)
        
        # Nearest neighbor: repeat each patch feature for all pixels in patch
        # (B, H, W, C) -> (B, H, 1, W, 1, C) -> (B, H, P, W, P, C)
        x = x.unsqueeze(2).unsqueeze(4).expand(B, H, P, W, P, -1)
        x = x.reshape(B, H * P, W * P, -1)  # (B, H*P, W*P, C)
        
        # Tile relative coordinates for all patches
        # (P, P, 2) -> (H*P, W*P, 2)
        rel_coord = self.rel_coord.unsqueeze(0).unsqueeze(2)  # (1, P, 1, P, 2)
        rel_coord = rel_coord.expand(H, P, W, P, 2).reshape(H * P, W * P, 2)
        
        # Fourier encode relative coordinates using precomputed weights
        # rel_coord: (H*P, W*P, 2), freq_w: (coord_dim//2,)
        rel_coord_w = (rel_coord.unsqueeze(-1) * self.freq_w).view(H * P, W * P, -1)
        rel_coord_enc = torch.cat([torch.cos(math.pi * rel_coord_w), torch.sin(math.pi * rel_coord_w)], dim=-1)
        rel_coord_enc = rel_coord_enc.unsqueeze(0).expand(B, -1, -1, -1)  # (B, H*P, W*P, coord_dim*2)
        
        # Concatenate features and encoded coordinates
        x = torch.cat([x, rel_coord_enc], dim=-1)  # (B, H*P, W*P, C + coord_dim*2)
        
        # Permute to conv format: (B, C, H*P, W*P)
        x = x.permute(0, 3, 1, 2)
        
        # Conv processing
        x = self.act(self.conv_in(x))
        for block in self.res_blocks:
            x = block(x)
        x = self.conv_out(x)  # (B, out_channels, H*P, W*P)
        
        # Reshape to patch sequence format: (B, N, P*P*C)
        x = x.reshape(B, self.out_channels, H, P, W, P)
        x = x.permute(0, 2, 4, 3, 5, 1)  # (B, H, W, P, P, C)
        x = x.reshape(B, N, P * P * self.out_channels)
        
        return x


class JiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=True,
                              attn_drop=attn_drop, proj_drop=proj_drop)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFFN(hidden_size, mlp_hidden_dim, drop=proj_drop)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    @torch.compile
    def forward(self, x,  c, feat_rope=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class JiT(nn.Module):
    """
    Just image Transformer.
    """
    def __init__(
        self,
        input_size=256,
        patch_size=16,
        in_channels=3,
        hidden_size=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        attn_drop=0.0,
        proj_drop=0.0,
        num_classes=1000,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=8,
        latents_len=256,
        latents_dim=4096,
        axes_dim=[32, 32],
        pt_seq_len=[16, 16],
        final_layer_type='linear',  # 'linear', 'conv', or 'neural_field'
        nf_feat_channels=256,
        nf_coord_dim=32,
        nf_coord_w_max=16,
        nf_num_res_blocks=2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.num_classes = num_classes
        self.latents_len = latents_len
        self.final_layer_type = final_layer_type

        # time and class embed
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)

        # linear embed
        self.x_embedder = BottleneckPatchEmbed(input_size, patch_size, in_channels, bottleneck_dim, hidden_size, bias=True)

        # use fixed sin-cos embedding
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        # in-context cls token
        if self.in_context_len > 0:
            self.in_context_posemb = nn.Parameter(torch.zeros(1, self.in_context_len, hidden_size), requires_grad=True)
            torch.nn.init.normal_(self.in_context_posemb, std=.02)
        
        # latents embed
        self.use_encoder = latents_len > 0
        if self.use_encoder:
            self.latents_embed = nn.Sequential(
                RMSNorm(latents_dim, eps=1e-6),
                nn.Linear(latents_dim, hidden_size * 3),
                nn.SiLU(),
                nn.Linear(hidden_size * 3, hidden_size),
            )

        # rope
        self.feat_rope = VisionRotaryEmbeddingFast(
            axes_dim=axes_dim,
            pt_seq_len=pt_seq_len,
            num_cls_token=0
        )
        self.feat_rope_incontext = VisionRotaryEmbeddingFast(
            axes_dim=axes_dim,
            pt_seq_len=pt_seq_len,
            num_cls_token=self.in_context_len
        )

        # transformer
        self.blocks = nn.ModuleList([
            JiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                     attn_drop=attn_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                     proj_drop=proj_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0)
            for i in range(depth)
        ])

        # final prediction layer
        if final_layer_type == 'neural_field':
            self.final_layer = NeuralFieldFinalLayer(
                hidden_size, patch_size, self.out_channels,
                feat_channels=nf_feat_channels, coord_dim=nf_coord_dim,
                coord_w_max=nf_coord_w_max, num_res_blocks=nf_num_res_blocks
            )
        elif final_layer_type == 'conv':
            self.final_layer = ConvFinalLayer(
                hidden_size, patch_size, self.out_channels,
                mid_channels=nf_feat_channels
            )
        else:  # linear
            self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w1 = self.x_embedder.proj1.weight.data
        nn.init.xavier_uniform_(w1.view([w1.shape[0], -1]))
        w2 = self.x_embedder.proj2.weight.data
        nn.init.xavier_uniform_(w2.view([w2.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj2.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        if self.use_encoder:
            nn.init.normal_(self.latents_embed[1].weight, std=0.02)
            nn.init.normal_(self.latents_embed[3].weight, std=0.02)

        # Zero-out adaLN modulation layers:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)

        if self.final_layer_type == 'neural_field':
            nn.init.constant_(self.final_layer.conv_out.weight, 0)
            nn.init.constant_(self.final_layer.conv_out.bias, 0)
        elif self.final_layer_type == 'conv':
            nn.init.constant_(self.final_layer.conv2.weight, 0)
            nn.init.constant_(self.final_layer.conv2.bias, 0)
        else:  # linear
            nn.init.constant_(self.final_layer.linear.weight, 0)
            nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x, p):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y, latents):
        """
        x: (N, C, H, W)
        t: (N,)
        y: (N,)
        latents: (N, L, D)
        """
        # class and time embeddings
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y)
        c = t_emb + y_emb

        # forward JiT
        x = self.x_embedder(x)
        x += self.pos_embed

        # concatenate latents
        if self.use_encoder:
            latents = self.latents_embed(latents)
            x = torch.cat([latents, x], dim=1)

        for i, block in enumerate(self.blocks):
            # in-context
            if self.in_context_len > 0 and i == self.in_context_start:
                in_context_tokens = y_emb.unsqueeze(1).repeat(1, self.in_context_len, 1)
                in_context_tokens += self.in_context_posemb
                x = torch.cat([in_context_tokens, x], dim=1)
            x = block(x, c, self.feat_rope if i < self.in_context_start else self.feat_rope_incontext)

        x = x[:, self.in_context_len + self.latents_len:]

        x = self.final_layer(x, c)
        output = self.unpatchify(x, self.patch_size)

        return output


def JiT_B_16(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=16, **kwargs)

def JiT_B_32(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=32, **kwargs)

def JiT_L_16(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=16, **kwargs)

def JiT_L_32(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=32, **kwargs)

def JiT_H_16(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=256, in_context_len=32, in_context_start=10, patch_size=16, **kwargs)

def JiT_H_32(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=256, in_context_len=32, in_context_start=10, patch_size=32, **kwargs)


# Conv variants - use ConvFinalLayer with PixelShuffle
def JiT_B_16_Conv(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=16,
               final_layer_type='conv', nf_feat_channels=256, **kwargs)

def JiT_B_32_Conv(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=32,
               final_layer_type='conv', nf_feat_channels=256, **kwargs)

def JiT_L_16_Conv(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=16,
               final_layer_type='conv', nf_feat_channels=256, **kwargs)

def JiT_L_32_Conv(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=32,
               final_layer_type='conv', nf_feat_channels=256, **kwargs)


# Neural Field variants - use NeuralFieldFinalLayer for better fine-grained detail
def JiT_B_16_NF(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=16,
               final_layer_type='neural_field', nf_feat_channels=256, nf_num_res_blocks=2, **kwargs)

def JiT_B_32_NF(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=32,
               final_layer_type='neural_field', nf_feat_channels=256, nf_num_res_blocks=2, **kwargs)

def JiT_L_16_NF(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=16,
               final_layer_type='neural_field', nf_feat_channels=256, nf_num_res_blocks=2, **kwargs)

def JiT_L_32_NF(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=32,
               final_layer_type='neural_field', nf_feat_channels=256, nf_num_res_blocks=2, **kwargs)

def JiT_H_16_NF(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=256, in_context_len=32, in_context_start=10, patch_size=16,
               final_layer_type='neural_field', nf_feat_channels=384, nf_num_res_blocks=2, **kwargs)

def JiT_H_32_NF(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=256, in_context_len=32, in_context_start=10, patch_size=32,
               final_layer_type='neural_field', nf_feat_channels=384, nf_num_res_blocks=2, **kwargs)


JiT_models = {
    'JiT-B/16': JiT_B_16,
    'JiT-B/32': JiT_B_32,
    'JiT-L/16': JiT_L_16,
    'JiT-L/32': JiT_L_32,
    'JiT-H/16': JiT_H_16,
    'JiT-H/32': JiT_H_32,
    # Conv variants
    'JiT-B/16-Conv': JiT_B_16_Conv,
    'JiT-B/32-Conv': JiT_B_32_Conv,
    'JiT-L/16-Conv': JiT_L_16_Conv,
    'JiT-L/32-Conv': JiT_L_32_Conv,
    # Neural field variants
    'JiT-B/16-NF': JiT_B_16_NF,
    'JiT-B/32-NF': JiT_B_32_NF,
    'JiT-L/16-NF': JiT_L_16_NF,
    'JiT-L/32-NF': JiT_L_32_NF,
    'JiT-H/16-NF': JiT_H_16_NF,
    'JiT-H/32-NF': JiT_H_32_NF,
}
