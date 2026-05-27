# -*- coding: utf-8 -*-


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import encode_mulaw_numpy, decode_mulaw_numpy
from utils import encode_mulaw_torch, decode_mulaw_torch
from sparsity import GRUHiddenSparsity, GRUInputSparsity

# from softmax limit on 32-dim & for exp, also acceptable for sigmoid/tanh, but in C implementation they are [-17,89]/[-10,10]
MIN_CLAMP = -103
MAX_CLAMP = 85

class DualFC(nn.Module):
    """Compact Dual Fully Connected layers based on LPCNet"""

    def __init__(self, in_dim, num_logit, num_band, num_lpc):
        super().__init__()
        self.num_logit = num_logit
        self.num_band = num_band
        self.num_lpc = num_lpc
        
        self.fc1 = nn.Linear(in_dim, (num_logit*2+num_lpc*2)*num_band)
        self.fc2 = nn.Linear((num_logit*2+num_lpc*2), num_logit*2+num_lpc*2)
        self.factor = nn.Parameter(torch.ones(num_logit*2))
        
        nn.init.xavier_normal_(self.fc1.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.xavier_normal_(self.fc2.weight, gain=nn.init.calculate_gain("linear"))
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.constant_(self.fc2.bias, 0.0)

    def forward(self, x):
        B, T, _ = x.size()
        x = F.relu(self.fc1(x))
        x = x.view(B, T, self.num_band, self.num_logit*2+self.num_lpc*2) # (B, T, num_band, num_logit+num_lpc*2)
        x = self.fc2(x)
        x0, x1, x2 = torch.split(x, [self.num_logit*2, self.num_lpc, self.num_lpc], dim=3)
        logtis = (torch.tanh(x0) * self.factor).view(B, T, self.num_band, 2, self.num_logit)
        logits = torch.sum(logtis, dim=3) # (B, T, num_band, num_logit)        
        lpc = torch.tanh(x1) * torch.exp(x2) # (B, T, num_band, num_lpc)
        
        return logits, lpc


class DuaLinear(nn.Module):
    """Compact Dual Fully Connected layers based on LPCNet"""

    def __init__(self, in_dim, num_logit, num_band):
        super().__init__()
        self.num_logit = num_logit
        self.num_band = num_band
        
        self.fc1 = nn.Linear(in_dim, num_logit*num_band)
        self.fc2 = nn.Linear(num_logit, num_logit)
        
        nn.init.xavier_normal_(self.fc1.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.xavier_normal_(self.fc2.weight, gain=nn.init.calculate_gain("linear"))
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.constant_(self.fc2.bias, 0.0)

    def forward(self, x):
        B, T, _ = x.size()
        x = F.relu(self.fc1(x))
        x = x.view(B, T, self.num_band, self.num_logit)
        logits = self.fc2(x)
        return logits # (B, T, num_band, num_logit)


class MWDLP(nn.Module):
    def __init__(
        self,
        *,
        feat_channels : int = 80,
        feat_embedding_size : int = 80,
        repeat_factor : int = 240,
        feat_inspective : dict = {
            "previous": 3,
            "current": 1,
            "future": 1,
        },
        num_band : int = 6,
        num_lpc: int = 0,
        quantized_bit : int = 10,
        wav_embedding_size : int = 1024,
        gru_hidden_sizes : dict = {
            "coarse_a": 1024,
            "coarse_b": 32,
            "fine_c": 32,
        },
        gru_a_hidden_sparsity_densities : list = [0.09, 0.09, 0.12],
        gru_b_input_sparsity_densities : list = [0.9, 0.9, 1.0],
        use_weight_norm : bool = True,
        mel_gain : list = None,
        mel_bias : list = None,
        **kwargs,
    ):
        super().__init__()
        assert repeat_factor % num_band == 0, f" repeat_factor ({repeat_factor}) must be divisible by num_band ({num_band})."
        assert quantized_bit % 2 == 0, f"quantized_bit ({quantized_bit}) must be even."

        self.register_buffer("mel_gain", torch.tensor(mel_gain, dtype=torch.float32))
        self.register_buffer("mel_bias", torch.tensor(mel_bias, dtype=torch.float32))
        
        # auxiliary network 
        kernel_size = sum(feat_inspective.values())
        self.feat_in = nn.Linear(feat_channels, feat_channels)
        self.feat_conv = nn.Conv1d(feat_channels, feat_channels*2, kernel_size)
        self.feat_embedding = nn.Linear(feat_channels, feat_embedding_size)
        self.layer_norm = nn.LayerNorm(feat_embedding_size)
        
        # sampling network
        self.Q, self.Qh = 2**quantized_bit, 2**(quantized_bit//2)
        self.register_buffer("shift_band", torch.LongTensor([x for x in range(0, num_band*self.Qh, self.Qh)]))
        self.coarse_wav_embedding = nn.Embedding(self.Qh*num_band, wav_embedding_size)
        self.fine_wav_embedding = nn.Embedding(self.Qh*num_band, wav_embedding_size)
        self.coarse_gru_a = nn.GRU(
            feat_embedding_size + num_band*wav_embedding_size + num_band*wav_embedding_size,
            gru_hidden_sizes["coarse_a"],
            num_layers=1,
            batch_first=True,
        )
        self.coarse_gru_b = nn.GRU(
            feat_embedding_size + gru_hidden_sizes["coarse_a"],
            gru_hidden_sizes["coarse_b"],
            num_layers=1,
            batch_first=True,
        )
        self.fine_gru_c = nn.GRU(
            feat_embedding_size + num_band*wav_embedding_size + gru_hidden_sizes["coarse_b"],
            gru_hidden_sizes["fine_c"],
            num_layers=1,
            batch_first=True,
        )
        self.coarse_dualinear = DuaLinear(
            gru_hidden_sizes["coarse_b"],
            num_logit=self.Qh,
            num_band=num_band,
        )
        self.fine_dualfc = DualFC(
            gru_hidden_sizes["fine_c"],
            num_logit=self.Qh,
            num_band=num_band,
            num_lpc=num_lpc,
        )

        # lpc embedding
        self.lpc_embedding = nn.Embedding(num_band*self.Qh, self.Qh)
        
        # recod configure vars.
        self.feat_channels = feat_channels
        self.feat_embedding_size = feat_embedding_size
        self.repeat_factor = repeat_factor // num_band
        self.feat_inspective = feat_inspective
        self.num_band = num_band
        self.num_lpc = num_lpc
        self.quantized_bit = quantized_bit
        self.wav_embedding_size = wav_embedding_size
        self.gru_hidden_sizes = gru_hidden_sizes
        
        x_zero = encode_mulaw_numpy(0., self.Q)
        self.pad_value_coarse = x_zero // self.Qh
        self.pad_value_fine = x_zero % self.Qh
        
        # reset parameters
        nn.init.xavier_normal_(self.feat_in.weight, gain=nn.init.calculate_gain("linear"))
        nn.init.xavier_normal_(self.feat_conv.weight, gain=nn.init.calculate_gain("sigmoid"))
        nn.init.xavier_normal_(self.feat_embedding.weight, gain=nn.init.calculate_gain("linear"))
        nn.init.constant_(self.feat_in.bias, 0.0)
        nn.init.constant_(self.feat_conv.bias, 0.0)
        nn.init.constant_(self.feat_embedding.bias, 0.0)
        
        # apply weight norm
        if use_weight_norm:
            self.apply_weight_norm()
        
        # GRU sparsity
        self.sparsity_gru_a = GRUHiddenSparsity(
            self.coarse_gru_a,
            [min(1.0, d) for d in gru_a_hidden_sparsity_densities]
        )
        self.sparsity_gru_b = GRUInputSparsity(
            self.coarse_gru_b, gru_hidden_sizes["coarse_a"],
            [min(1.0, d) for d in gru_b_input_sparsity_densities],
        )
        
    def remove_weight_norm(self):
        """Remove weight normalization module from all of the layers."""
        def _remove_weight_norm(m):
            try:
                nn.utils.parametrize.remove_parametrizations(m, 'weight')
            except ValueError:  # this module didn't have weight norm
                return

        self.apply(_remove_weight_norm)

    def apply_weight_norm(self):
        """Apply weight normalization module from all of the layers."""
        def _apply_weight_norm(m):
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
                nn.utils.parametrizations.weight_norm(m)

        self.apply(_apply_weight_norm)

    def forward(self, feat, x_coarse, x_fine, steps=1000, start_steps=600000, end_steps=800000, interval=20000):
        # feat: mel, (B, T', C)
        # x_coarse: ..., (B, T+K, M), where T = T'*H//M, H is hop size, K is lpc order, M is band number.
        # x_fine: ..., (B, T+K, M)
        B, T, M = x_coarse.size()
        x_c_pre = x_coarse[:,self.num_lpc-1:-1] # (B, T, M)
        x_f_pre = x_fine[:,self.num_lpc-1:-1] # (B, T, M)
        x_c_cur = x_coarse[:, self.num_lpc:] # (B, T, M)
        x_f_cur = x_fine[:, self.num_lpc:] # (B, T, M)
        x_f_lpc = x_fine[:, :-1] # (B, T+K-1, M)
        
        # auxiliary network
        feat_in = self.feat_in(feat) # (B, T', C)
        feat_conv = self.feat_conv(feat_in.transpose(1,2)).transpose(1,2)
        fa, fb = torch.split(feat_conv, self.feat_channels, dim=-1)
        fa = fa + feat_in[:, self.feat_inspective["previous"]:-self.feat_inspective["future"]]
        feat_conv = fa * torch.sigmoid(fb)
        feat_embed = self.feat_embedding(feat_conv) # (B, T', C')
        feat_embed = self.layer_norm(feat_embed)
        feat_embed = torch.repeat_interleave(feat_embed, self.repeat_factor, dim=1) # (B, T'*H//M, C')
        T -= self.num_lpc
        assert feat_embed.size(1) == T, f"feat_embed.size = {feat_embed.size()}, T = {T}, num_lpc = {self.num_lpc}"
        
        # sampling network
        x_c_pre_embed = self.coarse_wav_embedding(x_c_pre + self.shift_band).view(B, -1, self.num_band*self.wav_embedding_size) # (B, T, num_band*wav_embedding_size)
        x_f_pre_embed = self.fine_wav_embedding(x_f_pre + self.shift_band).view(B, -1, self.num_band*self.wav_embedding_size)   # (B, T, num_band*wav_embedding_size)
        x_c_cur_embed = self.coarse_wav_embedding(x_c_cur + self.shift_band).view(B, -1, self.num_band*self.wav_embedding_size) # (B, T, num_band*wav_embedding_size)
        
        self.coarse_gru_a.flatten_parameters()
        self.coarse_gru_b.flatten_parameters()
        self.fine_gru_c.flatten_parameters()
        
        # sparsify gru
        self.sparsity_gru_a(self.coarse_gru_a, steps=steps, start_steps=start_steps, end_steps=end_steps, interval=interval)
        self.sparsity_gru_b(self.coarse_gru_b, steps=steps, start_steps=start_steps, end_steps=end_steps, interval=interval)
        
        out_a, _ = self.coarse_gru_a(torch.cat((feat_embed, x_c_pre_embed, x_f_pre_embed), dim=2))
        out_b, _ = self.coarse_gru_b(torch.cat((feat_embed, out_a), dim=2))
        out_c, _ = self.fine_gru_c(torch.cat((feat_embed, x_c_cur_embed, out_b), dim=2))
        
        logits_coarse = self.coarse_dualinear(out_b) # (B, T, M, Qh)
        logits_fine, lpc_fine = self.fine_dualfc(out_c)   # (B, T, M, Qh) / (B, T, M, K)

        # lpc driven sampling only for fine
        x_f_lpc = (x_f_lpc + self.shift_band).unfold(1, self.num_lpc, 1) # (B, T+K-1, M) -> (B, T, M, K)
        x_f_lpc_embed = self.lpc_embedding(x_f_lpc) # (B, T, M, K, Qh)
        logits_fine_delta = torch.sum(x_f_lpc_embed * lpc_fine.unsqueeze(-1), dim=3) # (B, T, M, Qh)

        logits_fine = logits_fine_delta + logits_fine # (B, T, M, Qh)

        # compute loss
        logits_coarse = torch.permute(logits_coarse, (0, 3, 1, 2))
        logits_fine = torch.permute(logits_fine, (0, 3, 1, 2))
        loss_coarse = F.cross_entropy(logits_coarse, x_c_cur, reduction="mean")
        loss_fine = F.cross_entropy(logits_fine, x_f_cur, reduction="mean")
        loss_L1 = logits_coarse.abs().mean() + logits_fine.abs().mean()
        loss_var = logits_coarse.var(-1).reciprocal().mean() + logits_fine.var(-1).reciprocal().mean()
        
        return loss_coarse, loss_fine, loss_L1, loss_var
    
    @torch.no_grad()
    def infer(self, feat):
        
        def gumbel_sampling(logits, dim):
            u = torch.empty_like(logits).uniform_(1e-6, 1-1e-6)
            logits_gumbel = logits - torch.log(-torch.log(u))
            indices = torch.argmax(logits_gumbel, dim=dim)
            return indices
        
        def softmax_sampling(logits, dim, temperature=1.0):
            dist = torch.distributions.Categorical(F.softmax(logits/temperature, dim))
            indices = dist.sample()
            return indices
        
        def max_sampling(logits, dim):
            indices = torch.argmax(logits, dim=dim)
            return indices
        
        def mix_sampling(logits, dim, h):
            g = gumbel_sampling(logits, dim)
            m = max_sampling(logits, dim)
            g[:h] = m[:h]
            return g
        
        def get_gru_cell(gru):
            gru_cell = nn.GRUCell(gru.input_size, gru.hidden_size)
            gru_cell.weight_hh.data = gru.weight_hh_l0.data \
                if getattr(gru, "weight_hh_l0_mask", None) is None else \
                getattr(gru, "weight_hh_l0_orig") * getattr(gru, "weight_hh_l0_mask")
            gru_cell.weight_ih.data = gru.weight_ih_l0.data \
                if getattr(gru, "weight_ih_l0_mask", None) is None else \
                getattr(gru, "weight_ih_l0_orig") * getattr(gru, "weight_ih_l0_mask")
            gru_cell.bias_hh.data = gru.bias_hh_l0.data
            gru_cell.bias_ih.data = gru.bias_ih_l0.data
            return gru_cell
        
        coarse_gru_a = get_gru_cell(self.coarse_gru_a)
        coarse_gru_b = get_gru_cell(self.coarse_gru_b)
        fine_gru_c = get_gru_cell(self.fine_gru_c)
        
        # config vars
        Q, Qh, Qe = self.Q, self.Qh, self.wav_embedding_size
        M, K = self.num_band, self.num_lpc
        shift_band = self.shift_band # (M,)
        
        # feat: mel, (B, T', C)
        B = feat.size(0)
        assert B == 1 and feat.size(2) == self.feat_channels
        
        # auxiliary network
        feat_in = self.feat_in(feat) # (B, T', C)
        feat_conv = self.feat_conv(feat_in.transpose(1,2)).transpose(1,2)
        fa, fb = torch.split(feat_conv, self.feat_channels, dim=-1)
        fa = fa + feat_in[:, self.feat_inspective["previous"]:-self.feat_inspective["future"]]
        feat_conv = fa * torch.sigmoid(fb)
        feat_embed = self.feat_embedding(feat_conv) # (B, T', C')
        feat_embed = self.layer_norm(feat_embed)
        feat_embed = torch.repeat_interleave(feat_embed, self.repeat_factor, dim=1) # (B=1, T'*H//M, C')
        T = feat_embed.size(1)
        
        # sampling network
        out_x_mb = torch.zeros(M, T, dtype=torch.float)
        x_c_pre = torch.empty(B, M, dtype=torch.long).fill_(self.pad_value_coarse) # (B, M)
        x_f_pre = torch.empty(B, M, dtype=torch.long).fill_(self.pad_value_fine) # (B, M)

        x_c_pre_embed = self.coarse_wav_embedding(x_c_pre + shift_band).view(B, M*Qe) # (B, M*Qe)
        x_f_pre_embed = self.fine_wav_embedding(x_f_pre + shift_band).view(B, M*Qe)   # (B, M*Qe)

        x_f_lpc = torch.empty(M, K, dtype=torch.long).fill_(self.pad_value_fine) # (M, K)
        
        ha = torch.zeros(B, coarse_gru_a.weight_hh.shape[1], dtype=torch.float) # (B, hidden_size)
        hb = torch.zeros(B, coarse_gru_b.weight_hh.shape[1], dtype=torch.float)
        hc = torch.zeros(B, fine_gru_c.weight_hh.shape[1], dtype=torch.float)

        for i in range(out_x_mb.shape[1]):
            input = torch.cat((feat_embed[:,i,:], x_c_pre_embed, x_f_pre_embed), dim=-1)
            ha = coarse_gru_a(input, ha)
            input = torch.cat((feat_embed[:,i,:], ha), dim=-1)
            hb = coarse_gru_b(input, hb)
            input = hb.unsqueeze(1) # (B=1, T=1, C)
            logits_coarse = self.coarse_dualinear(input) # (B, T, M, Qh)
            logits_coarse = logits_coarse.view(M, Qh) # (M, Qh)
            # x_c_cur = gumbel_sampling(logits_coarse, dim=-1) # (M,)
            # x_c_cur = mix_sampling(logits_coarse, dim=-1, h=3) # (M,)
            # x_c_cur = max_sampling(logits_coarse, dim=-1)
            x_c_cur = softmax_sampling(logits_coarse, dim=-1, temperature=0.7) # (M,)
            x_c_cur_embed = self.coarse_wav_embedding(x_c_cur + shift_band).view(B, M*Qe) # (B, M*Qe)
            
            input = torch.cat((feat_embed[:,i,:], x_c_cur_embed, hb), dim=-1)
            hc = fine_gru_c(input, hc)
            input = hc.unsqueeze(1) # (B=1, T=1, C)
            logits_fine, lpc_fine = self.fine_dualfc(input) # (B, T, M, Qh) / (B, T, M, K)
            logits_fine, lpc_fine = logits_fine.view(M, Qh), lpc_fine.view(M, K, 1) # (M, Qh) / (M, K, 1)
            x_f_lpc_embed = self.lpc_embedding(x_f_lpc + shift_band.view(M, 1)) # (M, K, Qh)
            logits_fine_delta = torch.sum(x_f_lpc_embed * lpc_fine, dim=1) # (M, Qh)
            logits_fine = logits_fine + logits_fine_delta # (M, Qh)
            # x_f_cur = gumbel_sampling(logits_fine, dim=-1) # (M,)
            # x_f_cur = mix_sampling(logits_fine, dim=-1, h=2) # (M,)
            # x_f_cur = max_sampling(logits_fine, dim=-1)
            x_f_cur = softmax_sampling(logits_fine, dim=-1, temperature=0.7) # (M,)
            x_f_cur_embed = self.fine_wav_embedding(x_f_cur + shift_band).view(B, M*Qe) # (B, M*Qe)
            
            # shift x
            x_c_pre_embed, x_f_pre_embed = x_c_cur_embed, x_f_cur_embed
            x_f_lpc = torch.cat((x_f_lpc[:, 1:], x_f_cur.view(M, 1)), dim=1) # (M, K)

            # output x            
            x_cur = x_c_cur * Qh + x_f_cur
            x = decode_mulaw_torch(x_cur, Q)
            out_x_mb[:,i] = x
            #print(f"i={i} ", F.softmax(logits_x_c,-1).max(-1)[0], F.softmax(logits_x_f,-1).max(-1)[0], x_c_cur, x_f_cur)
            
        return out_x_mb # (M,T)


