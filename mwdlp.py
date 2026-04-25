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
        
        self.fc1 = nn.Linear(in_dim, num_logit*num_band)
        self.fc2 = nn.Linear(num_logit*num_band, num_lpc*num_band)
        self.fc3 = nn.Linear(num_logit, num_logit)
        
        nn.init.xavier_normal_(self.fc1.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.xavier_normal_(self.fc2.weight, gain=nn.init.calculate_gain("linear"))
        nn.init.xavier_normal_(self.fc3.weight, gain=nn.init.calculate_gain("sigmoid"))
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.constant_(self.fc2.bias, 0.0)
        nn.init.constant_(self.fc3.bias, 0.0)

    def forward(self, x):
        B, T, _ = x.size()
        x = F.relu(self.fc1(x))
        lpc = self.fc2(x).view(B, T, self.num_band, self.num_lpc) # (B, T, num_band, num_lpc)
        logits = self.fc3(x.view(B, T, self.num_band, self.num_logit)) # (B, T, num_band, num_logit)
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
        x = F.relu(self.fc1(x).view(B, T, self.num_band, self.num_logit))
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
        gru_b_input_sparsity_densities : list = [1.0, 1.0, 1.0],
        use_weight_norm : bool = True,
        **kwargs,
    ):
        super().__init__()
        assert repeat_factor % num_band == 0, f" repeat_factor ({repeat_factor}) must be divisible by num_band ({num_band})."
        assert quantized_bit % 2 == 0, f"quantized_bit ({quantized_bit}) must be even."
        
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
        self.coarse_dualfc = DualFC(
            gru_hidden_sizes["coarse_b"],
            num_logit=self.Qh,
            num_band=num_band,
            num_lpc=num_lpc,
        )
        self.fine_dualfc = DualFC(
            gru_hidden_sizes["fine_c"],
            num_logit=self.Qh,
            num_band=num_band,
            num_lpc=num_lpc,
        )

        # lpc embedding
        self.register_buffer("shift_lpc", torch.LongTensor([x for x in range(0, num_lpc*num_band*self.Qh, num_band*self.Qh)]))
        self.coarse_lpc_embedding = nn.Embedding(num_lpc*num_band*self.Qh, self.Qh)
        self.fine_lpc_embedding = nn.Embedding(num_lpc*num_band*self.Qh, self.Qh)
        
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
        nn.init.constant_(self.coarse_lpc_embedding.weight, 0.0)
        nn.init.constant_(self.fine_lpc_embedding.weight, 0.0)
        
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
        x_c_lpc = x_coarse[:, :-1] # (B, T+K-1, M)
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
        x_f_pre_embed = self.fine_wav_embedding(x_f_pre + self.shift_band).view(B, -1, self.num_band*self.wav_embedding_size) # (B, T, num_band*wav_embedding_size)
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
        
        logits_coarse, lpc_coarse = self.coarse_dualfc(out_b) # (B, T, M, Qh) / (B, T, M, K)
        logits_fine, lpc_fine = self.fine_dualfc(out_c)   # (B, T, M, Qh) / (B, T, M, K)

        # lpc driven sampling
        x_c_lpc = (x_c_lpc + self.shift_band).unfold(1, self.num_lpc, 1) # (B, T+K-1, M) -> (B, T, M, K)
        x_f_lpc = (x_f_lpc + self.shift_band).unfold(1, self.num_lpc, 1) # (B, T+K-1, M) -> (B, T, M, K)
        x_c_lpc_embed = self.coarse_lpc_embedding(x_c_lpc + self.shift_lpc) # (B, T, M, K, Qh)
        x_f_lpc_embed = self.fine_lpc_embedding(x_f_lpc + self.shift_lpc) # (B, T, M, K, Qh)
        logits_coarse_delta = torch.sum(x_c_lpc_embed * lpc_coarse.unsqueeze(-1), dim=3) # (B, T, M, Qh)
        logits_fine_delta = torch.sum(x_f_lpc_embed * lpc_fine.unsqueeze(-1), dim=3) # (B, T, M, Qh)

        logits_coarse = logits_coarse_delta + logits_coarse # (B, T, M, Qh)
        logits_fine = logits_fine_delta + logits_fine # (B, T, M, Qh)

        # compute loss
        logits_coarse = torch.permute(logits_coarse, (0, 3, 1, 2))
        logits_fine = torch.permute(logits_fine, (0, 3, 1, 2))
        loss_coarse = F.cross_entropy(logits_coarse, x_c_cur, reduction="mean")
        loss_fine = F.cross_entropy(logits_fine, x_f_cur, reduction="mean")
        loss_L1 = (logits_coarse.abs() + logits_fine.abs()).mean()
        
        return loss_coarse, loss_fine, loss_L1
    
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
        shift_lpc = self.shift_lpc # (K,)
        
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
        #x_pre = encode_mulaw_torch(torch.zeros(B, M, dtype=torch.float), Q).long()
        #x_c_pre, x_f_pre = x_pre // Qh, x_pre % Qh
        x_c_pre = torch.empty(B, M, dtype=torch.long).fill_(self.pad_value_coarse) # (B, M)
        x_f_pre = torch.empty(B, M, dtype=torch.long).fill_(self.pad_value_fine) # (B, M)

        x_c_pre_embed = self.coarse_wav_embedding(x_c_pre + shift_band).view(B, M*Qe) # (B, M*Qe)
        x_f_pre_embed = self.fine_wav_embedding(x_f_pre + shift_band).view(B, M*Qe)   # (B, M*Qe)

        x_c_lpc = torch.empty(M, K, dtype=torch.long).fill_(self.pad_value_coarse) # (M, K)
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
            logits_coarse, lpc_coarse = self.coarse_dualfc(input) # (B, T, M, Qh) / (B, T, M, K)
            logits_coarse, lpc_coarse = logits_coarse.view(M, Qh), lpc_coarse.view(M, K, 1) # (M, Qh) / (M, K, 1)
            x_c_lpc_embed = self.coarse_lpc_embedding(x_c_lpc + shift_band.view(M, 1) + shift_lpc) # (M, K, Qh)
            logits_coarse_delta = torch.sum(x_c_lpc_embed * lpc_coarse, dim=1) # (M, Qh)
            #x_c_cur = mix_sampling(logits_coarse + logits_coarse_delta, dim=-1, h=3) # (M,)
            #x_c_cur = gumbel_sampling(logits_coarse + logits_coarse_delta, dim=-1)
            x_c_cur = softmax_sampling(logits_coarse + logits_coarse_delta, dim=-1, temperature=1.0) # (M,)
            x_c_cur_embed = self.coarse_wav_embedding(x_c_cur + shift_band).view(B, M*Qe) # (B, M*Qe)
            
            input = torch.cat((feat_embed[:,i,:], x_c_cur_embed, hb), dim=-1)
            hc = fine_gru_c(input, hc)
            input = hc.unsqueeze(1) # (B=1, T=1, C)
            logits_fine, lpc_fine = self.fine_dualfc(input) # (B, T, M, Qh) / (B, T, M, K)
            logits_fine, lpc_fine = logits_fine.view(M, Qh), lpc_fine.view(M, K, 1) # (M, Qh) / (M, K, 1)
            x_f_lpc_embed = self.fine_lpc_embedding(x_f_lpc + shift_band.view(M, 1) + shift_lpc) # (M, K, Qh)
            logits_fine_delta = torch.sum(x_f_lpc_embed * lpc_fine, dim=1) # (M, Qh)
            #x_f_cur = mix_sampling(logits_fine + logits_fine_delta, dim=-1, h=2) # (M,)
            #x_f_cur = gumbel_sampling(logits_fine + logits_fine_delta, dim=-1)
            x_f_cur = softmax_sampling(logits_fine + logits_fine_delta, dim=-1, temperature=1.0) # (M,)
            x_f_cur_embed = self.fine_wav_embedding(x_f_cur + shift_band).view(B, M*Qe) # (B, M*Qe)
            
            # shift x
            x_c_pre_embed, x_f_pre_embed = x_c_cur_embed, x_f_cur_embed
            x_c_lpc = torch.cat((x_c_lpc[:, 1:], x_c_cur.view(M, 1)), dim=1) # (M, K)
            x_f_lpc = torch.cat((x_f_lpc[:, 1:], x_f_cur.view(M, 1)), dim=1) # (M, K)

            # output x            
            x_cur = x_c_cur * Qh + x_f_cur
            x = decode_mulaw_torch(x_cur, Q)
            out_x_mb[:,i] = x
            #print(f"i={i} ", F.softmax(logits_x_c,-1).max(-1)[0], F.softmax(logits_x_f,-1).max(-1)[0], x_c_cur, x_f_cur)
            
        return out_x_mb # (M,T)
    
    def generate(self, feat):
        
        # get params of modules
        feat_in_weight = self.feat_in.weight.data.cpu().numpy() # (Cout, Cin)
        feat_in_bias = self.feat_in.bias.data.cpu().numpy() # (Cout,)
        feat_conv_weight = self.feat_conv.weight.data.cpu().numpy() # (Cout, Cin, Kernel)
        feat_conv_bias = self.feat_conv.bias.data.cpu().numpy()
        feat_embedding_weight = self.feat_embedding.weight.data.cpu().numpy() # (Cout, Cin)
        feat_embedding_bias = self.feat_embedding.bias.data.cpu().numpy()
        layer_norm_weight = self.layer_norm.weight.data.cpu().numpy() # (C,)
        layer_norm_bias = self.layer_norm.bias.data.cpu().numpy() # (C,)
        coarse_wav_embedding_weight = self.coarse_wav_embedding.weight.data.cpu().numpy() # (M*Qh, Qe)
        fine_wav_embedding_weight = self.fine_wav_embedding.weight.data.cpu().numpy() # (M*K*Qh, Qe)
        coarse_lpc_embedding_weight = self.coarse_lpc_embedding.weight.data.cpu().numpy() # (K*M*Qh, Qh)
        fine_lpc_embedding_weight = self.fine_lpc_embedding.weight.data.cpu().numpy() # (K*M*Qh, Qh)
        coarse_gru_a_weight_ih = self.coarse_gru_a.weight_ih_l0.data.cpu().numpy() # (3*hidden_size, input_size)
        coarse_gru_a_weight_hh = (self.coarse_gru_a.weight_hh_l0_orig * self.coarse_gru_a.weight_hh_l0_mask).data.cpu().numpy() if "weight_hh_l0_orig" in self.coarse_gru_a \
             else self.coarse_gru_a.weight_hh_l0.data.cpu().numpy() # (3*hidden_size, hidden_size)
        coarse_gru_a_bias_ih = self.coarse_gru_a.bias_ih_l0.data.cpu().numpy() # (3*hidden_size,)
        coarse_gru_a_bias_hh = self.coarse_gru_a.bias_hh_l0.data.cpu().numpy() # (3*hidden_size,)
        coarse_gru_b_weight_ih = (self.coarse_gru_b.weight_ih_l0_orig * self.coarse_gru_b.weight_ih_l0_mask).data.cpu().numpy() if "weight_ih_l0_orig" in self.coarse_gru_b \
              else self.coarse_gru_b.weight_ih_l0.data.cpu().numpy() # (3*hidden_size, input_size)
        coarse_gru_b_weight_hh = self.coarse_gru_b.weight_hh_l0.data.cpu().numpy() # (3*hidden_size, hidden_size)
        coarse_gru_b_bias_ih = self.coarse_gru_b.bias_ih_l0.data.cpu().numpy() # (3*hidden_size,)
        coarse_gru_b_bias_hh = self.coarse_gru_b.bias_hh_l0.data.cpu().numpy() # (3*hidden_size,)
        fine_gru_c_weight_ih = (self.fine_gru_c.weight_ih_l0_orig * self.fine_gru_c.weight_ih_l0_mask).data.cpu().numpy() # (3*hidden_size, input_size)
        fine_gru_c_weight_hh = self.fine_gru_c.weight_hh_l0.data.cpu().numpy() # (3*hidden_size, hidden_size)
        fine_gru_c_bias_ih = self.fine_gru_c.bias_ih_l0.data.cpu().numpy() # (3*hidden_size,)
        fine_gru_c_bias_hh = self.fine_gru_c.bias_hh_l0.data.cpu().numpy() # (3*hidden_size,)
        coarse_dualfc_fc1_weight = self.coarse_dualfc.fc1.weight.data.cpu().numpy() # (Cout, Cin)
        coarse_dualfc_fc1_bias = self.coarse_dualfc.fc1.bias.data.cpu().numpy()
        coarse_dualfc_fc2_weight = self.coarse_dualfc.fc2.weight.data.cpu().numpy() # (Cout, Cin)
        coarse_dualfc_fc2_bias = self.coarse_dualfc.fc2.bias.data.cpu().numpy()
        coarse_dualfc_fc3_weight = self.coarse_dualfc.fc3.weight.data.cpu().numpy() # (Cout, Cin)
        coarse_dualfc_fc3_bias = self.coarse_dualfc.fc3.bias.data.cpu().numpy()
        fine_dualfc_fc1_weight = self.fine_dualfc.fc1.weight.data.cpu().numpy() # (Cout, Cin)
        fine_dualfc_fc1_bias = self.fine_dualfc.fc1.bias.data.cpu().numpy()
        fine_dualfc_fc2_weight = self.fine_dualfc.fc2.weight.data.cpu().numpy() # (Cout, Cin)
        fine_dualfc_fc2_bias = self.fine_dualfc.fc2.bias.data.cpu().numpy()
        fine_dualfc_fc3_weight = self.fine_dualfc.fc3.weight.data.cpu().numpy() # (Cout, Cin)
        fine_dualfc_fc3_bias = self.fine_dualfc.fc3.bias.data.cpu().numpy()
        
        sigmoid = lambda x: 1 / (1 + np.exp(-x))
        relu = lambda x: np.maximum(0, x)
        tanh = lambda x: (1 - np.exp(-2*x)) / (2 + np.exp(-2*x))
        
        def glu(x, axis=-1):
            xa, xb = np.split(x, 2, axis=axis)
            x = xa * sigmoid(xb)
            return x
        
        def linear(x, w, b):
            return np.matmul(x, w.T) + b
        
        def embedding(x, w):
            return w[x]
        
        def conv(x, w, b):
            # x: (T, Cin); y: (T-k+1, Cout); w:(Cout, Cin, k); b:(Cout,)
            y = np.zeros((x.shape[0]-w.shape[2]+1, w.shape[0]), dtype=np.float32)
            for i in range(len(y)):
                y[i,:] = b
                for k in range(w.shape[2]):
                    y[i,:] += np.matmul(x[i+k,:], w[:,:,k].T)
            return y
        
        def convtranspose1d(x, w, b):
            # x: (T, Cin); y: (T*k, Cout); w:(Cin, Cout, k); b:(Cout,)
            y = np.zeros((x.shape[0]*w.shape[2], w.shape[0]), dtype=np.float32)
            u = w.shape[2]
            for i in range(len(x)):
                for k in range(u):
                    y[i*u+k,:] = b
                    y[i*u+k,:] += np.matmul(x[i,:], w[:,:,k])
            return y
        
        def grucell(x, h, w_ih, w_hh, b_ih, b_hh):
            rzn_ih = np.matmul(x, w_ih.T) + b_ih
            rzn_hh = np.matmul(h, w_hh.T) + b_hh
            rz_ih, n_ih = rzn_ih[:rzn_ih.shape[-1] * 2 // 3], rzn_ih[rzn_ih.shape[-1] * 2 // 3:]
            rz_hh, n_hh = rzn_hh[:rzn_hh.shape[-1] * 2 // 3], rzn_hh[rzn_hh.shape[-1] * 2 // 3:]
            rz = sigmoid(rz_ih + rz_hh)
            r, z = np.split(rz, 2, -1)
            n = np.tanh(n_ih + r * n_hh)
            h = (1 - z) * n + z * h
            return h
        
        def dual_fc(x, w1, b1, w2, b2, w3, b3, M, K, Q):
            x = linear(x, w1, b1)
            x = tanh(x)
            lpc = linear(x, w2, b2).reshape(M, K) # (M, K, 1)
            logits = linear(x.reshape(M, Q), w3, b3) # (M, Q)
            return logits, lpc
        
        def gumbel_sampling(logits):
            u = np.random.uniform(0., 1., logits.shape) # (M, Q)
            logits_gumbel = logits - np.log(-np.log(u))
            indices = np.argmax(logits_gumbel, axis=1)
            return indices
        
        def softmax_sampling(logits):
            ps = np.exp(logits) # (M,Q)
            ps = ps / np.sum(ps, axis=-1, keepdims=True)
            m = [ np.random.choice(len(p),p=p) for p in ps ]
            return np.array(m, dtype=np.int)
        
        def max_sampling(logits):
            indices = np.argmax(logits, axis=1)
            return indices
        
        def mix_sampling(logits, h):
            g = gumbel_sampling(logits)
            m = max_sampling(logits)
            g[:h] = m[:h]
            return g
        
        # config vars
        Q, Qh, Qe = self.Q, self.Qh, self.wav_embedding_size
        M, K = self.num_band, self.num_lpc
        shift_band = self.shift_band.numpy() # (M,)
        shift_lpc = self.shift_lpc.numpy() # (K,)
        
        # feat: mel, (T', C)
        if isinstance(feat, torch.Tensor):
            feat = feat.cpu().numpy()
        assert feat.shape[1] == self.feat_channels
        
        # auxiliary network
        feat_in = linear(feat, feat_in_weight, feat_in_bias) # (T', C)
        feat_conv = conv(feat_in, feat_conv_weight, feat_conv_bias)
        fa, fb = np.split(feat_conv, 2, axis=-1)
        fa = fa + feat_in[:, self.feat_inspective["previous"]:-self.feat_inspective["future"]]
        feat_conv = fa * sigmoid(fb)
        feat_embed = linear(feat_conv, feat_embedding_weight, feat_embedding_bias) # (T',C')
        var, mean = np.var(feat_embed, axis=-1, keepdims=True), np.mean(feat_embed, axis=-1, keepdims=True)
        feat_embed = (feat_embed - mean) / np.sqrt(var + 1e-5)
        feat_embed = feat_embed * layer_norm_weight + layer_norm_bias
        feat_embed = np.repeat(feat_embed, self.repeat_factor, axis=0) # (T, C')
        T = feat_embed.shape[0]
        
        # sampling network
        out_x_mb = np.zeros((M, T), dtype=np.float32) # (M,T)
        #x_pre = encode_mulaw_numpy(np.zeros(M, dtype=np.float32), Q)
        #x_c_pre, x_f_pre = x_pre // Qh, x_pre % Qh
        x_c_pre = np.empty((M,), dtype=np.int32).fill(self.pad_value_coarse)
        x_f_pre = np.empty((M,), dtype=np.int32).fill(self.pad_value_fine)
        x_c_pre_embed = embedding(x_c_pre + shift_band, coarse_wav_embedding_weight).reshape(-1) # (M*Qe,)
        x_f_pre_embed = embedding(x_f_pre + shift_band, fine_wav_embedding_weight).reshape(-1)   # (M*Qe,)

        x_c_lpc = np.empty((M, K), dtype=np.int32).fill(self.pad_value_coarse)
        x_f_lpc = np.empty((M, K), dtype=np.int32).fill(self.pad_value_fine)
        
        ha = np.zeros(coarse_gru_a_weight_hh.shape[1], dtype=np.float32)
        hb = np.zeros(coarse_gru_b_weight_hh.shape[1], dtype=np.float32)
        hc = np.zeros(fine_gru_c_weight_hh.shape[1], dtype=np.float32)
        
        for i in range(out_x_mb.shape[1]):
            input = np.concatenate((feat_embed[i,:], x_c_pre_embed, x_f_pre_embed))
            ha = grucell(input, ha, coarse_gru_a_weight_ih, coarse_gru_a_weight_hh, coarse_gru_a_bias_ih, coarse_gru_a_bias_hh)
            
            input = np.concatenate((feat_embed[i,:], ha))
            hb = grucell(input, hb, coarse_gru_b_weight_ih, coarse_gru_b_weight_hh, coarse_gru_b_bias_ih, coarse_gru_b_bias_hh)
            
            logits_coarse, lpc_coarse = dual_fc(hb, coarse_dualfc_fc1_weight, coarse_dualfc_fc1_bias,
                coarse_dualfc_fc2_weight, coarse_dualfc_fc2_bias, coarse_dualfc_fc3_weight, coarse_dualfc_fc3_bias, M, K, Qh)
            x_c_lpc_embed = embedding(x_c_lpc + shift_band.view(M, 1) + shift_lpc, coarse_lpc_embedding_weight) # (M, K, Qh)
            logits_coarse_delta = (x_c_lpc_embed * lpc_coarse).sum(1) # (M, Qh)
            # x_c_cur = gumbel_sampling(logits_coarse + logits_coarse_delta, dim=-1)
            x_c_cur = mix_sampling(logits_coarse + logits_coarse_delta, h=3) # (M,)
            x_c_cur_embed = embedding(x_c_cur + shift_band, coarse_wav_embedding_weight).reshape(-1) # (M*Qe,)
            
            input = np.concatenate((feat_embed[i,:], x_c_cur_embed, hb))
            hc = grucell(input, hc, fine_gru_c_weight_ih, fine_gru_c_weight_hh, fine_gru_c_bias_ih, fine_gru_c_bias_hh)
            logits_fine, lpc_fine = dual_fc(hc, fine_dualfc_fc1_weight, fine_dualfc_fc1_bias,
                fine_dualfc_fc2_weight, fine_dualfc_fc2_bias, fine_dualfc_fc3_weight, fine_dualfc_fc3_bias, M, K, Qh)
            x_f_lpc_embed = embedding(x_f_lpc + shift_band.view(M, 1) + shift_lpc, fine_lpc_embedding_weight) # (M, K, Qh)
            logits_fine_delta = (x_f_lpc_embed * lpc_fine).sum(1) # (M, Qh)
            #x_f_cur = gumbel_sampling(logits_fine + logits_fine_delta, dim=-1)
            x_f_cur = mix_sampling(logits_fine + logits_fine_delta, h=2) # (M,)
            x_f_cur_embed = embedding(x_f_cur + shift_band, fine_wav_embedding_weight).reshape(-1) # (M*Qe,)
            
            x_c_pre_embed, x_f_pre_embed = x_c_cur_embed, x_f_cur_embed
            x_c_lpc[:, :-1] = x_c_lpc[:, 1:]
            x_c_lpc[:, -1] = x_c_cur
            x_f_lpc[:, :-1] = x_f_lpc[:, 1:]
            x_f_lpc[:, -1] = x_f_cur
            
            x_cur = x_c_cur * Qh + x_f_cur
            x = decode_mulaw_numpy(x_cur, Q)
            out_x_mb[:,i] = x
        
        return out_x_mb # (M, T)


