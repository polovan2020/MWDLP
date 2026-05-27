#!/usr/bin/env python3
"""
Extract weights from a trained MWDLP PyTorch model checkpoint
and generate nnet_data.c / nnet_data.h / model_config.h for C inference.

Usage:
    python extract_weights.py <model_checkpoint> <output_dir>

Example:
    python extract_weights.py ../checkpoints/mwdlp_24k.pt ../source/
"""

import sys
import os
import json
import numpy as np

def pad16(x):
    """Pad size up to next multiple of 16."""
    return (x + 15) & ~15

def write_c_array(f, name, data, align=64):
    """Write a C array with alignment."""
    f.write(f"ALIGN64 const float {name}[{len(data)}] = {{\n")
    for i in range(0, len(data), 8):
        row = data[i:i+8]
        f.write("  " + ", ".join(f"{v:.8f}f" for v in row) + ",\n")
    f.write("};\n\n")

def write_c_int_array(f, name, data, align=64):
    """Write a C int array with alignment."""
    f.write(f"ALIGN64 const int {name}[{len(data)}] = {{\n")
    for i in range(0, len(data), 16):
        row = data[i:i+16]
        f.write("  " + ", ".join(str(v) for v in row) + ",\n")
    f.write("};\n\n")

def build_sparse_index(weight_matrix):
    """
    Build 8x4 block-structured sparse index for GRU hidden weights.
    Matches GRUHiddenSparsity's sparsity pattern:
    1. Extract diagonal weights separately (3*N,)
    2. Zero out diagonal from weight matrix
    3. For each 8-row block, skip all-zero 4-col blocks, store only non-zero 8x4 blocks

    weight_matrix: (3*N, N) numpy array (already with sparsity mask applied)

    Returns: (diag_weights, sparse_weights, idx_array)
    diag_weights: (3*N,) diagonal elements
    sparse_weights: concatenated non-zero 8x4 blocks (each 32 floats, stored column-major)
    idx_array: for each 8-row block: [count, col_block_index_0, col_block_index_1, ...]
    """
    N = weight_matrix.shape[1]
    A = weight_matrix.copy()

    # Step 1: Extract diagonal weights
    diag = np.concatenate([np.diag(A[:N, :N]),
                           np.diag(A[N:2*N, :N]),
                           np.diag(A[2*N:, :N])])

    # Step 2: Zero out diagonal from A
    A[:N, :N] = A[:N, :N] - np.diag(np.diag(A[:N, :N]))
    A[N:2*N, :N] = A[N:2*N, :N] - np.diag(np.diag(A[N:2*N, :N]))
    A[2*N:, :N] = A[2*N:, :N] - np.diag(np.diag(A[2*N:, :N]))

    # Step 3: Build 8x4 block sparse index
    nb_8row_blocks = 3 * N // 8
    nb_4col_blocks = N // 4

    sparse_weights = []
    idx_array = []

    for i in range(nb_8row_blocks):
        pos = len(idx_array)
        idx_array.append(-1)  # placeholder for count
        nb_nonzero = 0
        for j in range(nb_4col_blocks):
            block = A[i*8:(i+1)*8, j*4:(j+1)*4]
            if np.sum(np.abs(block)) > 1e-10:
                nb_nonzero += 1
                idx_array.append(j)
                # Store 8x4 block in column-major order for C sgemv
                sparse_weights.extend(block.T.flatten().tolist())
        idx_array[pos] = nb_nonzero

    return diag, np.array(sparse_weights, dtype=np.float32), np.array(idx_array, dtype=np.int32)


def build_sparse_input_index(weight_matrix):
    """
    Build 8x4 block-structured sparse index for GRU input weights.
    Matches GRUInputSparsity's sparsity pattern:
    - weight_matrix is (3*N, M2) where M2 is the sparse input portion
    - Sparsity is applied in 8-row x 4-column blocks
    - Each block is either fully present or fully zeroed

    weight_matrix: (3*N, M2) numpy array (already with sparsity mask applied)

    Returns: (sparse_weights, idx_array)
    sparse_weights: concatenated non-zero 8x4 blocks (each 32 floats, stored column-major)
    idx_array: for each 8-row block: [count, col_block_index_0, col_block_index_1, ...]
    """
    N3, M2 = weight_matrix.shape
    N = N3 // 3
    assert N3 % 8 == 0 and M2 % 4 == 0

    nb_row_blocks = N3 // 8   # total 8-row blocks across all 3 gates
    nb_col_blocks = M2 // 4   # total 4-column blocks

    sparse_weights = []
    idx_array = []

    for i in range(nb_row_blocks):
        pos = len(idx_array)
        idx_array.append(-1)  # placeholder for count
        nb_nonzero = 0
        for j in range(nb_col_blocks):
            block = weight_matrix[i*8:(i+1)*8, j*4:(j+1)*4]
            if np.sum(np.abs(block)) > 1e-10:
                nb_nonzero += 1
                idx_array.append(j)
                # Store 8x4 block in column-major order for C sgemv
                sparse_weights.extend(block.T.flatten().tolist())
        idx_array[pos] = nb_nonzero

    return np.array(sparse_weights, dtype=np.float32), np.array(idx_array, dtype=np.int32)

def extract_conv1d_weights(conv_weight, conv_bias):
    """
    PyTorch Conv1d weight: (out_channels, in_channels, kernel_size)
    We need column-major (out_channels, in_channels*kernel_size) for sgemv_accum16.
    
    Important: sgemv_accum16 computes output[i] += sum_j weights[j*stride + i] * x[j].
    The input x is assembled from ring buffer as time-major: x[k*in_ch + c] for time k, channel c.
    So the weight at position j = k*in_ch + c must match conv_weight[out, c, k].
    We transpose (out, in, ks) -> (out, ks, in) before reshaping to achieve this.
    """
    out_ch, in_ch, ks = conv_weight.shape
    # Reorder: (out, in, ks) -> (out, ks, in) -> (out, ks*in) (time-major)
    w = conv_weight.transpose(0, 2, 1).reshape(out_ch, -1)  # (out_ch, ks*in_ch)
    # Column-major: store as (ks*in_ch, out_ch) flattened
    w_cm = w.T.flatten()
    return w_cm, conv_bias

def extract_linear_weights(linear_weight, linear_bias):
    """
    PyTorch Linear weight: (out_features, in_features)
    For sgemv_accum16: need (out_features, in_features) column-major
    """
    out_f, in_f = linear_weight.shape
    # Column-major: transpose then flatten
    w_cm = linear_weight.T.flatten()
    return w_cm, linear_bias

def extract_gru_weights(weight_ih, weight_hh, bias_ih, bias_hh, input_size, hidden_size):
    """
    PyTorch GRU weights: weight_ih (3*hidden, input), weight_hh (3*hidden, hidden)
    bias_ih (3*hidden), bias_hh (3*hidden)
    Order: [z, r, h] for both input and recurrent

    Our C code expects:
    - input_weights: (3*N, M) column-major
    - recurrent_weights: (3*N, N) column-major
    - bias: concatenated [bias_ih(3N), bias_hh(3N)]
    """
    # Input weights: column-major
    w_ih_cm = weight_ih.T.flatten()  # (input, 3*hidden) -> flatten column-major
    # Recurrent weights: column-major
    w_hh_cm = weight_hh.T.flatten()
    # Concatenated bias
    bias = np.concatenate([bias_ih, bias_hh])
    return w_ih_cm, w_hh_cm, bias

def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <model_checkpoint> <output_dir>")
        sys.exit(1)

    checkpoint_path = sys.argv[1]
    output_dir = sys.argv[2]

    os.makedirs(output_dir, exist_ok=True)

    # Load checkpoint the same way as synthesize.py
    import torch
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import networks

    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model_type = state_dict["model_type"]
    model_params = state_dict["model_params"]
    model = getattr(networks, model_type)(**model_params)
    model.load_state_dict(state_dict["model"])
    model.remove_weight_norm()
    model = model.eval()

    # Extract config from model_params (same as synthesize.py)
    feat_channels = model_params["feat_channels"]
    feat_embedding_size = model_params["feat_embedding_size"]
    repeat_factor = model_params["repeat_factor"]
    feat_inspective = model_params["feat_inspective"]
    num_band = model_params["num_band"]
    num_lpc = model_params["num_lpc"]
    quantized_bit = model_params["quantized_bit"]
    wav_embedding_size = model_params["wav_embedding_size"]
    gru_sizes = model_params["gru_hidden_sizes"]
    taps = model_params["taps"]
    beta = model_params["beta"]
    mel_gain = model_params.get("mel_gain", None)
    mel_bias = model_params.get("mel_bias", None)

    Q = 2 ** quantized_bit
    Qh = 2 ** (quantized_bit // 2)
    repeat_factor_per_band = repeat_factor // num_band
    kernel_size = sum(feat_inspective.values())
    gru_a_hidden = gru_sizes["coarse_a"]
    gru_b_hidden = gru_sizes["coarse_b"]
    gru_c_hidden = gru_sizes["fine_c"]

    gru_a_input = feat_embedding_size + num_band * wav_embedding_size + num_band * wav_embedding_size
    gru_b_input = feat_embedding_size + gru_a_hidden
    gru_c_input = feat_embedding_size + num_band * wav_embedding_size + gru_b_hidden

    # ===== Write model_config.h =====
    with open(os.path.join(output_dir, "model_config.h"), "w") as f:
        f.write("/* Auto-generated by extract_weights.py - DO NOT EDIT */\n")
        f.write("#ifndef MODEL_CONFIG_H\n#define MODEL_CONFIG_H\n\n")
        f.write(f"#define FEAT_CHANNELS           {feat_channels}\n")
        f.write(f"#define FEAT_EMBEDDING_SIZE     {feat_embedding_size}\n")
        f.write(f"#define FEAT_CONV_KERNEL_SIZE   {kernel_size}\n")
        f.write(f"#define FEAT_INSPECTIVE_PREV    {feat_inspective['previous']}\n")
        f.write(f"#define FEAT_INSPECTIVE_FUTURE  {feat_inspective['future']}\n\n")
        f.write(f"#define QUANTIZED_BIT           {quantized_bit}\n")
        f.write(f"#define Q                       {Q}\n")
        f.write(f"#define QH                      {Qh}\n")
        f.write(f"#define MU_LAW_ZERO             (Q / 2)  /* encode_mulaw(0.0f, Q) */\n")
        f.write(f"#define NUM_BAND                {num_band}\n")
        f.write(f"#define NUM_LPC                 {num_lpc}\n")
        f.write(f"#define REPEAT_FACTOR           {repeat_factor_per_band}\n")
        f.write(f"#define WAV_EMBEDDING_SIZE      {wav_embedding_size}\n\n")
        f.write(f"#define GRU_A_HIDDEN_SIZE       {gru_a_hidden}\n")
        f.write(f"#define GRU_B_HIDDEN_SIZE       {gru_b_hidden}\n")
        f.write(f"#define GRU_C_HIDDEN_SIZE       {gru_c_hidden}\n\n")
        f.write(f"#define GRU_A_INPUT_SIZE        (FEAT_EMBEDDING_SIZE + NUM_BAND * WAV_EMBEDDING_SIZE + NUM_BAND * WAV_EMBEDDING_SIZE)\n")
        f.write(f"#define GRU_B_INPUT_SIZE        (FEAT_EMBEDDING_SIZE + GRU_A_HIDDEN_SIZE)\n")
        f.write(f"#define GRU_C_INPUT_SIZE        (FEAT_EMBEDDING_SIZE + NUM_BAND * WAV_EMBEDDING_SIZE + GRU_B_HIDDEN_SIZE)\n\n")
        f.write(f"#define PQMF_SUBBANDS           {num_band}\n")
        f.write(f"#define PQMF_BANDS_PAD          8     /* SIMD-friendly (AVX: 8, NEON: 4*2) */\n")
        f.write(f"#define PQMF_TAPS               {taps}\n")
        f.write(f"#define PQMF_BETA               {beta}f\n")
        f.write(f"#define PQMF_FILTER_LEN         (PQMF_TAPS + 1)\n\n")
        f.write(f"#define PREEMPH                 0.85f\n\n")
        f.write(f"#define FEAT_IN_OUT_SIZE        FEAT_CHANNELS\n")
        f.write(f"#define FEAT_CONV_OUT_SIZE      (FEAT_CHANNELS * 2)\n")
        f.write(f"#define FEAT_EMBED_OUT_SIZE     FEAT_EMBEDDING_SIZE\n\n")
        f.write(f"#define COARSE_DUAL_FC1_OUT     (QH * NUM_BAND)\n")
        f.write(f"#define COARSE_DUAL_FC2_OUT     QH\n\n")
        f.write(f"#define FINE_FC1_OUT            ((QH * 2 + NUM_LPC * 2) * NUM_BAND)\n")
        f.write(f"#define FINE_FC2_OUT            (QH * 2 + NUM_LPC * 2)\n\n")
        f.write(f"#define LPC_EMBED_NB_INPUTS     (NUM_BAND * QH)\n")
        f.write(f"#define LPC_EMBED_DIM           QH\n\n")
        f.write(f"#define MAX_RNN_NEURONS_VAL     GRU_A_HIDDEN_SIZE\n")
        f.write(f"#define MAX_GRU_INPUT           GRU_A_INPUT_SIZE\n\n")
        # mel_gain / mel_bias (always emitted, defaults to 1.0/0.0 if not in model)
        if mel_gain is not None and mel_bias is not None:
            f.write(f"static const float mel_gain[{feat_channels}] = {{\n")
            for i in range(0, len(mel_gain), 8):
                row = mel_gain[i:i+8]
                f.write("  " + ", ".join(f"{v:.8f}f" for v in row) + ",\n")
            f.write("};\n\n")
            f.write(f"static const float mel_bias[{feat_channels}] = {{\n")
            for i in range(0, len(mel_bias), 8):
                row = mel_bias[i:i+8]
                f.write("  " + ", ".join(f"{v:.8f}f" for v in row) + ",\n")
            f.write("};\n\n")
        else:
            f.write(f"static const float mel_gain[{feat_channels}] = {{\n")
            for i in range(0, feat_channels, 8):
                f.write("  " + ", ".join(["1.0f"] * min(8, feat_channels - i)) + ",\n")
            f.write("};\n\n")
            f.write(f"static const float mel_bias[{feat_channels}] = {{\n")
            for i in range(0, feat_channels, 8):
                f.write("  " + ", ".join(["0.0f"] * min(8, feat_channels - i)) + ",\n")
            f.write("};\n\n")
        f.write("#endif /* MODEL_CONFIG_H */\n")

    # ===== Extract weights directly from model instance =====
    # After remove_weight_norm(), all weights are clean (no parametrizations)
    print("Extracting weights...")

    # Auxiliary network
    feat_in_w = model.feat_in.weight.detach().numpy().astype(np.float32)
    feat_in_b = model.feat_in.bias.detach().numpy().astype(np.float32)

    feat_conv_w = model.feat_conv.weight.detach().numpy().astype(np.float32)
    feat_conv_b = model.feat_conv.bias.detach().numpy().astype(np.float32)

    feat_embed_w = model.feat_embedding.weight.detach().numpy().astype(np.float32)
    feat_embed_b = model.feat_embedding.bias.detach().numpy().astype(np.float32)

    ln_gamma = model.layer_norm.weight.detach().numpy().astype(np.float32)
    ln_beta = model.layer_norm.bias.detach().numpy().astype(np.float32)

    # Embeddings
    coarse_embed_w = model.coarse_wav_embedding.weight.detach().numpy().astype(np.float32)
    fine_embed_w = model.fine_wav_embedding.weight.detach().numpy().astype(np.float32)
    lpc_embed_w = model.lpc_embedding.weight.detach().numpy().astype(np.float32)

    # GRU weights (after remove_weight_norm, these are the actual weights)
    # NOTE: prune.identity overwrites .weight with a dummy, the real weight is .weight_orig
    # For GRU A (GRUHiddenSparsity on weight_hh), for GRU B (GRUInputSparsity on weight_ih)
    gru_a_ih = model.coarse_gru_a.weight_ih_l0.detach().numpy().astype(np.float32)
    gru_a_hh_orig = model.coarse_gru_a.weight_hh_l0.detach().numpy().astype(np.float32)  # may be random
    gru_a_bih = model.coarse_gru_a.bias_ih_l0.detach().numpy().astype(np.float32)
    gru_a_bhh = model.coarse_gru_a.bias_hh_l0.detach().numpy().astype(np.float32)

    gru_b_ih_orig = model.coarse_gru_b.weight_ih_l0.detach().numpy().astype(np.float32)  # may be random
    gru_b_hh = model.coarse_gru_b.weight_hh_l0.detach().numpy().astype(np.float32)
    gru_b_bih = model.coarse_gru_b.bias_ih_l0.detach().numpy().astype(np.float32)
    gru_b_bhh = model.coarse_gru_b.bias_hh_l0.detach().numpy().astype(np.float32)

    gru_c_ih = model.fine_gru_c.weight_ih_l0.detach().numpy().astype(np.float32)
    gru_c_hh = model.fine_gru_c.weight_hh_l0.detach().numpy().astype(np.float32)
    gru_c_bih = model.fine_gru_c.bias_ih_l0.detach().numpy().astype(np.float32)
    gru_c_bhh = model.fine_gru_c.bias_hh_l0.detach().numpy().astype(np.float32)

    # Apply sparsity masks to GRU weights; where prune.identity backs up, use _orig * mask
    if hasattr(model.coarse_gru_a, 'weight_hh_l0_mask'):
        gru_a_hh = model.coarse_gru_a.weight_hh_l0_orig.detach().numpy().astype(np.float32) * \
                   model.coarse_gru_a.weight_hh_l0_mask.detach().numpy().astype(np.float32)
    else:
        gru_a_hh = gru_a_hh_orig

    if hasattr(model.coarse_gru_b, 'weight_ih_l0_mask'):
        gru_b_ih = model.coarse_gru_b.weight_ih_l0_orig.detach().numpy().astype(np.float32) * \
                   model.coarse_gru_b.weight_ih_l0_mask.detach().numpy().astype(np.float32)
    else:
        gru_b_ih = gru_b_ih_orig

    # Build sparse index for GRU A recurrent weights (LPCNet printSparseVector style)
    gru_a_diag, gru_a_sparse_w, gru_a_idx = build_sparse_index(gru_a_hh)

    # ===== Split GRU A input projection (LPCNet style) =====
    # GRU A input = [feat_embed(FEAT_EMBEDDING_SIZE), coarse_embed(NUM_BAND*WAV_EMBEDDING_SIZE), fine_embed(NUM_BAND*WAV_EMBEDDING_SIZE)]
    # Split input_weights into:
    #   gru_a_dense_feat: Dense layer for feat_embed part (FEAT_EMBEDDING_SIZE -> 3*N)
    #   gru_a_embed_coarse: Embedding layer for coarse (pre-multiplied E_coarse * W_coarse)
    #   gru_a_embed_fine: Embedding layer for fine (pre-multiplied E_fine * W_fine)
    #
    # gru_a_ih shape: (3*gru_a_hidden, gru_a_input) in PyTorch format
    # Split columns: [0:FEAT_EMBEDDING_SIZE] = feat, [FEAT_EMBEDDING_SIZE:FEAT_EMBEDDING_SIZE+NUM_BAND*WAV_EMBEDDING_SIZE] = coarse, rest = fine

    feat_cols = feat_embedding_size
    coarse_cols = num_band * wav_embedding_size
    fine_cols = num_band * wav_embedding_size

    W_feat = gru_a_ih[:, :feat_cols]                    # (3*N, feat_cols)
    W_coarse = gru_a_ih[:, feat_cols:feat_cols+coarse_cols]  # (3*N, coarse_cols)
    W_fine = gru_a_ih[:, feat_cols+coarse_cols:]         # (3*N, fine_cols)

    # Pre-multiply embedding weights with corresponding input weight columns
    # coarse_embed_w: (NUM_BAND*QH, WAV_EMBEDDING_SIZE)
    # For each band b, the embedding rows are [b*QH : (b+1)*QH], dim = WAV_EMBEDDING_SIZE
    # The corresponding input weight columns are [b*WAV_EMBEDDING_SIZE : (b+1)*WAV_EMBEDDING_SIZE]
    # Pre-multiply: E_b * W_b = (QH, WAV_EMBEDDING_SIZE) * (WAV_EMBEDDING_SIZE, 3*N) = (QH, 3*N)
    # Concatenate all bands: (NUM_BAND*QH, 3*N)
    gru_a_embed_coarse_w = np.zeros((num_band * Qh, 3 * gru_a_hidden), dtype=np.float32)
    for b in range(num_band):
        E_b = coarse_embed_w[b*Qh:(b+1)*Qh, :]                    # (QH, WAV_EMBEDDING_SIZE)
        W_b = W_coarse[:, b*wav_embedding_size:(b+1)*wav_embedding_size]  # (3*N, WAV_EMBEDDING_SIZE)
        gru_a_embed_coarse_w[b*Qh:(b+1)*Qh, :] = E_b @ W_b.T      # (QH, 3*N)

    gru_a_embed_fine_w = np.zeros((num_band * Qh, 3 * gru_a_hidden), dtype=np.float32)
    for b in range(num_band):
        E_b = fine_embed_w[b*Qh:(b+1)*Qh, :]                      # (QH, WAV_EMBEDDING_SIZE)
        W_b = W_fine[:, b*wav_embedding_size:(b+1)*wav_embedding_size]    # (3*N, WAV_EMBEDDING_SIZE)
        gru_a_embed_fine_w[b*Qh:(b+1)*Qh, :] = E_b @ W_b.T        # (QH, 3*N)

    # gru_a_dense_feat: Dense layer (FEAT_EMBEDDING_SIZE -> 3*N), LINEAR activation
    # Bias: use gru_a_bih (input bias, 3*N)
    gru_a_dense_feat_bias = gru_a_bih.copy()
    gru_a_dense_feat_w = W_feat  # (3*N, FEAT_EMBEDDING_SIZE)

    # SparseGRULayer bias: only bias_hh (3*N), matching LPCNet convention
    gru_a_sparse_bias = gru_a_bhh.copy()

    # ===== GRU B: Split input projection into dense_feat + sparse_input =====
    # GRU B input = [feat_embed(FEAT_EMBEDDING_SIZE), gru_a_state(GRU_A_HIDDEN_SIZE)]
    # GRUInputSparsity applies 8x4 block sparsity to gru_a_state part only

    gru_b_W_feat = gru_b_ih[:, :feat_embedding_size]               # (3*gru_b_hidden, FEAT_EMBEDDING_SIZE)
    gru_b_W_gru_a = gru_b_ih[:, feat_embedding_size:]              # (3*gru_b_hidden, GRU_A_HIDDEN_SIZE)

    gru_b_dense_feat_bias = gru_b_bih.copy()                       # (3*gru_b_hidden,)
    gru_b_dense_feat_w = gru_b_W_feat                               # (3*gru_b_hidden, FEAT_EMBEDDING_SIZE)

    # Build sparse index for gru_a_state input portion
    gru_b_sparse_input_w, gru_b_sparse_input_idx = build_sparse_input_index(gru_b_W_gru_a)

    # GRU B recurrent: standard dense
    gru_b_recurrent_bias = gru_b_bhh.copy()                        # (3*gru_b_hidden,)

    # ===== GRU C: Split input projection into dense_feat + embed_coarse + dense_gru_b =====
    # GRU C input = [feat_embed(FEAT_EMBEDDING_SIZE), coarse_embed(NUM_BAND*WAV_EMBEDDING_SIZE), gru_b_state(GRU_B_HIDDEN_SIZE)]
    gru_c_W_feat = gru_c_ih[:, :feat_embedding_size]               # (3*gru_c_hidden, FEAT_EMBEDDING_SIZE)
    gru_c_W_coarse = gru_c_ih[:, feat_embedding_size:feat_embedding_size + num_band * wav_embedding_size]
    gru_c_W_gru_b = gru_c_ih[:, feat_embedding_size + num_band * wav_embedding_size:]

    gru_c_dense_feat_bias = gru_c_bih.copy()                       # (3*gru_c_hidden,)
    gru_c_dense_feat_w = gru_c_W_feat                               # (3*gru_c_hidden, FEAT_EMBEDDING_SIZE)

    # Pre-multiply coarse_embed_w with W_coarse for GRU C
    gru_c_embed_coarse_w = np.zeros((num_band * Qh, 3 * gru_c_hidden), dtype=np.float32)
    for b in range(num_band):
        E_b = coarse_embed_w[b*Qh:(b+1)*Qh, :]
        W_b = gru_c_W_coarse[:, b*wav_embedding_size:(b+1)*wav_embedding_size]
        gru_c_embed_coarse_w[b*Qh:(b+1)*Qh, :] = E_b @ W_b.T

    # gru_b_state part: dense (small size: 32 neurons)
    gru_c_dense_gru_b_w = gru_c_W_gru_b                            # (3*gru_c_hidden, GRU_B_HIDDEN_SIZE)

    # GRU C recurrent: standard dense
    gru_c_recurrent_bias = gru_c_bhh.copy()                        # (3*gru_c_hidden,)

    # DuaLinear (coarse)
    coarse_fc1_w = model.coarse_dualinear.fc1.weight.detach().numpy().astype(np.float32)
    coarse_fc1_b = model.coarse_dualinear.fc1.bias.detach().numpy().astype(np.float32)
    coarse_fc2_w = model.coarse_dualinear.fc2.weight.detach().numpy().astype(np.float32)
    coarse_fc2_b = model.coarse_dualinear.fc2.bias.detach().numpy().astype(np.float32)

    # DualFC (fine)
    fine_fc1_w = model.fine_dualfc.fc1.weight.detach().numpy().astype(np.float32)
    fine_fc1_b = model.fine_dualfc.fc1.bias.detach().numpy().astype(np.float32)
    fine_fc2_w = model.fine_dualfc.fc2.weight.detach().numpy().astype(np.float32)
    fine_fc2_b = model.fine_dualfc.fc2.bias.detach().numpy().astype(np.float32)
    fine_factor = model.fine_dualfc.factor.detach().numpy().astype(np.float32)

    # PQMF synthesis filter
    from pqmf import PQMF
    pqmf_obj = PQMF(subbands=num_band, taps=taps, beta=beta)
    # PQMF synthesis filter: transpose from [band][tap] to [tap][band_padded] for SIMD convolution
    pqmf_synthesis = pqmf_obj.synthesis_filter.numpy()  # (1, M, filter_len)
    pqmf_synthesis = pqmf_synthesis.squeeze(0)  # (M, filter_len)
    pqmf_synthesis = pqmf_synthesis.T  # (filter_len, M)
    pqmf_synthesis = np.pad(pqmf_synthesis, ((0, 0), (0, 8 - num_band)))  # (filter_len, 8)
    pqmf_synthesis = pqmf_synthesis.flatten()  # (filter_len * 8,)

    # ===== Transform weights for C layout =====
    # Linear: (out, in) -> column-major (in, out) flattened
    feat_in_w_cm = feat_in_w.T.flatten()
    feat_embed_w_cm = feat_embed_w.T.flatten()
    coarse_fc1_w_cm = coarse_fc1_w.T.flatten()
    coarse_fc2_w_cm = coarse_fc2_w.T.flatten()
    fine_fc1_w_cm = fine_fc1_w.T.flatten()
    fine_fc2_w_cm = fine_fc2_w.T.flatten()

    # Conv1d: (out_ch, in_ch, ks) -> (out_ch, in_ch*ks) column-major
    feat_conv_w_cm, _ = extract_conv1d_weights(feat_conv_w, feat_conv_b)

    # GRU: (3*hidden, input/hidden) -> column-major
    gru_a_dense_feat_w_cm = gru_a_dense_feat_w.T.flatten()

    # GRU B: split input projection
    gru_b_dense_feat_w_cm = gru_b_dense_feat_w.T.flatten()
    gru_b_recurrent_w_cm = gru_b_hh.T.flatten()
    # gru_b_sparse_input_w is already in the format build_sparse_input_index produced (column-major blocks)

    # GRU C: split input projection
    gru_c_dense_feat_w_cm = gru_c_dense_feat_w.T.flatten()
    gru_c_dense_gru_b_w_cm = gru_c_dense_gru_b_w.T.flatten()
    gru_c_recurrent_w_cm = gru_c_hh.T.flatten()

    # ===== Write nnet_data.c =====
    print("Writing nnet_data.c...")
    with open(os.path.join(output_dir, "nnet_data.c"), "w") as f:
        f.write("/* Weight data for MWDLP inference.\n")
        f.write(" * Auto-generated by extract_weights.py - DO NOT EDIT.\n */\n\n")
        f.write('#include "arch.h"\n')
        f.write('#include "nnet_data.h"\n')
        f.write('#include "model_config.h"\n\n')

        # Auxiliary network
        write_c_array(f, "feat_in_bias", np.pad(feat_in_b, (0, pad16(len(feat_in_b)) - len(feat_in_b))))
        write_c_array(f, "feat_in_weights", np.pad(feat_in_w_cm, (0, pad16(len(feat_in_w_cm)) - len(feat_in_w_cm))))

        write_c_array(f, "feat_conv_bias", np.pad(feat_conv_b, (0, pad16(len(feat_conv_b)) - len(feat_conv_b))))
        write_c_array(f, "feat_conv_weights", np.pad(feat_conv_w_cm, (0, pad16(len(feat_conv_w_cm)) - len(feat_conv_w_cm))))

        write_c_array(f, "feat_embedding_bias", np.pad(feat_embed_b, (0, pad16(len(feat_embed_b)) - len(feat_embed_b))))
        write_c_array(f, "feat_embedding_weights", np.pad(feat_embed_w_cm, (0, pad16(len(feat_embed_w_cm)) - len(feat_embed_w_cm))))

        write_c_array(f, "feat_layernorm_gamma", np.pad(ln_gamma, (0, pad16(len(ln_gamma)) - len(ln_gamma))))
        write_c_array(f, "feat_layernorm_beta", np.pad(ln_beta, (0, pad16(len(ln_beta)) - len(ln_beta))))

        # Embeddings (row-major, already correct)
        coarse_embed_pad = np.pad(coarse_embed_w.flatten(), (0, pad16(coarse_embed_w.size) - coarse_embed_w.size))
        write_c_array(f, "coarse_wav_embedding", coarse_embed_pad)
        fine_embed_pad = np.pad(fine_embed_w.flatten(), (0, pad16(fine_embed_w.size) - fine_embed_w.size))
        write_c_array(f, "fine_wav_embedding", fine_embed_pad)
        lpc_embed_pad = np.pad(lpc_embed_w.flatten(), (0, pad16(lpc_embed_w.size) - lpc_embed_w.size))
        write_c_array(f, "lpc_embedding", lpc_embed_pad)

        # GRU A: LPCNet-style split input projection
        # gru_a_dense_feat: Dense layer for feat_embed (FEAT_EMBEDDING_SIZE -> 3*N)
        write_c_array(f, "gru_a_dense_feat_bias", np.pad(gru_a_dense_feat_bias, (0, pad16(len(gru_a_dense_feat_bias)) - len(gru_a_dense_feat_bias))))
        write_c_array(f, "gru_a_dense_feat_weights", np.pad(gru_a_dense_feat_w_cm, (0, pad16(len(gru_a_dense_feat_w_cm)) - len(gru_a_dense_feat_w_cm))))

        # gru_a_embed_coarse: pre-multiplied embedding (NUM_BAND*QH -> 3*N)
        gru_a_embed_coarse_pad = np.pad(gru_a_embed_coarse_w.flatten(), (0, pad16(gru_a_embed_coarse_w.size) - gru_a_embed_coarse_w.size))
        write_c_array(f, "gru_a_embed_coarse", gru_a_embed_coarse_pad)

        # gru_a_embed_fine: pre-multiplied embedding (NUM_BAND*QH -> 3*N)
        gru_a_embed_fine_pad = np.pad(gru_a_embed_fine_w.flatten(), (0, pad16(gru_a_embed_fine_w.size) - gru_a_embed_fine_w.size))
        write_c_array(f, "gru_a_embed_fine", gru_a_embed_fine_pad)

        # GRU A sparse recurrent (LPCNet style: bias_hh only, diag extracted from printSparseVector)
        write_c_array(f, "gru_a_diag_weights", np.pad(gru_a_diag, (0, pad16(len(gru_a_diag)) - len(gru_a_diag))))
        write_c_array(f, "gru_a_sparse_bias", np.pad(gru_a_sparse_bias, (0, pad16(len(gru_a_sparse_bias)) - len(gru_a_sparse_bias))))
        write_c_array(f, "gru_a_recurrent_weights", gru_a_sparse_w)
        write_c_int_array(f, "gru_a_idx", gru_a_idx)

        # GRU B: split input projection (dense_feat + sparse_input) + dense recurrent
        gru_b_bias_data = np.concatenate([gru_b_bih, gru_b_bhh])
        write_c_array(f, "gru_b_bias", np.pad(gru_b_bias_data, (0, pad16(len(gru_b_bias_data)) - len(gru_b_bias_data))))
        write_c_array(f, "gru_b_dense_feat_bias", np.pad(gru_b_dense_feat_bias, (0, pad16(len(gru_b_dense_feat_bias)) - len(gru_b_dense_feat_bias))))
        write_c_array(f, "gru_b_dense_feat_weights", np.pad(gru_b_dense_feat_w_cm, (0, pad16(len(gru_b_dense_feat_w_cm)) - len(gru_b_dense_feat_w_cm))))
        write_c_array(f, "gru_b_sparse_input_weights", gru_b_sparse_input_w)
        write_c_int_array(f, "gru_b_sparse_input_idx", gru_b_sparse_input_idx)
        write_c_array(f, "gru_b_recurrent_bias", np.pad(gru_b_recurrent_bias, (0, pad16(len(gru_b_recurrent_bias)) - len(gru_b_recurrent_bias))))
        write_c_array(f, "gru_b_recurrent_weights", np.pad(gru_b_recurrent_w_cm, (0, pad16(len(gru_b_recurrent_w_cm)) - len(gru_b_recurrent_w_cm))))

        # GRU C: split input projection (dense_feat + embed_coarse + dense_gru_b) + dense recurrent
        gru_c_bias_data = np.concatenate([gru_c_bih, gru_c_bhh])
        write_c_array(f, "gru_c_bias", np.pad(gru_c_bias_data, (0, pad16(len(gru_c_bias_data)) - len(gru_c_bias_data))))
        write_c_array(f, "gru_c_dense_feat_bias", np.pad(gru_c_dense_feat_bias, (0, pad16(len(gru_c_dense_feat_bias)) - len(gru_c_dense_feat_bias))))
        write_c_array(f, "gru_c_dense_feat_weights", np.pad(gru_c_dense_feat_w_cm, (0, pad16(len(gru_c_dense_feat_w_cm)) - len(gru_c_dense_feat_w_cm))))
        gru_c_embed_coarse_pad = np.pad(gru_c_embed_coarse_w.flatten(), (0, pad16(gru_c_embed_coarse_w.size) - gru_c_embed_coarse_w.size))
        write_c_array(f, "gru_c_embed_coarse", gru_c_embed_coarse_pad)
        write_c_array(f, "gru_c_dense_gru_b_weights", np.pad(gru_c_dense_gru_b_w_cm, (0, pad16(len(gru_c_dense_gru_b_w_cm)) - len(gru_c_dense_gru_b_w_cm))))
        write_c_array(f, "gru_c_recurrent_bias", np.pad(gru_c_recurrent_bias, (0, pad16(len(gru_c_recurrent_bias)) - len(gru_c_recurrent_bias))))
        write_c_array(f, "gru_c_recurrent_weights", np.pad(gru_c_recurrent_w_cm, (0, pad16(len(gru_c_recurrent_w_cm)) - len(gru_c_recurrent_w_cm))))

        # Coarse DuaLinear
        write_c_array(f, "coarse_fc1_bias", np.pad(coarse_fc1_b, (0, pad16(len(coarse_fc1_b)) - len(coarse_fc1_b))))
        write_c_array(f, "coarse_fc1_weights", np.pad(coarse_fc1_w_cm, (0, pad16(len(coarse_fc1_w_cm)) - len(coarse_fc1_w_cm))))
        write_c_array(f, "coarse_fc2_bias", np.pad(coarse_fc2_b, (0, pad16(len(coarse_fc2_b)) - len(coarse_fc2_b))))
        write_c_array(f, "coarse_fc2_weights", np.pad(coarse_fc2_w_cm, (0, pad16(len(coarse_fc2_w_cm)) - len(coarse_fc2_w_cm))))

        # Fine DualFC
        write_c_array(f, "fine_fc1_bias", np.pad(fine_fc1_b, (0, pad16(len(fine_fc1_b)) - len(fine_fc1_b))))
        write_c_array(f, "fine_fc1_weights", np.pad(fine_fc1_w_cm, (0, pad16(len(fine_fc1_w_cm)) - len(fine_fc1_w_cm))))
        write_c_array(f, "fine_fc2_bias", np.pad(fine_fc2_b, (0, pad16(len(fine_fc2_b)) - len(fine_fc2_b))))
        write_c_array(f, "fine_fc2_weights", np.pad(fine_fc2_w_cm, (0, pad16(len(fine_fc2_w_cm)) - len(fine_fc2_w_cm))))

        # DualFC factor
        write_c_array(f, "fine_dualfc_factor", np.pad(fine_factor, (0, pad16(len(fine_factor)) - len(fine_factor))))

        # PQMF synthesis filter
        write_c_array(f, "pqmf_synthesis_filter", pqmf_synthesis)

        # Layer structure instances
        f.write("/* ===== Layer structure instances ===== */\n\n")

        f.write(f"const DenseLayer feat_in_layer = {{\n")
        f.write(f"    .bias = feat_in_bias,\n")
        f.write(f"    .input_weights = feat_in_weights,\n")
        f.write(f"    .nb_inputs = {feat_channels},\n")
        f.write(f"    .nb_neurons = {feat_channels},\n")
        f.write(f"    .activation = ACTIVATION_LINEAR,\n")
        f.write(f"}};\n\n")

        f.write(f"const Conv1DLayer feat_conv_layer = {{\n")
        f.write(f"    .bias = feat_conv_bias,\n")
        f.write(f"    .input_weights = feat_conv_weights,\n")
        f.write(f"    .nb_inputs = {feat_channels},\n")
        f.write(f"    .kernel_size = {kernel_size},\n")
        f.write(f"    .nb_neurons = {feat_channels * 2},\n")
        f.write(f"    .activation = ACTIVATION_LINEAR,\n")
        f.write(f"}};\n\n")

        f.write(f"const DenseLayer feat_embedding_layer = {{\n")
        f.write(f"    .bias = feat_embedding_bias,\n")
        f.write(f"    .input_weights = feat_embedding_weights,\n")
        f.write(f"    .nb_inputs = {feat_channels},\n")  # after GLU
        f.write(f"    .nb_neurons = {feat_embedding_size},\n")
        f.write(f"    .activation = ACTIVATION_LINEAR,\n")
        f.write(f"}};\n\n")

        f.write(f"const LayerNormLayer feat_layernorm_layer = {{\n")
        f.write(f"    .gamma = feat_layernorm_gamma,\n")
        f.write(f"    .beta = feat_layernorm_beta,\n")
        f.write(f"    .channels = {feat_embedding_size},\n")
        f.write(f"    .eps = 1e-5f,\n")
        f.write(f"}};\n\n")

        f.write(f"const EmbeddingLayer coarse_wav_embedding_layer = {{\n")
        f.write(f"    .embedding_weights = coarse_wav_embedding,\n")
        f.write(f"    .nb_inputs = {num_band * Qh},\n")
        f.write(f"    .dim = {wav_embedding_size},\n")
        f.write(f"}};\n\n")

        f.write(f"const EmbeddingLayer fine_wav_embedding_layer = {{\n")
        f.write(f"    .embedding_weights = fine_wav_embedding,\n")
        f.write(f"    .nb_inputs = {num_band * Qh},\n")
        f.write(f"    .dim = {wav_embedding_size},\n")
        f.write(f"}};\n\n")

        f.write(f"const EmbeddingLayer lpc_embedding_layer = {{\n")
        f.write(f"    .embedding_weights = lpc_embedding,\n")
        f.write(f"    .nb_inputs = {num_band * Qh},\n")
        f.write(f"    .dim = {Qh},\n")
        f.write(f"}};\n\n")

        f.write(f"const DenseLayer gru_a_dense_feat_layer = {{\n")
        f.write(f"    .bias = gru_a_dense_feat_bias,\n")
        f.write(f"    .input_weights = gru_a_dense_feat_weights,\n")
        f.write(f"    .nb_inputs = {feat_embedding_size},\n")
        f.write(f"    .nb_neurons = {3 * gru_a_hidden},\n")
        f.write(f"    .activation = ACTIVATION_LINEAR,\n")
        f.write(f"}};\n\n")

        f.write(f"const EmbeddingLayer gru_a_embed_coarse_layer = {{\n")
        f.write(f"    .embedding_weights = gru_a_embed_coarse,\n")
        f.write(f"    .nb_inputs = {num_band * Qh},\n")
        f.write(f"    .dim = {3 * gru_a_hidden},\n")
        f.write(f"}};\n\n")

        f.write(f"const EmbeddingLayer gru_a_embed_fine_layer = {{\n")
        f.write(f"    .embedding_weights = gru_a_embed_fine,\n")
        f.write(f"    .nb_inputs = {num_band * Qh},\n")
        f.write(f"    .dim = {3 * gru_a_hidden},\n")
        f.write(f"}};\n\n")

        f.write(f"const SparseGRULayer gru_a_sparse_layer = {{\n")
        f.write(f"    .bias = gru_a_sparse_bias,\n")
        f.write(f"    .diag_weights = gru_a_diag_weights,\n")
        f.write(f"    .recurrent_weights = gru_a_recurrent_weights,\n")
        f.write(f"    .idx = gru_a_idx,\n")
        f.write(f"    .nb_neurons = {gru_a_hidden},\n")
        f.write(f"    .activation = ACTIVATION_TANH,\n")
        f.write(f"    .reset_after = 1,\n")
        f.write(f"}};\n\n")

        f.write(f"const GRULayer gru_b_layer = {{\n")
        f.write(f"    .bias = gru_b_bias,\n")
        f.write(f"    .input_weights = NULL,  /* split into dense_feat + sparse_input */\n")
        f.write(f"    .recurrent_weights = gru_b_recurrent_weights,\n")
        f.write(f"    .nb_inputs = {gru_b_input},\n")
        f.write(f"    .nb_neurons = {gru_b_hidden},\n")
        f.write(f"    .activation = ACTIVATION_TANH,\n")
        f.write(f"    .reset_after = 1,\n")
        f.write(f"}};\n\n")

        f.write(f"const DenseLayer gru_b_dense_feat_layer = {{\n")
        f.write(f"    .bias = gru_b_dense_feat_bias,\n")
        f.write(f"    .input_weights = gru_b_dense_feat_weights,\n")
        f.write(f"    .nb_inputs = {feat_embedding_size},\n")
        f.write(f"    .nb_neurons = {3 * gru_b_hidden},\n")
        f.write(f"    .activation = ACTIVATION_LINEAR,\n")
        f.write(f"}};\n\n")

        f.write(f"const SparseInputGRULayer gru_b_sparse_input_layer = {{\n")
        f.write(f"    .sparse_input_weights = gru_b_sparse_input_weights,\n")
        f.write(f"    .sparse_input_idx = gru_b_sparse_input_idx,\n")
        f.write(f"    .nb_sparse_input_cols = {gru_a_hidden},\n")
        f.write(f"    .nb_neurons = {gru_b_hidden},\n")
        f.write(f"    .activation = ACTIVATION_TANH,\n")
        f.write(f"    .reset_after = 1,\n")
        f.write(f"}};\n\n")

        f.write(f"const GRULayer fine_gru_c_layer = {{\n")
        f.write(f"    .bias = gru_c_bias,\n")
        f.write(f"    .input_weights = NULL,  /* split into dense_feat + embed_coarse + dense_gru_b */\n")
        f.write(f"    .recurrent_weights = gru_c_recurrent_weights,\n")
        f.write(f"    .nb_inputs = {gru_c_input},\n")
        f.write(f"    .nb_neurons = {gru_c_hidden},\n")
        f.write(f"    .activation = ACTIVATION_TANH,\n")
        f.write(f"    .reset_after = 1,\n")
        f.write(f"}};\n\n")

        f.write(f"const DenseLayer gru_c_dense_feat_layer = {{\n")
        f.write(f"    .bias = gru_c_dense_feat_bias,\n")
        f.write(f"    .input_weights = gru_c_dense_feat_weights,\n")
        f.write(f"    .nb_inputs = {feat_embedding_size},\n")
        f.write(f"    .nb_neurons = {3 * gru_c_hidden},\n")
        f.write(f"    .activation = ACTIVATION_LINEAR,\n")
        f.write(f"}};\n\n")

        f.write(f"const EmbeddingLayer gru_c_embed_coarse_layer = {{\n")
        f.write(f"    .embedding_weights = gru_c_embed_coarse,\n")
        f.write(f"    .nb_inputs = {num_band * Qh},\n")
        f.write(f"    .dim = {3 * gru_c_hidden},\n")
        f.write(f"}};\n\n")

        f.write(f"const DenseLayer gru_c_dense_gru_b_layer = {{\n")
        f.write(f"    .bias = NULL,\n")  # bias already in gru_c_dense_feat_bias
        f.write(f"    .input_weights = gru_c_dense_gru_b_weights,\n")
        f.write(f"    .nb_inputs = {gru_b_hidden},\n")
        f.write(f"    .nb_neurons = {3 * gru_c_hidden},\n")
        f.write(f"    .activation = ACTIVATION_LINEAR,\n")
        f.write(f"}};\n\n")

        coarse_fc1_out = Qh * num_band
        f.write(f"const DenseLayer coarse_dualinear_fc1_layer = {{\n")
        f.write(f"    .bias = coarse_fc1_bias,\n")
        f.write(f"    .input_weights = coarse_fc1_weights,\n")
        f.write(f"    .nb_inputs = {gru_b_hidden},\n")
        f.write(f"    .nb_neurons = {coarse_fc1_out},\n")
        f.write(f"    .activation = ACTIVATION_RELU,\n")
        f.write(f"}};\n\n")

        f.write(f"const DenseLayer coarse_dualinear_fc2_layer = {{\n")
        f.write(f"    .bias = coarse_fc2_bias,\n")
        f.write(f"    .input_weights = coarse_fc2_weights,\n")
        f.write(f"    .nb_inputs = {Qh},\n")
        f.write(f"    .nb_neurons = {Qh},\n")
        f.write(f"    .activation = ACTIVATION_LINEAR,\n")
        f.write(f"}};\n\n")

        fine_fc1_out = (Qh * 2 + num_lpc * 2) * num_band
        f.write(f"const DenseLayer fine_dualfc_fc1_layer = {{\n")
        f.write(f"    .bias = fine_fc1_bias,\n")
        f.write(f"    .input_weights = fine_fc1_weights,\n")
        f.write(f"    .nb_inputs = {gru_c_hidden},\n")
        f.write(f"    .nb_neurons = {fine_fc1_out},\n")
        f.write(f"    .activation = ACTIVATION_RELU,\n")
        f.write(f"}};\n\n")

        fine_fc2_out = Qh * 2 + num_lpc * 2
        f.write(f"const DenseLayer fine_dualfc_fc2_layer = {{\n")
        f.write(f"    .bias = fine_fc2_bias,\n")
        f.write(f"    .input_weights = fine_fc2_weights,\n")
        f.write(f"    .nb_inputs = {fine_fc2_out},\n")
        f.write(f"    .nb_neurons = {fine_fc2_out},\n")
        f.write(f"    .activation = ACTIVATION_LINEAR,\n")
        f.write(f"}};\n\n")

    print(f"Done! Files written to {output_dir}")
    print(f"  model_config.h")
    print(f"  nnet_data.c")

if __name__ == "__main__":
    main()
