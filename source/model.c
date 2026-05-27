/* MWDLP C streaming inference implementation
 *
 * Matches Python MWDLP.infer() logic:
 *   1. Auxiliary network: mel → feat_in → feat_conv(GLU) → feat_embed → LayerNorm → repeat
 *   2. Autoregressive loop per sample: GRU A → GRU B → Coarse DuaLinear → GRU C → Fine DualFC(LPC)
 *   3. PQMF synthesis + de-emphasis per frame
 *
 * Streaming: one mel frame in, REPEAT_FACTOR*NUM_BAND audio samples out (after warm-up).
 */

#include "arch.h"
#include "model.h"
#include "mwdlp.h"
#include "git_version.h"
#include "nnet.h"
#include "nnet_data.h"
#include <math.h>
#include <stdio.h>

#ifdef __AVX__
#include "vec_avx.h"
#elif __ARM_NEON
#include "vec_neon.h"
#else
#include "vec_scalar.h"
#endif

#include <stdlib.h>


/* ===== Helpers ===== */

static float* alloc_buf(int size) {
    float* p = (float*)ALIGNED_ALLOC(PAD16(size) * sizeof(float));
    if (p) RNN_CLEAR(p, PAD16(size));
    return p;
}

static int* alloc_buf_int(int size) {
    int* p = (int*)ALIGNED_ALLOC(PAD16(size) * sizeof(int));
    if (p) RNN_CLEAR(p, PAD16(size));
    return p;
}

/* ===== Auxiliary network: compute feat_embed from feat_in ring buffer =====
 *
 * Assembles a KERNEL_SIZE-frame window from the ring buffer (chronological order),
 * applies non-causal Conv1D, GLU with residual, linear projection + LayerNorm.
 */
static void compute_feat_embed(
    const float *feat_in_ring,
    int ring_pos,
    float *feat_embed_out)
{
    ALIGN64 float conv_input[FEAT_CONV_KERNEL_SIZE * PAD16(FEAT_CHANNELS)];
    ALIGN64 float feat_conv_out[PAD16(FEAT_CONV_OUT_SIZE)];
    ALIGN64 float fa[PAD16(FEAT_CHANNELS)];
    ALIGN64 float fb[PAD16(FEAT_CHANNELS)];
    ALIGN64 float glu_out[PAD16(FEAT_CHANNELS)];
    ALIGN64 float embed_out[PAD16(FEAT_EMBEDDING_SIZE)];

    /* Assemble KERNEL_SIZE-frame conv input from ring (chronological) */
    for (int i = 0; i < FEAT_CONV_KERNEL_SIZE; i++) {
        RNN_COPY(&conv_input[i * FEAT_CHANNELS],
                 &feat_in_ring[((ring_pos + i) % FEAT_CONV_KERNEL_SIZE) * FEAT_CHANNELS],
                 FEAT_CHANNELS);
    }

    /* Conv1D (non-causal) */
    compute_conv1d_direct(&feat_conv_layer, feat_conv_out, conv_input);

    /* Split: fa (first half), fb (second half) */
    RNN_COPY(fa, feat_conv_out, FEAT_CHANNELS);
    RNN_COPY(fb, feat_conv_out + FEAT_CHANNELS, FEAT_CHANNELS);

    /* Residual: fa += feat_in at center of window (offset FEAT_INSPECTIVE_PREV) */
    {
        const float *center = &feat_in_ring[((ring_pos + FEAT_INSPECTIVE_PREV) % FEAT_CONV_KERNEL_SIZE) * FEAT_CHANNELS];
        vec_accum(center, fa, FEAT_CHANNELS);
    }

    /* GLU: glu = fa * sigmoid(fb) */
    vec_sigmoid_inplace(fb, FEAT_CHANNELS);
    vec_mul(fa, fb, glu_out, FEAT_CHANNELS);

    /* feat_embedding: linear projection */
    compute_dense(&feat_embedding_layer, embed_out, glu_out);

    /* LayerNorm */
    compute_layernorm(&feat_layernorm_layer, feat_embed_out, embed_out);
}

/* ===== Streaming PQMF synthesis for one frame (1-frame look-ahead) =====
 *
 * Matches batch PQMF exactly by introducing 1-frame delay:
 * - Frame N is computed but not emitted immediately
 * - When frame N+1 arrives, frame N's tail (last half_pad output samples)
 *   is recomputed using N+1's upsampled data as right context
 * - Then frame N's complete output is emitted
 *
 * This is equivalent to overlap-save: the "save" portion is the previous
 * frame's up_buf, and the "overlap" portion is recalculated with real data
 * from the current frame instead of zero-padding.
 *
 * x_mb_frame: (REPEAT_FACTOR * NUM_BAND,) sample-major layout
 * output: (REPEAT_FACTOR * NUM_BAND,) audio output
 *
 * Returns: number of audio samples written (0 for first frame, up_len otherwise)
 */
static int pqmf_synthesis_frame(
    MWDLPContext *ctx,
    const float *x_mb_frame,
    float *output)
{
    int M = PQMF_SUBBANDS;
    int half_pad = PQMF_TAPS / 2;
    int filter_len = PQMF_FILTER_LEN;
    int BP = PQMF_BANDS_PAD;
    int frame_samples = REPEAT_FACTOR;
    int up_len = frame_samples * M;
    int total_up = half_pad + up_len + half_pad;

    float *up_buf = ctx->pqmf_up_buf;
    RNN_CLEAR(up_buf, total_up * BP);

    /* Copy history from previous frame */
    RNN_COPY(up_buf, ctx->pqmf_up_hist, half_pad * BP);

    /* Upsample current frame: insert M-1 zeros, multiply by M */
    for (int s = 0; s < frame_samples; s++) {
        for (int b = 0; b < M; b++) {
            up_buf[(half_pad + s * M) * BP + b] = x_mb_frame[s * NUM_BAND + b] * (float)M;
        }
    }

    /* Save tail for next frame */
    RNN_COPY(ctx->pqmf_up_hist, up_buf + (half_pad + up_len - half_pad) * BP, half_pad * BP);

    /* Convolve with synthesis filter → current frame's PQMF raw output
     * SIMD-optimized: inner band loop (BP=8) maps to AVX _mm256_fmadd_ps */
    ALIGN64 float cur_out[PAD16(REPEAT_FACTOR * PQMF_SUBBANDS)];
    for (int i = 0; i < up_len; i++) {
        cur_out[i] = vec_dot(&pqmf_synthesis_filter[0], &up_buf[i * BP], BP);
        for (int k = 1; k < filter_len; k++) {
            cur_out[i] += vec_dot(&pqmf_synthesis_filter[k * BP], &up_buf[(i + k) * BP], BP);
        }
    }

    int out_samples = 0;

    if (ctx->pqmf_has_prev) {
        /* Recompute previous frame's tail (last half_pad output samples) using
         * current frame's upsampled data as the right context.
         *
         * In the previous frame's coordinate system, the upsampled buffer was:
         *   [0, half_pad) = history
         *   [half_pad, half_pad+up_len) = frame data
         *   [half_pad+up_len, total_up) = zero padding
         *
         * For output index i in [up_len-half_pad, up_len-1], the convolution
         * accesses up_buf[i+k] for k in [0, filter_len).
         * When i+k >= half_pad+up_len, we need the next frame's data.
         *
         * The next frame's data (current frame) provides these values:
         *   current up_buf[0 .. half_pad-1] = history = prev tail (already correct)
         *   current up_buf[half_pad .. half_pad+X] = current frame's first data
         *
         * We saved the previous frame's ENTIRE up_buf in pqmf_prev_up_tail.
         * We build a combined buffer for the recomputation region.
         */
        float *prev_ub = ctx->pqmf_prev_up_tail;

        /* Recompute tail: for each output index i = up_len - half_pad + j
         *
         * The up_buf layout matches the BATCH upsampled buffer for the
         * current frame's range. But in batch mode, positions beyond
         * up_len belong to the next frame's data, not zero-padding.
         *
         * Mapping from batch upsampled position to streaming buffers:
         *   pos < up_len: prev frame's up_buf[pos] (frame 0 data)
         *   pos >= up_len: current frame's up_buf[pos - up_len]
         *     (pos - up_len maps: batch[up_len] → stream[0]=history,
         *      batch[up_len+half_pad] → stream[half_pad]=frame1 data start)
         */
        for (int j = 0; j < half_pad; j++) {
            int i = up_len - half_pad + j;
            /* Build combined upsampled buffer for this output position:
             * For each filter tap k, position pos = i + k in batch coordinates.
             * pos < up_len: from prev frame (prev_ub[pos*BP..])
             * pos >= up_len: from current frame (up_buf[(pos-up_len)*BP..])
             * Since pos increases monotonically with k, find the transition point
             * and use vec_dot on each contiguous segment. */
            float sum = 0.0f;
            for (int k = 0; k < filter_len; k++) {
                int pos = i + k;
                const float *src = (pos < up_len) ? &prev_ub[pos * BP] : &up_buf[(pos - up_len) * BP];
                sum += vec_dot(&pqmf_synthesis_filter[k * BP], src, BP);
            }
            ctx->pqmf_prev_out[i] = sum;
        }

        /* Emit previous frame's complete output */
        RNN_COPY(output, ctx->pqmf_prev_out, up_len);
        out_samples = up_len;
    }

    /* Buffer current frame's output and up_buf for next call */
    RNN_COPY(ctx->pqmf_prev_out, cur_out, up_len);
    RNN_COPY(ctx->pqmf_prev_up_tail, up_buf, total_up * BP);
    ctx->pqmf_has_prev = 1;

    return out_samples;
}

/* ===== Flush PQMF: emit last buffered frame (with zero right context) =====
 *
 * When no more frames are coming, the last buffered frame's tail was computed
 * with zero padding — which is exactly correct (matches batch mode's tail).
 * So we just emit the buffered output as-is.
 *
 * Returns: number of audio samples written (up_len or 0)
 */
static int pqmf_flush_output(MWDLPContext *ctx, float *output)
{
    if (!ctx->pqmf_has_prev) return 0;

    int up_len = REPEAT_FACTOR * PQMF_SUBBANDS;
    RNN_COPY(output, ctx->pqmf_prev_out, up_len);
    ctx->pqmf_has_prev = 0;

    return up_len;
}

/* ===== Streaming de-emphasis for one frame =====
 *
 * De-emphasis: y[n] = x[n-1] + alpha * y[n-1]
 * Uses deemph_state (last y) and deemph_last_x (last raw x) for continuity.
 */
static void apply_deemphasis_frame(
    MWDLPContext *ctx,
    float *data,
    int N)
{
    float y_prev = ctx->deemph_state;
    float x_prev = ctx->deemph_last_x;

    for (int i = 0; i < N; i++) {
        float y = x_prev + PREEMPH * y_prev;
        x_prev = data[i];
        data[i] = y;
        y_prev = y;
    }

    ctx->deemph_state = y_prev;
    ctx->deemph_last_x = x_prev;
}

/* ===== Process one autoregressive sample step =====
 *
 * GRU A → GRU B → Coarse DuaLinear → GRU C → Fine DualFC(LPC)
 * for one time step across all NUM_BAND subbands.
 */
static void process_one_sample(
    MWDLPContext *ctx,
    int sampling_method,
    int *x_mb_int_out)  /* output: (NUM_BAND,) mu-law integers = x_c * QH + x_f */
{
    int b, k;

    /* === GRU A: feat_embed + coarse_prev_embed + fine_prev_embed → ha === */
    {
        ALIGN64 float gru_a_input[3 * PAD16(GRU_A_HIDDEN_SIZE)];
        RNN_COPY(gru_a_input, ctx->gru_a_feat_proj, 3 * GRU_A_HIDDEN_SIZE);

        for (b = 0; b < NUM_BAND; b++) {
            accum_embedding(&gru_a_embed_coarse_layer, gru_a_input,
                            ctx->x_c_prev[b] + b * QH);
        }
        for (b = 0; b < NUM_BAND; b++) {
            accum_embedding(&gru_a_embed_fine_layer, gru_a_input,
                            ctx->x_f_prev[b] + b * QH);
        }

        compute_sparse_gru(&gru_a_sparse_layer, ctx->gru_a_state, gru_a_input);
    }

    /* === GRU B: feat_embed + sparse_ha → hb === */
    {
        ALIGN64 float gru_b_zrh[3 * PAD16(GRU_B_HIDDEN_SIZE)];
        int nb_8row_blocks = 3 * GRU_B_HIDDEN_SIZE / 8;
        int nb_4col_blocks = GRU_A_HIDDEN_SIZE / 4;

        RNN_COPY(gru_b_zrh, ctx->gru_b_feat_proj, 3 * GRU_B_HIDDEN_SIZE);
        sparse_sgemv_accum8x4(gru_b_zrh,
            gru_b_sparse_input_layer.sparse_input_weights,
            gru_b_sparse_input_layer.sparse_input_idx,
            nb_8row_blocks, nb_4col_blocks, ctx->gru_a_state);
        compute_gru_recurrent(&gru_b_layer, ctx->gru_b_state, gru_b_zrh);
    }

    /* === Coarse DuaLinear: hb → logits_coarse → x_c_cur === */
    ALIGN64 float coarse_fc1_out[PAD16(COARSE_DUAL_FC1_OUT)];
    compute_dense(&coarse_dualinear_fc1_layer, coarse_fc1_out, ctx->gru_b_state);
    vec_relu_inplace(coarse_fc1_out, COARSE_DUAL_FC1_OUT);

    int x_c_cur[NUM_BAND];
    for (b = 0; b < NUM_BAND; b++) {
        ALIGN64 float band_out[PAD16(QH)];
        compute_dense(&coarse_dualinear_fc2_layer, band_out, &coarse_fc1_out[b * QH]);

        if (sampling_method == 1) {
            x_c_cur[b] = argmax_sampling(band_out, QH);
        } else if (sampling_method == 2) {
            x_c_cur[b] = gumbel_sampling(band_out, QH);
        } else {
            x_c_cur[b] = softmax_sampling(band_out, QH, 0.7f, 0.002f);
        }
    }

    /* Store coarse embedding and update prev */
    for (b = 0; b < NUM_BAND; b++) {
        compute_embedding(&coarse_wav_embedding_layer,
                          &ctx->coarse_embed[b * WAV_EMBEDDING_SIZE],
                          x_c_cur[b] + b * QH);
        ctx->x_c_prev[b] = x_c_cur[b];
    }

    /* === GRU C: feat_embed + coarse_cur_embed + hb → hc === */
    {
        ALIGN64 float gru_c_zrh[3 * PAD16(GRU_C_HIDDEN_SIZE)];
        RNN_COPY(gru_c_zrh, ctx->gru_c_feat_proj, 3 * GRU_C_HIDDEN_SIZE);

        for (b = 0; b < NUM_BAND; b++) {
            accum_embedding(&gru_c_embed_coarse_layer, gru_c_zrh,
                            x_c_cur[b] + b * QH);
        }

        sgemv_accum16(gru_c_zrh,
            gru_c_dense_gru_b_layer.input_weights,
            3 * GRU_C_HIDDEN_SIZE, GRU_B_HIDDEN_SIZE,
            3 * GRU_C_HIDDEN_SIZE, ctx->gru_b_state);

        compute_gru_recurrent(&fine_gru_c_layer, ctx->gru_c_state, gru_c_zrh);
    }

    /* === Fine DualFC: hc → logits_fine + LPC delta → x_f_cur === */
    ALIGN64 float fine_fc1_out[PAD16(FINE_FC1_OUT)];
    compute_dense(&fine_dualfc_fc1_layer, fine_fc1_out, ctx->gru_c_state);
    vec_relu_inplace(fine_fc1_out, FINE_FC1_OUT);

    int x_f_cur[NUM_BAND];
    for (b = 0; b < NUM_BAND; b++) {
        ALIGN64 float fc2_out[PAD16(FINE_FC2_OUT)];
        ALIGN64 float logits_fine[PAD16(QH)];
        ALIGN64 float lpc_fine[PAD16(NUM_LPC)];
        ALIGN64 float logits_delta[PAD16(QH)];

        compute_dense(&fine_dualfc_fc2_layer, fc2_out,
                      &fine_fc1_out[b * (QH * 2 + NUM_LPC * 2)]);

        /* logits = sum(tanh(x0) * factor) over 2 halves */
        {
            ALIGN64 float tanh_x0[PAD16(QH * 2)];
            vec_tanh(tanh_x0, fc2_out, QH * 2);
            vec_mul(tanh_x0, fine_dualfc_factor, logits_fine, QH);
            /* Add second half: logits_fine += tanh_x0[QH:] * factor[QH:] */
            vec_mul_accum(&tanh_x0[QH], &fine_dualfc_factor[QH], logits_fine, QH);
        }

        /* lpc = tanh(x1) * exp(x2) */
        {
            ALIGN64 float tanh_x1[PAD16(NUM_LPC)];
            ALIGN64 float exp_x2[PAD16(NUM_LPC)];
            vec_tanh(tanh_x1, &fc2_out[QH * 2], NUM_LPC);
            vec_exp(exp_x2, &fc2_out[QH * 2 + NUM_LPC], NUM_LPC);
            vec_mul(tanh_x1, exp_x2, lpc_fine, NUM_LPC);
        }

        /* LPC delta: sum_k(lpc_embed(x_f_lpc[k]) * lpc_fine[k]) */
        RNN_CLEAR(logits_delta, QH);
        {
            ALIGN64 float lpc_embed_out[PAD16(QH)];
            for (k = 0; k < NUM_LPC; k++) {
                int lpc_idx = ctx->x_f_lpc[b * NUM_LPC + k] + b * QH;
                compute_embedding(&lpc_embedding_layer, lpc_embed_out, lpc_idx);
                vec_scaled_acc(lpc_embed_out, lpc_fine[k], logits_delta, QH);
            }
        }

        vec_accum(logits_delta, logits_fine, QH);

        /* Sample fine */
        if (sampling_method == 1) {
            x_f_cur[b] = argmax_sampling(logits_fine, QH);
        } else if (sampling_method == 3) {
            x_f_cur[b] = softmax_sampling(logits_fine, QH, 0.7f, 0.002f);
        } else {
            x_f_cur[b] = gumbel_sampling(logits_fine, QH);
        }

        ctx->x_f_prev[b] = x_f_cur[b];

        /* Shift LPC history */
        for (k = 0; k < NUM_LPC - 1; k++) {
            ctx->x_f_lpc[b * NUM_LPC + k] = ctx->x_f_lpc[b * NUM_LPC + k + 1];
        }
        ctx->x_f_lpc[b * NUM_LPC + NUM_LPC - 1] = x_f_cur[b];
    }

    /* Mu-law combine: x_mb = x_c_cur * QH + x_f_cur (returned as int, decoded later in batch) */
    for (b = 0; b < NUM_BAND; b++) {
        x_mb_int_out[b] = x_c_cur[b] * QH + x_f_cur[b];
    }
}

/* ===== Internal: process one mel frame through auxiliary network + AR loop =====
 *
 * Returns number of output audio samples written to `output`.
 * Returns 0 for the first real frame (warm-up for non-causal conv).
 */
static int process_frame_internal(
    MWDLPContext* ctx,
    const float* mel_frame,  /* normalized mel frame (FEAT_CHANNELS,) after clamp+gain+bias */
    float* output,
    int sampling_method)
{
    /* Step 1: feat_in = linear(mel_frame) */
    ALIGN64 float feat_in_out[PAD16(FEAT_CHANNELS)];
    compute_dense(&feat_in_layer, feat_in_out, mel_frame);

    /* Store feat_in in ring buffer */
    RNN_COPY(&ctx->feat_in_ring[ctx->feat_in_ring_pos * FEAT_CHANNELS],
             feat_in_out, FEAT_CHANNELS);
    ctx->feat_in_ring_pos = (ctx->feat_in_ring_pos + 1) % FEAT_CONV_KERNEL_SIZE;
    ctx->feat_in_ring_count++;

    /* Step 2: Need FEAT_CONV_KERNEL_SIZE frames for non-causal conv.
     * First FEAT_INSPECTIVE_PREV frames are warm-up (no output).
     * After that, each new frame completes a window and produces output. */
    if (ctx->feat_in_ring_count < FEAT_CONV_KERNEL_SIZE) {
        return 0;  /* warm-up: not enough context yet */
    }

    /* Step 3: Compute feat_embed from the complete window */
    /* The window starts at ring_pos (oldest frame in the window) */
    int window_start = ctx->feat_in_ring_pos;  /* oldest frame */
    compute_feat_embed(ctx->feat_in_ring, window_start, ctx->feat_embed_cur);

    /* Step 4: Pre-compute GRU input projections from feat_embed */
    compute_dense(&gru_a_dense_feat_layer, ctx->gru_a_feat_proj, ctx->feat_embed_cur);
    compute_dense(&gru_b_dense_feat_layer, ctx->gru_b_feat_proj, ctx->feat_embed_cur);
    compute_dense(&gru_c_dense_feat_layer, ctx->gru_c_feat_proj, ctx->feat_embed_cur);

    /* Step 5: Autoregressive loop for REPEAT_FACTOR samples
     * Collect mu-law integers, batch-decode to float before PQMF. */
    int x_mb_int_all[REPEAT_FACTOR * NUM_BAND];
    int s;
    for (s = 0; s < REPEAT_FACTOR; s++) {
        process_one_sample(ctx, sampling_method, &x_mb_int_all[s * NUM_BAND]);
    }

    /* Batch mu-law decode all samples at once (better SIMD utilization) */
    vec_decode_mulaw(ctx->x_mb_frame, x_mb_int_all, REPEAT_FACTOR * NUM_BAND, Q);

    /* Step 6: Streaming PQMF synthesis (1-frame look-ahead) + de-emphasis */
    int pqmf_samples = pqmf_synthesis_frame(ctx, ctx->x_mb_frame, output);

    if (pqmf_samples > 0) {
        apply_deemphasis_frame(ctx, output, pqmf_samples);
    }

    return pqmf_samples;
}

/* ===== Create / Free ===== */

MWDLPContext* mwdlp_create(void) {
    MWDLPContext* ctx = (MWDLPContext*)ALIGNED_ALLOC(sizeof(MWDLPContext));
    if (!ctx) return NULL;
    memset(ctx, 0, sizeof(MWDLPContext));

    /* GRU states */
    ctx->gru_a_state = alloc_buf(GRU_A_HIDDEN_SIZE);
    ctx->gru_b_state = alloc_buf(GRU_B_HIDDEN_SIZE);
    ctx->gru_c_state = alloc_buf(GRU_C_HIDDEN_SIZE);

    /* Embedding buffers */
    ctx->coarse_embed = alloc_buf(NUM_BAND * WAV_EMBEDDING_SIZE);
    ctx->x_c_prev = alloc_buf_int(NUM_BAND);
    ctx->x_f_prev = alloc_buf_int(NUM_BAND);

    /* LPC history */
    ctx->x_f_lpc = alloc_buf_int(NUM_BAND * NUM_LPC);

    /* PQMF synthesis filter */
    ctx->synthesis_filter = alloc_buf(PQMF_FILTER_LEN * PQMF_BANDS_PAD);

    /* PQMF state */
    ctx->pqmf_up_hist = alloc_buf((PQMF_TAPS / 2) * PQMF_BANDS_PAD);
    ctx->pqmf_up_buf = alloc_buf((PQMF_TAPS / 2 + REPEAT_FACTOR * PQMF_SUBBANDS + PQMF_TAPS / 2) * PQMF_BANDS_PAD);

    /* Auxiliary network ring buffers */
    ctx->feat_in_ring = alloc_buf(FEAT_CONV_KERNEL_SIZE * FEAT_CHANNELS);
    ctx->mel_ring = alloc_buf(FEAT_CONV_KERNEL_SIZE * FEAT_CHANNELS);

    /* feat_embed */
    ctx->feat_embed_cur = alloc_buf(FEAT_EMBEDDING_SIZE);

    /* GRU projections */
    ctx->gru_a_feat_proj = alloc_buf(3 * GRU_A_HIDDEN_SIZE);
    ctx->gru_b_feat_proj = alloc_buf(3 * GRU_B_HIDDEN_SIZE);
    ctx->gru_c_feat_proj = alloc_buf(3 * GRU_C_HIDDEN_SIZE);

    /* Subband output */
    ctx->x_mb_frame = alloc_buf(NUM_BAND * REPEAT_FACTOR);

    /* PQMF look-ahead buffers */
    ctx->pqmf_prev_out = alloc_buf(REPEAT_FACTOR * PQMF_SUBBANDS);
    {
        int total_up = (PQMF_TAPS / 2) + REPEAT_FACTOR * PQMF_SUBBANDS + (PQMF_TAPS / 2);
        ctx->pqmf_prev_up_tail = alloc_buf(total_up * PQMF_BANDS_PAD);
    }
    ctx->pqmf_has_prev = 0;

    if (!ctx->gru_a_state || !ctx->gru_b_state || !ctx->gru_c_state ||
        !ctx->coarse_embed || !ctx->x_c_prev || !ctx->x_f_prev ||
        !ctx->x_f_lpc || !ctx->synthesis_filter ||
        !ctx->pqmf_up_hist || !ctx->pqmf_up_buf ||
        !ctx->feat_in_ring || !ctx->mel_ring ||
        !ctx->feat_embed_cur ||
        !ctx->gru_a_feat_proj || !ctx->gru_b_feat_proj || !ctx->gru_c_feat_proj ||
        !ctx->x_mb_frame || !ctx->pqmf_prev_out || !ctx->pqmf_prev_up_tail) {
        mwdlp_free(ctx);
        return NULL;
    }

    /* Copy PQMF synthesis filter from nnet_data */
    RNN_COPY(ctx->synthesis_filter, pqmf_synthesis_filter, PQMF_FILTER_LEN * PQMF_BANDS_PAD);

    return ctx;
}

void mwdlp_free(MWDLPContext* ctx) {
    if (!ctx) return;
    ALIGNED_FREE(ctx->gru_a_state);
    ALIGNED_FREE(ctx->gru_b_state);
    ALIGNED_FREE(ctx->gru_c_state);
    ALIGNED_FREE(ctx->coarse_embed);
    ALIGNED_FREE(ctx->x_c_prev);
    ALIGNED_FREE(ctx->x_f_prev);
    ALIGNED_FREE(ctx->x_f_lpc);
    ALIGNED_FREE(ctx->synthesis_filter);
    ALIGNED_FREE(ctx->pqmf_up_hist);
    ALIGNED_FREE(ctx->pqmf_up_buf);
    ALIGNED_FREE(ctx->feat_in_ring);
    ALIGNED_FREE(ctx->mel_ring);
    ALIGNED_FREE(ctx->feat_embed_cur);
    ALIGNED_FREE(ctx->gru_a_feat_proj);
    ALIGNED_FREE(ctx->gru_b_feat_proj);
    ALIGNED_FREE(ctx->gru_c_feat_proj);
    ALIGNED_FREE(ctx->x_mb_frame);
    ALIGNED_FREE(ctx->pqmf_prev_out);
    ALIGNED_FREE(ctx->pqmf_prev_up_tail);
    ALIGNED_FREE(ctx);
}

const char* mwdlp_full_version(void) {
    static char full_version[256];
    if (full_version[0] == '\0') {
        snprintf(full_version, sizeof(full_version),
                 "%s (%s, %s, %s)",
                 MWDLP_VERSION,
                 MWDLP_GIT_COMMIT,
                 MWDLP_GIT_BRANCH,
                 MWDLP_GIT_DATE);
    }
    return full_version;
}

/* ===== Reset context for new utterance =====
 *
 * Pre-fills feat_in ring buffer with FEAT_INSPECTIVE_PREV replicate frames
 * using init_frame as the left padding (matching Python's replicate padding).
 */
void mwdlp_reset(MWDLPContext* ctx, const float* init_frame) {
    if (!ctx) return;

    /* Clear all state */
    RNN_CLEAR(ctx->gru_a_state, GRU_A_HIDDEN_SIZE);
    RNN_CLEAR(ctx->gru_b_state, GRU_B_HIDDEN_SIZE);
    RNN_CLEAR(ctx->gru_c_state, GRU_C_HIDDEN_SIZE);

    /* Initialize pad values for mu-law zero */
    int x_zero = MU_LAW_ZERO;
    int pad_coarse = x_zero / QH;
    int pad_fine = x_zero % QH;

    for (int b = 0; b < NUM_BAND; b++) {
        ctx->x_c_prev[b] = pad_coarse;
        ctx->x_f_prev[b] = pad_fine;
    }

    /* Initialize coarse embedding for GRU C */
    for (int b = 0; b < NUM_BAND; b++) {
        compute_embedding(&coarse_wav_embedding_layer,
                          &ctx->coarse_embed[b * WAV_EMBEDDING_SIZE],
                          pad_coarse + b * QH);
    }

    /* Initialize LPC history to pad_fine */
    for (int b = 0; b < NUM_BAND; b++) {
        for (int k = 0; k < NUM_LPC; k++) {
            ctx->x_f_lpc[b * NUM_LPC + k] = pad_fine;
        }
    }

    ctx->deemph_state = 0.0f;
    ctx->deemph_last_x = 0.0f;
    ctx->pqmf_has_prev = 0;

    /* Reset streaming state */
    ctx->feat_in_ring_pos = 0;
    ctx->feat_in_ring_count = 0;
    ctx->mel_ring_pos = 0;
    ctx->mel_ring_count = 0;
    ctx->feat_embed_repeat_idx = 0;
    ctx->streaming_initialized = 0;
    RNN_CLEAR(ctx->feat_in_ring, FEAT_CONV_KERNEL_SIZE * FEAT_CHANNELS);
    RNN_CLEAR(ctx->mel_ring, FEAT_CONV_KERNEL_SIZE * FEAT_CHANNELS);
    RNN_CLEAR(ctx->feat_embed_cur, FEAT_EMBEDDING_SIZE);
    RNN_CLEAR(ctx->pqmf_up_hist, (PQMF_TAPS / 2) * PQMF_BANDS_PAD);

    /* Pre-fill feat_in_ring with FEAT_INSPECTIVE_PREV replicate padding frames.
     * This matches Python's: feat_pad = F.pad(feat, (0,0, PRE, POST), mode='replicate') */
    {
        ALIGN64 float pad_frame[PAD16(FEAT_CHANNELS)];
        ALIGN64 float mel_aligned[PAD16(FEAT_CHANNELS)];

        if (init_frame) {
            RNN_COPY(mel_aligned, init_frame, FEAT_CHANNELS);
            vec_clamp_inplace(mel_aligned, -10.0f, 10.0f, FEAT_CHANNELS);
            vec_affine(mel_aligned, 1.0f, mel_gain, mel_bias, pad_frame, FEAT_CHANNELS);
        } else {
            /* pad_frame = mel_bias (0 * mel_gain + mel_bias) */
            for (int i = 0; i < FEAT_CHANNELS; i++) {
                pad_frame[i] = mel_bias[i];
            }
        }

        for (int i = 0; i < FEAT_INSPECTIVE_PREV; i++) {
            ALIGN64 float feat_in_out[PAD16(FEAT_CHANNELS)];
            compute_dense(&feat_in_layer, feat_in_out, pad_frame);
            RNN_COPY(&ctx->feat_in_ring[ctx->feat_in_ring_pos * FEAT_CHANNELS],
                     feat_in_out, FEAT_CHANNELS);
            ctx->feat_in_ring_pos = (ctx->feat_in_ring_pos + 1) % FEAT_CONV_KERNEL_SIZE;
            ctx->feat_in_ring_count++;
        }
    }
}

/* ===== Streaming synthesis: process one mel frame ===== */

MWDLP_API int mwdlp_synthesize_frame(MWDLPContext* ctx,
                                      const float* mel_frame,
                                      float* output,
                                      int sampling_method)
{
    if (!ctx || !mel_frame) return -1;

    /* Clamp and normalize mel: matches Python infer() */
    ALIGN64 float mel_aligned[PAD16(FEAT_CHANNELS)];
    RNN_COPY(mel_aligned, mel_frame, FEAT_CHANNELS);
    vec_clamp_inplace(mel_aligned, -10.0f, 10.0f, FEAT_CHANNELS);

    ALIGN64 float norm_frame[PAD16(FEAT_CHANNELS)];
    vec_affine(mel_aligned, 1.0f, mel_gain, mel_bias, norm_frame, FEAT_CHANNELS);

    return process_frame_internal(ctx, norm_frame, output, sampling_method);
}

/* ===== Flush: process remaining frames with replicate padding ===== */

MWDLP_API int mwdlp_flush(MWDLPContext* ctx,
                           float* output,
                           int sampling_method)
{
    if (!ctx) return -1;

    int total_audio = 0;

    /* Pad FEAT_INSPECTIVE_FUTURE frames using the last feat_in (replicate) */
    ALIGN64 float last_feat_in[PAD16(FEAT_CHANNELS)];
    int last_pos = (ctx->feat_in_ring_pos + FEAT_CONV_KERNEL_SIZE - 1) % FEAT_CONV_KERNEL_SIZE;
    RNN_COPY(last_feat_in, &ctx->feat_in_ring[last_pos * FEAT_CHANNELS], FEAT_CHANNELS);

    for (int f = 0; f < FEAT_INSPECTIVE_FUTURE; f++) {
        /* Use last feat_in as replicate padding */
        RNN_COPY(&ctx->feat_in_ring[ctx->feat_in_ring_pos * FEAT_CHANNELS],
                 last_feat_in, FEAT_CHANNELS);
        ctx->feat_in_ring_pos = (ctx->feat_in_ring_pos + 1) % FEAT_CONV_KERNEL_SIZE;
        ctx->feat_in_ring_count++;

        if (ctx->feat_in_ring_count >= FEAT_CONV_KERNEL_SIZE) {
            int window_start = ctx->feat_in_ring_pos;
            compute_feat_embed(ctx->feat_in_ring, window_start, ctx->feat_embed_cur);

            compute_dense(&gru_a_dense_feat_layer, ctx->gru_a_feat_proj, ctx->feat_embed_cur);
            compute_dense(&gru_b_dense_feat_layer, ctx->gru_b_feat_proj, ctx->feat_embed_cur);
            compute_dense(&gru_c_dense_feat_layer, ctx->gru_c_feat_proj, ctx->feat_embed_cur);

            int x_mb_int_all[REPEAT_FACTOR * NUM_BAND];
            for (int s = 0; s < REPEAT_FACTOR; s++) {
                process_one_sample(ctx, sampling_method, &x_mb_int_all[s * NUM_BAND]);
            }
            vec_decode_mulaw(ctx->x_mb_frame, x_mb_int_all, REPEAT_FACTOR * NUM_BAND, Q);

            /* Streaming PQMF (1-frame look-ahead: may emit prev frame) */
            int n = pqmf_synthesis_frame(ctx, ctx->x_mb_frame, output + total_audio);
            if (n > 0) {
                apply_deemphasis_frame(ctx, output + total_audio, n);
                total_audio += n;
            }
        }
    }

    /* Flush PQMF: emit the last buffered frame */
    int n = pqmf_flush_output(ctx, output + total_audio);
    if (n > 0) {
        apply_deemphasis_frame(ctx, output + total_audio, n);
        total_audio += n;
    }

    return total_audio;
}
