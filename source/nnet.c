/* Neural network computation kernels for MWDLP inference */

#include "arch.h"
#include "nnet.h"
#include "nnet_data.h"
#include "gumbel_table.h"
#include <math.h>

/* Select SIMD backend */
#ifdef __AVX__
#include "vec_avx.h"
#elif __ARM_NEON
#include "vec_neon.h"
#else
#include "vec_scalar.h"
#endif

#include <stdlib.h>

/* ===== Activation dispatch ===== */

static void compute_activation(float *output, float *input, int N, int activation) {
   if (activation == ACTIVATION_SIGMOID) {
      vec_sigmoid(output, input, N);
   } else if (activation == ACTIVATION_TANH) {
      vec_tanh(output, input, N);
   } else if (activation == ACTIVATION_RELU) {
      vec_relu(output, input, N);
   } else {
      /* ACTIVATION_LINEAR: copy if not in-place */
      if (output != input) RNN_COPY(output, input, N);
   }
}

/* ===== Dense layer ===== */

void compute_dense(const DenseLayer *layer, float *output, const float *input) {
   int N = layer->nb_neurons;
   int M = layer->nb_inputs;
   RNN_COPY(output, layer->bias, N);
   sgemv_accum16(output, layer->input_weights, N, M, N, input);
   compute_activation(output, output, N, layer->activation);
}

/* ===== Common GRU gating: apply z/r gates and state update =====
 * zrh[0..3N-1] contains input projection (reset, update, new sections, PyTorch order).
 * recur[0..3N-1] contains recurrent projection.
 * After this, state[] is updated in-place.
 */
static void gru_apply_gates(float *state, float *zrh, float *recur, int N, int activation) {
   /* PyTorch GRU gate order: [reset_gate(r) at 0:N, update_gate(z) at N:2N, new_gate(h) at 2N:3N] */
   float *r = zrh, *z = &zrh[N], *h = &zrh[2*N];

   /* z and r gates: sigmoid(zrh + recur) */
   vec_accum(recur, zrh, 2*N);
   vec_sigmoid_inplace(zrh, 2*N);

   /* h: activation(h_input + recur_h * r) */
   vec_mul_accum(r, recur + 2*N, h, N);
   compute_activation(h, h, N, activation);

   /* state = z * state_old + (1 - z) * h = h + z * (state - h) */
   vec_sub(state, h, recur, N);        /* recur = state - h */
   vec_mul_accum(z, recur, h, N);     /* h += z * (state - h) */
   RNN_COPY(state, h, N);
}

/* ===== GRU layer (reset_after style, fused input+recurrent) ===== */

void compute_gru(const GRULayer *gru, float *state, const float *input) {
   int N = gru->nb_neurons;
   int M = gru->nb_inputs;
   ALIGN64 float zrh[3 * MAX_RNN_NEURONS];
   ALIGN64 float recur[3 * MAX_RNN_NEURONS];

   /* Input projection: zrh = W_ih * input + b_ih */
   RNN_COPY(zrh, gru->bias, 3*N);
   sgemv_accum16(zrh, gru->input_weights, 3*N, M, 3*N, input);

   /* Recurrent projection: recur = W_hh * state + b_hh */
   RNN_COPY(recur, gru->bias + 3*N, 3*N);
   sgemv_accum16(recur, gru->recurrent_weights, 3*N, N, 3*N, state);

   gru_apply_gates(state, zrh, recur, N, gru->activation);
}

/* ===== Sparse GRU layer (LPCNet-style, for gru_a) ===== */

void compute_sparse_gru(const SparseGRULayer *gru, float *state, const float *input) {
   int k;
   int N = gru->nb_neurons;
   ALIGN64 float zrh[3 * MAX_RNN_NEURONS];
   ALIGN64 float recur[3 * MAX_RNN_NEURONS];

   /* Copy pre-computed input projection */
   RNN_COPY(zrh, input, 3*N);

   if (gru->reset_after) {
      /* PyTorch reset_after=True (gate order: reset@0:N, update@N:2N, new@2N:3N):
       * r = σ(input_r + recur_r)
       * z = σ(input_z + recur_z)
       * n = tanh(input_h + r*recur_h)  <-- r applied AFTER W_hh*state+b_hh
       * state' = (1-z)*n + z*state
       */

      /* Compute full recurrent: recur[0:3N] = b_hh + diag*state + W_hh*state */
      RNN_COPY(recur, gru->bias, 3*N);
      for (k = 0; k < 3; k++) {
         vec_mul_accum(gru->diag_weights + k*N, state, recur + k*N, N);
      }
      sparse_sgemv_accum8x4(recur, gru->recurrent_weights, gru->idx, 3*N/8, N/4, state);

      /* z and r gates: add input+recurrent, apply sigmoid */
      vec_accum(recur, zrh, 2*N);
      vec_sigmoid_inplace(zrh, 2*N);

      /* h gate (reset_after): h = activation(input_h + r*(W_hn*state + b_hn)) */
      /* PyTorch GRU gate order: [reset_gate(r), update_gate(z), new_gate(h)] */
      float *r = zrh;         /* reset gate at [0:N] */
      float *h = zrh + 2*N;   /* h at [2N:3N] */
      {
         ALIGN64 float h_recur[MAX_RNN_NEURONS];
         vec_mul(r, recur + 2*N, h_recur, N);
         vec_accum(h_recur, h, N);
      }
      compute_activation(h, h, N, gru->activation);

      /* State update: state' = (1-z)*h + z*state */
      ALIGN64 float temp[MAX_RNN_NEURONS];
      float *z_gate = zrh + N;  /* PyTorch: update gate at [N:2N] */
      vec_sub(state, h, temp, N);
      vec_mul_accum(z_gate, temp, h, N);
      RNN_COPY(state, h, N);
      return;
   }

   /* Standard GRU */
   RNN_COPY(recur, gru->bias, 3*N);
   for (k = 0; k < 3; k++) {
      vec_mul_accum(gru->diag_weights + k*N, state, recur + k*N, N);
   }
   sparse_sgemv_accum8x4(recur, gru->recurrent_weights, gru->idx,
      3*N/8, N/4, state);

   gru_apply_gates(state, zrh, recur, N, gru->activation);
}

/* ===== GRU recurrent-only computation =====
 * Takes pre-computed input projection zrh[3*N] (bias_ih + W_ih * input already included).
 * Adds recurrent projection and applies GRU gating.
 * Supports both standard GRU (reset_after=0) and PyTorch-style (reset_after=1).
 */
void compute_gru_recurrent(const GRULayer *gru, float *state, float *zrh) {
   int N = gru->nb_neurons;
   int stride = 3 * N;

   if (gru->reset_after) {
      /* PyTorch reset_after=True (gate order: reset@0:N, update@N:2N, new@2N:3N):
       * r = σ(input_r + recur_r)
       * z = σ(input_z + recur_z)
       * n = tanh(input_h + r*recur_h)  <-- r applied AFTER W_hh*state+b_hh
       * state' = (1-z)*n + z*state
       */
      ALIGN64 float recur_zr[2 * MAX_RNN_NEURONS];
      ALIGN64 float h_recur[MAX_RNN_NEURONS];

      /* z and r gates: standard computation */
      RNN_COPY(recur_zr, gru->bias + 3*N, 2*N);
      sgemv_accum16(recur_zr, gru->recurrent_weights, 2*N, N, stride, state);
      vec_accum(recur_zr, zrh, 2*N);
      vec_sigmoid_inplace(zrh, 2*N);

      /* h gate (reset_after): h = activation(input_h + r*(W_hn*state + b_hn))
       * PyTorch gate order: reset gate at [0:N], update gate at [N:2N] */
      float *r = zrh;         /* reset gate at [0:N] */
      float *h = zrh + 2*N;   /* h at [2N:3N] */
      RNN_COPY(h_recur, gru->bias + 3*N + 2*N, N);
      /* Offset by 2*N rows (not 2*N*stride columns): weights are (N cols) × (3N rows) column-major,
       * total size 3N². To reach row 2N in the first column: offset = 2N. */
      sgemv_accum16(h_recur, gru->recurrent_weights + 2*N, N, N, stride, state);
      vec_mul_inplace(r, h_recur, N);
      vec_accum(h_recur, h, N);
      compute_activation(h, h, N, gru->activation);

      /* State update: state' = (1-z)*h + z*state = h + z*(state - h) */
      ALIGN64 float temp[MAX_RNN_NEURONS];
      float *z_gate = zrh + N;  /* update gate at [N:2N] */
      vec_sub(state, h, temp, N);
      vec_mul_accum(z_gate, temp, h, N);
      RNN_COPY(state, h, N);
      return;
   }

   /* Standard GRU */
   ALIGN64 float recur[3 * MAX_RNN_NEURONS];
   RNN_COPY(recur, gru->bias + 3*N, 3*N);
   sgemv_accum16(recur, gru->recurrent_weights, 3*N, N, 3*N, state);
   gru_apply_gates(state, zrh, recur, N, gru->activation);
}

/* ===== Conv1D (causal, with memory buffer) ===== */

void compute_conv1d(const Conv1DLayer *layer, float *output, float *mem, const float *input) {
   int N = layer->nb_neurons;
   int M = layer->nb_inputs * layer->kernel_size;
   int shift = layer->nb_inputs * (layer->kernel_size - 1);
   ALIGN64 float tmp[MAX_CONV_INPUT];

   /* Shift memory and append current input */
   RNN_COPY(tmp, mem, shift);
   RNN_COPY(&tmp[shift], input, layer->nb_inputs);

   /* Dense multiply + activation */
   RNN_COPY(output, layer->bias, N);
   sgemv_accum16(output, layer->input_weights, N, M, N, tmp);
   compute_activation(output, output, N, layer->activation);

   /* Update memory */
   RNN_COPY(mem, &tmp[layer->nb_inputs], shift);
}

/* ===== Conv1D (non-causal, takes pre-built input) =====
 * Used when the input window is pre-assembled from a ring buffer (for streaming non-causal conv).
 * This avoids shifting memory and instead takes the full kernel_size input frames directly.
 */
void compute_conv1d_direct(const Conv1DLayer *layer, float *output, const float *input_window) {
   int N = layer->nb_neurons;
   int M = layer->nb_inputs * layer->kernel_size;
   RNN_COPY(output, layer->bias, N);
   sgemv_accum16(output, layer->input_weights, N, M, N, input_window);
   compute_activation(output, output, N, layer->activation);
}

/* ===== Embedding lookup ===== */

void compute_embedding(const EmbeddingLayer *layer, float *output, int input) {
   RNN_COPY(output, &layer->embedding_weights[input * layer->dim], layer->dim);
}

void accum_embedding(const EmbeddingLayer *layer, float *output, int input) {
   vec_accum(&layer->embedding_weights[input * layer->dim], output, layer->dim);
}

/* ===== LayerNorm ===== */

void compute_layernorm(const LayerNormLayer *layer, float *output, const float *input) {
   int N = layer->channels;
   float inv_N = 1.0f / (float)N;

   /* mean = sum(input) / N */
   float mean = vec_sum(input, N) * inv_N;

   /* var = sum((input - mean)^2) / N */
   ALIGN64 float diff[MAX_CONV_INPUT > PAD16(MAX_RNN_NEURONS) ? MAX_CONV_INPUT : PAD16(MAX_RNN_NEURONS)];
   vec_sub_scalar(diff, input, mean, N);
   float var = vec_dot(diff, diff, N) * inv_N;
   float inv_std = 1.0f / sqrtf(var + layer->eps);

   /* output = (input - mean) * inv_std * gamma + beta */
   vec_affine(diff, inv_std, layer->gamma, layer->beta, output, N);
}

/* ===== Sampling utilities ===== */

/* Argmax: return index of maximum value in x[0..N-1] */
int argmax_sampling(const float * RESTRICT x, int N) {
    return vec_argmax(x, N);
}

/* Gumbel sampling: logits + gumbel_noise, then argmax
 * Equivalent to PyTorch: logits - torch.log(-torch.log(U(1e-6, 1-1e-6)))
 * Uses precomputed gumbel noise table for speed.
 */
int gumbel_sampling(const float *logits, int N) {
    ALIGN64 float gumbel[PAD16(QH)];
    if (N > QH) N = QH;
    int idx = rand() & 4095;  /* rand() % 4096 */
    idx -= N;
    if (idx < 0) idx = 0;
    vec_add(logits, &gumbel_noise_table[idx], gumbel, N);
    return vec_argmax(gumbel, N);
}

/* ===== Sampling from Logits ===== */

int softmax_sampling(const float *logits, int N, float temperature, float pdf_floor) {
    int i;
    float r;
    ALIGN64 float pdf[PAD16(QH)];
    if (N > QH) N = QH;

    /* Softmax with temperature: pdf = softmax(logits / temperature) */
    vec_scale(logits, 1.0f / temperature, pdf, N);
    softmax_inplace(pdf, N);

    /* Convert to CDF while subtracting floor */
    pdf[0] = MAX(0, pdf[0] - pdf_floor);
    for (i = 1; i < N; i++) {
        pdf[i] = pdf[i-1] + MAX(0, pdf[i] - pdf_floor);
    }

    /* Sample from CDF */
    r = pdf[N-1] * ((float)rand() / RAND_MAX);
    for (i = 0; i < N-1; i++) {
        if (r < pdf[i]) return i;
    }
    return N-1;
}

/* ===== Batch mu-law decode (SIMD) ===== */

void vec_decode_mulaw(float * RESTRICT x_out, const int * RESTRICT y_vals, int N, int q_levels) {
    float mu = (float)(q_levels - 1);
    float inv_mu = 1.0f / mu;
    float two_over_mu = 2.0f / mu;
    float scale_ = logf(1.0f + mu);
    ALIGN64 float fx[PAD16(256)];
    ALIGN64 float temp[PAD16(256)];

    /* Step 1: int→float, then fx = fx * two_over_mu - 1 */
    vec_i32_to_f32(fx, y_vals, N);
    vec_scale_sub_inplace(fx, two_over_mu, 1.0f, N);

    /* Step 2: |fx| */
    vec_abs(temp, fx, N);

    /* Step 3: exp(|fx| * scale) */
    vec_scale_inplace(temp, scale_, N);
    vec_exp_inplace(temp, N);

    /* Step 4: (exp-1)/mu = exp*inv_mu - inv_mu, then copysign(fx) */
    vec_scale_sub_inplace(temp, inv_mu, inv_mu, N);
    vec_copysign(x_out, temp, fx, N);

    /* Step 5: clamp */
    vec_clamp_inplace(x_out, -1.0f, 0.999969482421875f, N);
}
