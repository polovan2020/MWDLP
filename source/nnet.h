#ifndef NNET_H
#define NNET_H

#include "arch.h"
#include "model_config.h"

#if defined(__cplusplus)
extern "C" {
#endif

/* Activation types */
#define ACTIVATION_LINEAR  0
#define ACTIVATION_SIGMOID 1
#define ACTIVATION_TANH    2
#define ACTIVATION_RELU    3

/* Maximum buffer sizes for stack-allocated arrays */
#define MAX_RNN_NEURONS  PAD16(GRU_A_HIDDEN_SIZE)
#define MAX_DENSE_OUT    PAD16(MAX(FEAT_EMBEDDING_SIZE, GRU_A_HIDDEN_SIZE))
#define MAX_CONV_INPUT   PAD16(FEAT_CHANNELS * FEAT_CONV_KERNEL_SIZE)
#define MAX_FC1_OUT      PAD16((QH * 2 + NUM_LPC * 2) * NUM_BAND)

/* Dense layer: y = activation(W*x + b) */
typedef struct {
    const float *bias;
    const float *input_weights;  /* (nb_inputs, nb_neurons) column-major */
    int nb_inputs;
    int nb_neurons;
    int activation;
} DenseLayer;

/* GRU layer (standard, reset_after style) */
typedef struct {
    const float *bias;              /* (6*N,) [input_bias(3N) + recurrent_bias(3N)] */
    const float *input_weights;     /* (3*N, M) column-major */
    const float *recurrent_weights; /* (3*N, N) column-major */
    int nb_inputs;
    int nb_neurons;
    int activation;
    int reset_after;
} GRULayer;

/* Sparse GRU layer (LPCNet-style, for gru_a with hidden sparsity) */
typedef struct {
    const float *bias;              /* (3*N,) bias_hh only, matching LPCNet convention */
    const float *diag_weights;      /* (3*N,) diagonal of recurrent weights */
    const float *recurrent_weights; /* sparse recurrent weights */
    const int *idx;                 /* sparse index structure */
    int nb_neurons;
    int activation;
    int reset_after;
} SparseGRULayer;

/* Sparse-input GRU layer (8x4 block sparsity on input weights, for gru_b) */
typedef struct {
    const float *sparse_input_weights; /* sparse input weights (8x4 blocks, column-major) */
    const int *sparse_input_idx;       /* sparse index: per 8-row block [count, col_block_idx, ...] */
    int nb_sparse_input_cols;          /* number of sparse input columns (e.g. GRU_A_HIDDEN_SIZE) */
    int nb_neurons;
    int activation;
    int reset_after;
} SparseInputGRULayer;

/* Conv1D layer (causal, for auxiliary network feature conv) */
typedef struct {
    const float *bias;            /* (nb_neurons,) */
    const float *input_weights;   /* (kernel_size*nb_inputs, nb_neurons) column-major */
    int nb_inputs;
    int kernel_size;
    int nb_neurons;
    int activation;
} Conv1DLayer;

/* Embedding layer */
typedef struct {
    const float *embedding_weights; /* (nb_inputs, dim) row-major */
    int nb_inputs;
    int dim;
} EmbeddingLayer;

/* LayerNorm layer */
typedef struct {
    const float *gamma;
    const float *beta;
    int channels;
    float eps;
} LayerNormLayer;

/* ===== Neural network computation functions ===== */

void compute_dense(const DenseLayer *layer, float *output, const float *input);
void compute_gru(const GRULayer *gru, float *state, const float *input);
void compute_sparse_gru(const SparseGRULayer *gru, float *state, const float *input);
void compute_gru_recurrent(const GRULayer *gru, float *state, float *zrh);
void compute_conv1d(const Conv1DLayer *layer, float *output, float *mem, const float *input);
void compute_conv1d_direct(const Conv1DLayer *layer, float *output, const float *input_window);
void compute_embedding(const EmbeddingLayer *layer, float *output, int input);
void accum_embedding(const EmbeddingLayer *layer, float *output, int input);
void compute_layernorm(const LayerNormLayer *layer, float *output, const float *input);
int argmax_sampling(const float * RESTRICT x, int N);
int gumbel_sampling(const float *logits, int N);
int softmax_sampling(const float *logits, int N, float temperature, float pdf_floor);

/* Batch mu-law decode (SIMD) */
void vec_decode_mulaw(float * RESTRICT x_out, const int * RESTRICT y_vals, int N, int q_levels);

#if defined(__cplusplus)
}
#endif

#endif /* NNET_H */
