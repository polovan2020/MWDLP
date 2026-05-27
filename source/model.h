#ifndef MODEL_H
#define MODEL_H

#include "arch.h"
#include "model_config.h"
#include "nnet.h"

#if defined(__cplusplus)
extern "C" {
#endif

/* ===== MWDLP streaming inference context ===== */
typedef struct MWDLPContext {

    /* GRU hidden states */
    float *gru_a_state;     /* (GRU_A_HIDDEN_SIZE,) */
    float *gru_b_state;     /* (GRU_B_HIDDEN_SIZE,) */
    float *gru_c_state;     /* (GRU_C_HIDDEN_SIZE,) */

    /* Embedding buffers */
    float *coarse_embed;    /* (NUM_BAND * WAV_EMBEDDING_SIZE,) current coarse embedding for GRU C */
    int *x_c_prev;          /* (NUM_BAND,) previous coarse sample indices */
    int *x_f_prev;          /* (NUM_BAND,) previous fine sample indices */

    /* LPC history buffer */
    int *x_f_lpc;           /* (NUM_BAND, NUM_LPC) fine sample history for LPC */

    /* PQMF synthesis state */
    float *synthesis_filter; /* (PQMF_FILTER_LEN, PQMF_BANDS_PAD) pre-computed filter */
    float *pqmf_up_hist;    /* (PQMF_TAPS/2, PQMF_BANDS_PAD) upsampling history */
    float *pqmf_up_buf;     /* work buffer for PQMF upsampling */

    /* De-emphasis state */
    float deemph_state;     /* last de-emphasis output y[n-1] */
    float deemph_last_x;    /* last PQMF raw x[n-1] for 1-sample delay */

    /* Streaming state: auxiliary network */
    float *feat_in_ring;    /* (FEAT_CONV_KERNEL_SIZE, FEAT_CHANNELS) ring buffer for feat_in */
    int feat_in_ring_pos;   /* write position in feat_in ring */
    int feat_in_ring_count; /* number of frames buffered */

    /* Streaming state: mel frame ring for non-causal conv context */
    float *mel_ring;        /* (FEAT_CONV_KERNEL_SIZE, FEAT_CHANNELS) mel frames for feat_in computation */
    int mel_ring_pos;       /* write position */
    int mel_ring_count;     /* number of mel frames buffered */

    /* Current feat_embed (computed per mel frame, reused for REPEAT_FACTOR steps) */
    float *feat_embed_cur;  /* (FEAT_EMBEDDING_SIZE,) */
    int feat_embed_repeat_idx; /* current repeat index (0..REPEAT_FACTOR-1) */

    /* Pre-computed GRU input projections (constant within a frame) */
    float *gru_a_feat_proj; /* (3 * GRU_A_HIDDEN_SIZE,) */
    float *gru_b_feat_proj; /* (3 * GRU_B_HIDDEN_SIZE,) */
    float *gru_c_feat_proj; /* (3 * GRU_C_HIDDEN_SIZE,) */

    /* PQMF subband output for one frame */
    float *x_mb_frame;      /* (NUM_BAND, REPEAT_FACTOR) mu-law encoded subband samples */

    /* Look-ahead PQMF: buffer previous frame's PQMF output for overlap-save */
    float *pqmf_prev_out;   /* (REPEAT_FACTOR * NUM_BAND,) previous frame PQMF raw output */
    float *pqmf_prev_up_tail; /* (PQMF_TAPS/2 * PQMF_BANDS_PAD,) previous frame's upsampled tail */
    int pqmf_has_prev;      /* whether we have a buffered previous frame */

    /* Whether streaming has been initialized (first frame warm-up done) */
    int streaming_initialized;

} MWDLPContext;

#if defined(__cplusplus)
}
#endif

#endif /* MODEL_H */
