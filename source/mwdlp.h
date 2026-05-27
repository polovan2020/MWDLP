#ifndef MWDLP_H
#define MWDLP_H

#define MWDLP_VERSION     "0.1.0"

#if defined(_WIN32) || defined(_WIN64)
#ifdef MWDLP_EXPORTS
#define MWDLP_API __declspec(dllexport)
#else
#define MWDLP_API __declspec(dllimport)
#endif
#else
#define MWDLP_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MWDLPContext MWDLPContext;

/**
 * Create MWDLP inference context.
 * @return Context pointer, or NULL on failure.
 */
MWDLP_API MWDLPContext* mwdlp_create(void);

/**
 * Free MWDLP inference context.
 */
MWDLP_API void mwdlp_free(MWDLPContext* ctx);

/**
 * Reset context for a new utterance.
 * @param ctx         MWDLP context.
 * @param init_frame  Initial mel frame for replicate padding (FEAT_CHANNELS values),
 *                    or NULL to use mel_bias padding.
 */
MWDLP_API void mwdlp_reset(MWDLPContext* ctx, const float* init_frame);

/**
 * Get full library version string (version, git commit, branch, date).
 */
MWDLP_API const char* mwdlp_full_version(void);

/**
 * Streaming synthesis: process one mel frame at a time.
 *
 * During mwdlp_reset(), FEAT_INSPECTIVE_PREV (5) replicate padding frames are
 * pre-filled. The first real mel frame produces 0 output (warm-up for non-causal
 * conv). From the second frame onwards, each frame outputs
 * REPEAT_FACTOR * NUM_BAND (240) audio samples.
 *
 * After the last mel frame, call mwdlp_flush() to drain remaining output.
 *
 * @param ctx       MWDLP context (must be created and reset first).
 * @param mel_frame Input mel frame (FEAT_CHANNELS values), raw (not yet gain/bias normalized).
 * @param output    Output buffer, must have space for REPEAT_FACTOR * NUM_BAND samples.
 * @param sampling_method  0=mix, 1=max, 2=gumbel, 3=softmax.
 * @return Number of output samples written, or negative on error.
 */
MWDLP_API int mwdlp_synthesize_frame(MWDLPContext* ctx,
                                      const float* mel_frame,
                                      float* output,
                                      int sampling_method);

/**
 * Flush: drain remaining output after all mel frames.
 * Pads FEAT_INSPECTIVE_FUTURE replicate frames internally.
 *
 * @param ctx       MWDLP context.
 * @param output    Output buffer, must have space for REPEAT_FACTOR * NUM_BAND samples.
 * @param sampling_method  0=mix, 1=max, 2=gumbel, 3=softmax.
 * @return Number of output samples written, or negative on error.
 */
MWDLP_API int mwdlp_flush(MWDLPContext* ctx,
                           float* output,
                           int sampling_method);

#ifdef __cplusplus
}
#endif

#endif /* MWDLP_H */
