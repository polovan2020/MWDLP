/* Scalar fallback implementation with 64-byte alignment enforcement */

#ifndef VEC_SCALAR_H
#define VEC_SCALAR_H

#include "arch.h"

#if defined(__cplusplus)
extern "C" {
#endif

INLINE float celt_exp2(float x) {
   int integer;
   float frac;
   union {
      float f;
      unsigned int i;
   } res;
   integer = (int)floorf(x);
   if (integer < -50)
      return 0;
   frac = x - integer;
   res.f = 0.99992522f + frac * (0.69583354f
           + frac * (0.22606716f + 0.078024523f*frac));
   res.i = (res.i + ((unsigned)integer << 23)) & 0x7fffffff;
   return res.f;
}
#define celt_exp(x) celt_exp2((x)*1.44269504f)

INLINE void vec_exp(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N; i++)
        y[i] = celt_exp(x[i]);
}

INLINE void softmax(float * RESTRICT y, const float * RESTRICT x, const int N, float temperature) {
    int i;
    float inv_sum;

    /* y[i] = x[i] / temperature, then exp */
    if (temperature > 0.0f && temperature != 1.0f) {
        float inv_t = 1.0f / temperature;
        for (i = 0; i < N; i++) y[i] = celt_exp(x[i] * inv_t);
    } else {
        vec_exp(y, x, N);
    }

    /* normalize: y[i] = exp(x[i]/T) / sum(exp(x/T)) */
    inv_sum = 0;
    for (i = 0; i < N; i++) inv_sum += y[i];
    inv_sum = 1.0f / inv_sum;
    for (i = 0; i < N; i++) y[i] *= inv_sum;
}

INLINE void vec_tanh(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N; i++) {
        float ex2;
        ex2 = celt_exp(2*x[i]);
        y[i] = (ex2 - 1) / (ex2 + 1);
    }
}

INLINE void vec_sigmoid(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N; i++) {
        float ex;
        ex = celt_exp(x[i]);
        y[i] = ex / (ex + 1);
    }
}

INLINE void vec_relu(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N; i++) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

INLINE void vec_abs(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N; i++) y[i] = fabsf(x[i]);
}

INLINE void vec_clamp_inplace(float * RESTRICT x, float lo, float hi, int N) {
    int i;
    for (i = 0; i < N; i++) {
        if (x[i] > hi) x[i] = hi;
        if (x[i] < lo) x[i] = lo;
    }
}

INLINE void vec_i32_to_f32(float * RESTRICT y, const int * RESTRICT x, int N) {
    int i;
    for (i = 0; i < N; i++) y[i] = (float)x[i];
}

/* y[i] = x[i] * scale - bias */
INLINE void vec_scale_sub(float * RESTRICT y, const float * RESTRICT x, float scale, float bias, int N) {
    int i;
    for (i = 0; i < N; i++) y[i] = x[i] * scale - bias;
}

/* y[i] = copysign(mag[i], sign_src[i]) */
INLINE void vec_copysign(float * RESTRICT y, const float * RESTRICT mag, const float * RESTRICT sign_src, int N) {
    int i;
    for (; i < N; i++) y[i] = (sign_src[i] >= 0.0f) ? fabsf(mag[i]) : -fabsf(mag[i]);
}

/* y[i] = x[i] - scalar */
INLINE void vec_sub_scalar(float * RESTRICT y, const float * RESTRICT x, float scalar, int N) {
    int i;
    for (i = 0; i < N; i++) y[i] = x[i] - scalar;
}

/* y[i] = (x[i] * scale) * gamma[i] + beta[i] */
INLINE void vec_affine(const float * RESTRICT x, float scale, const float * RESTRICT gamma,
                       const float * RESTRICT beta, float * RESTRICT y, int N) {
    int i;
    for (i = 0; i < N; i++) y[i] = x[i] * scale * gamma[i] + beta[i];
}

INLINE void vec_add(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n; i++) c[i] = a[i] + b[i];
}

INLINE void vec_sub(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n; i++) c[i] = a[i] - b[i];
}

INLINE void vec_mul(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n; i++) c[i] = a[i] * b[i];
}

INLINE void vec_mul_add(const float* RESTRICT a, const float* RESTRICT b, const float* RESTRICT c, float* RESTRICT y, const int n) {
    int i;
    for (i = 0; i < n; i++) y[i] = a[i] * b[i] + c[i];
}

INLINE void vec_scale(const float* RESTRICT a, const float scale, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n; i++) c[i] = a[i] * scale;
}

INLINE void vec_set(float* RESTRICT c, const float val, const int n) {
    int i;
    for (i = 0; i < n; i++) c[i] = val;
}

INLINE void vec_scaled_acc(const float* RESTRICT a, const float scale, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n; i++) c[i] += scale * a[i];
}

INLINE float vec_sum(const float* RESTRICT a, const int n) {
    float result = 0.0f;
    int i;
    for (i = 0; i < n; i++) result += a[i];
    return result;
}

INLINE float vec_dot(const float* RESTRICT a, const float* RESTRICT b, const int n) {
    float result = 0.0f;
    int i;
    for (i = 0; i < n; i++) result += a[i] * b[i];
    return result;
}

INLINE void vec_tanh_inplace(float * RESTRICT x, const int n) {
    vec_tanh(x, x, n);
}

INLINE void vec_sigmoid_inplace(float * RESTRICT x, const int n) {
    vec_sigmoid(x, x, n);
}

/* sgemv: out[i] += sum_j(weights[j*col_stride + i] * x[j]) for rows outputs, cols inputs */
INLINE void sgemv_accum16(float * RESTRICT out, const float * RESTRICT weights, const int rows, const int cols, const int col_stride, const float * RESTRICT x) {
   int i, j;
   for (i = 0; i < rows; i += 16) {
      for (j = 0; j < cols; j++) {
         const float * RESTRICT w;
         float * RESTRICT y;
         float xj;
         w = &weights[j*col_stride + i];
         xj = x[j];
         y = &out[i];
         y[0] += w[0]*xj;   y[1] += w[1]*xj;
         y[2] += w[2]*xj;   y[3] += w[3]*xj;
         y[4] += w[4]*xj;   y[5] += w[5]*xj;
         y[6] += w[6]*xj;   y[7] += w[7]*xj;
         y[8] += w[8]*xj;   y[9] += w[9]*xj;
         y[10] += w[10]*xj; y[11] += w[11]*xj;
         y[12] += w[12]*xj; y[13] += w[13]*xj;
         y[14] += w[14]*xj; y[15] += w[15]*xj;
      }
   }
}

/* Sparse sgemv: 8x4 block-structured, matches GRUHiddenSparsity/GRUInputSparsity
 * idx encodes (count, col_block_idx, ...) pairs per 8-row block
 * Each non-zero block is 8x4 stored column-major (32 floats)
 * Compute: out[i*8:(i+1)*8] += W_block * x[j*4:(j+1)*4]
 */
INLINE void sparse_sgemv_accum8x4(float * RESTRICT out, const float * RESTRICT w,
    const int * RESTRICT idx, int nb_8row_blocks, int nb_4col_blocks, const float * RESTRICT x)
{
   int i, j, k;
   (void)nb_4col_blocks;
   for (i = 0; i < nb_8row_blocks; i++) {
      int cols;
      cols = *idx++;
      for (j = 0; j < cols; j++) {
         int col_block = *idx++;
         const float *x_block = &x[col_block * 4];
         float *y = &out[i * 8];
         for (k = 0; k < 4; k++) {
            float xk = x_block[k];
            y[0] += w[0]*xk;  y[1] += w[1]*xk;
            y[2] += w[2]*xk;  y[3] += w[3]*xk;
            y[4] += w[4]*xk;  y[5] += w[5]*xk;
            y[6] += w[6]*xk;  y[7] += w[7]*xk;
            w += 8;
         }
      }
   }
}

/* Argmax: return index of maximum value in x[0..N-1] */
INLINE int vec_argmax(const float * RESTRICT x, int N) {
    int i, best = 0;
    float best_val = x[0];
    for (i = 1; i < N; i++) {
        if (x[i] > best_val) { best_val = x[i]; best = i; }
    }
    return best;
}

#if defined(__cplusplus)
}
#endif

#endif /* VEC_SCALAR_H */
