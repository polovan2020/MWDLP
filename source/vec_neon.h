/* NEON implementation with 64-byte aligned loads/stores */

#ifndef VEC_NEON_H
#define VEC_NEON_H

#include "arch.h"
#include <arm_neon.h>

#if defined(__cplusplus)
extern "C" {
#endif

INLINE float32x4_t exp4_approx(float32x4_t x) {
  int32x4_t i;
  float32x4_t xf;

  x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(50.f)), vdupq_n_f32(-50.f));
  x = vmlaq_f32(vdupq_n_f32(127.f), x, vdupq_n_f32(1.44269504f));

  i = vcvtq_s32_f32(x);
  xf = vcvtq_f32_s32(i);
  x = vsubq_f32(x, xf);

  float32x4_t K0 = vdupq_n_f32(0.99992522f);
  float32x4_t K1 = vdupq_n_f32(0.69583354f);
  float32x4_t K2 = vdupq_n_f32(0.22606716f);
  float32x4_t K3 = vdupq_n_f32(0.078024523f);
  float32x4_t Y = vmlaq_f32(K0, x, vmlaq_f32(K1, x, vmlaq_f32(K2, K3, x)));

  float32x4_t exponent = vreinterpretq_f32_s32(vshlq_n_s32(i, 23));
  Y = vmulq_f32(Y, exponent);
  return Y;
}

INLINE float celt_exp(float x) {
   ALIGN64 float out[4];
   float32x4_t X, Y;
   X = vdupq_n_f32(x);
   Y = exp4_approx(X);
   vst1q_f32(out, Y);
   return out[0];
}

/* ===== Elementwise unary ops (non-inplace + inplace pair) ===== */

INLINE void vec_exp(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N - 3; i += 4) {
        float32x4_t X = vld1q_f32(&x[i]);
        float32x4_t Y = exp4_approx(X);
        vst1q_f32(&y[i], Y);
    }
    for (; i < N; i++)
        y[i] = celt_exp(x[i]);
}

INLINE void vec_exp_inplace(float * x, const int n) {
    int i;
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t X = vld1q_f32(&x[i]);
        float32x4_t Y = exp4_approx(X);
        vst1q_f32(&x[i], Y);
    }
    for (; i < n; i++)
        x[i] = celt_exp(x[i]);
}

INLINE void vec_tanh(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N - 3; i += 4) {
        const float32x4_t two = vdupq_n_f32(2.f);
        const float32x4_t one = vdupq_n_f32(1.f);
        float32x4_t X = vld1q_f32(&x[i]);
        X = vmulq_f32(X, two);
        float32x4_t Y = exp4_approx(X);
        Y = vmulq_f32(vsubq_f32(Y, one), vrecpeq_f32(vaddq_f32(Y, one)));
        vst1q_f32(&y[i], Y);
    }
    for (; i < N; i++) {
        float ex2 = celt_exp(2*x[i]);
        y[i] = (ex2 - 1) / (ex2 + 1);
    }
}

INLINE void vec_tanh_inplace(float * x, const int n) {
    int i;
    for (i = 0; i < n - 3; i += 4) {
        const float32x4_t two = vdupq_n_f32(2.f);
        const float32x4_t one = vdupq_n_f32(1.f);
        float32x4_t X = vld1q_f32(&x[i]);
        X = vmulq_f32(X, two);
        float32x4_t Y = exp4_approx(X);
        Y = vmulq_f32(vsubq_f32(Y, one), vrecpeq_f32(vaddq_f32(Y, one)));
        vst1q_f32(&x[i], Y);
    }
    for (; i < n; i++) {
        float ex2 = celt_exp(2*x[i]);
        x[i] = (ex2 - 1) / (ex2 + 1);
    }
}

INLINE void vec_sigmoid(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N - 3; i += 4) {
        const float32x4_t one = vdupq_n_f32(1.f);
        float32x4_t X = vld1q_f32(&x[i]);
        float32x4_t Y = exp4_approx(X);
        Y = vmulq_f32(Y, vrecpeq_f32(vaddq_f32(Y, one)));
        vst1q_f32(&y[i], Y);
    }
    for (; i < N; i++) {
        float ex = celt_exp(x[i]);
        y[i] = ex / (ex + 1);
    }
}

INLINE void vec_sigmoid_inplace(float * x, const int n) {
    int i;
    for (i = 0; i < n - 3; i += 4) {
        const float32x4_t one = vdupq_n_f32(1.f);
        float32x4_t X = vld1q_f32(&x[i]);
        float32x4_t Y = exp4_approx(X);
        Y = vmulq_f32(Y, vrecpeq_f32(vaddq_f32(Y, one)));
        vst1q_f32(&x[i], Y);
    }
    for (; i < n; i++) {
        float ex = celt_exp(x[i]);
        x[i] = ex / (ex + 1);
    }
}

INLINE void vec_relu(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    float32x4_t zero = vdupq_n_f32(0.0f);
    for (i = 0; i < N - 3; i += 4) {
        float32x4_t X = vld1q_f32(&x[i]);
        vst1q_f32(&y[i], vmaxq_f32(zero, X));
    }
    for (; i < N; i++) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

INLINE void vec_relu_inplace(float * x, const int n) {
    int i;
    float32x4_t zero = vdupq_n_f32(0.0f);
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t X = vld1q_f32(&x[i]);
        vst1q_f32(&x[i], vmaxq_f32(zero, X));
    }
    for (; i < n; i++) x[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

INLINE void vec_abs(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N - 3; i += 4) {
        float32x4_t X = vld1q_f32(&x[i]);
        vst1q_f32(&y[i], vabsq_f32(X));
    }
    for (; i < N; i++) y[i] = fabsf(x[i]);
}

/* ===== Inplace-only ops ===== */

INLINE void vec_clamp_inplace(float * RESTRICT x, float lo, float hi, int N) {
    int i;
    float32x4_t vlo = vdupq_n_f32(lo);
    float32x4_t vhi = vdupq_n_f32(hi);
    for (i = 0; i < N - 3; i += 4) {
        float32x4_t X = vld1q_f32(&x[i]);
        X = vmaxq_f32(vlo, vminq_f32(vhi, X));
        vst1q_f32(&x[i], X);
    }
    for (; i < N; i++) {
        if (x[i] > hi) x[i] = hi;
        if (x[i] < lo) x[i] = lo;
    }
}

/* ===== Type conversion ===== */

INLINE void vec_i32_to_f32(float * RESTRICT y, const int * RESTRICT x, int N) {
    int i;
    for (i = 0; i < N - 3; i += 4) {
        int32x4_t vi = vld1q_s32(&x[i]);
        vst1q_f32(&y[i], vcvtq_f32_s32(vi));
    }
    for (; i < N; i++) y[i] = (float)x[i];
}

/* ===== Elementwise binary ops (non-inplace + inplace pair) ===== */

/* y[i] = x[i] * scale - bias  (single FMA) */
INLINE void vec_scale_sub(float * RESTRICT y, const float * RESTRICT x, float scale, float bias, int N) {
    int i;
    float32x4_t vs = vdupq_n_f32(scale);
    float32x4_t vnb = vdupq_n_f32(-bias);
    for (i = 0; i < N - 3; i += 4) {
        float32x4_t X = vld1q_f32(&x[i]);
        vst1q_f32(&y[i], vmlaq_f32(vnb, X, vs));
    }
    for (; i < N; i++) y[i] = x[i] * scale - bias;
}

INLINE void vec_scale_sub_inplace(float * x, float scale, float bias, int n) {
    int i;
    float32x4_t vs = vdupq_n_f32(scale);
    float32x4_t vnb = vdupq_n_f32(-bias);
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t X = vld1q_f32(&x[i]);
        vst1q_f32(&x[i], vmlaq_f32(vnb, X, vs));
    }
    for (; i < n; i++) x[i] = x[i] * scale - bias;
}

INLINE void vec_add(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        float32x4_t vb = vld1q_f32(&b[i]);
        vst1q_f32(&c[i], vaddq_f32(va, vb));
    }
    for (; i < n; i++) c[i] = a[i] + b[i];
}

INLINE void vec_sub(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        float32x4_t vb = vld1q_f32(&b[i]);
        vst1q_f32(&c[i], vsubq_f32(va, vb));
    }
    for (; i < n; i++) c[i] = a[i] - b[i];
}

INLINE void vec_mul(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        float32x4_t vb = vld1q_f32(&b[i]);
        vst1q_f32(&c[i], vmulq_f32(va, vb));
    }
    for (; i < n; i++) c[i] = a[i] * b[i];
}

INLINE void vec_mul_inplace(const float* RESTRICT a, float* RESTRICT b, const int n) {
    int i;
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        float32x4_t vb = vld1q_f32(&b[i]);
        vst1q_f32(&b[i], vmulq_f32(va, vb));
    }
    for (; i < n; i++) b[i] *= a[i];
}

INLINE void vec_mul_add(const float* RESTRICT a, const float* RESTRICT b, const float* RESTRICT c, float* RESTRICT y, const int n) {
    int i;
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        float32x4_t vb = vld1q_f32(&b[i]);
        float32x4_t vc = vld1q_f32(&c[i]);
        vst1q_f32(&y[i], vmlaq_f32(vc, va, vb));
    }
    for (; i < n; i++) y[i] = a[i] * b[i] + c[i];
}

INLINE void vec_scale(const float* RESTRICT a, const float scale, float* RESTRICT c, const int n) {
    int i;
    float32x4_t vs = vdupq_n_f32(scale);
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        vst1q_f32(&c[i], vmulq_f32(va, vs));
    }
    for (; i < n; i++) c[i] = a[i] * scale;
}

INLINE void vec_scale_inplace(float * x, const float scale, const int n) {
    int i;
    float32x4_t vs = vdupq_n_f32(scale);
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t X = vld1q_f32(&x[i]);
        vst1q_f32(&x[i], vmulq_f32(X, vs));
    }
    for (; i < n; i++) x[i] *= scale;
}

/* y[i] = copysign(mag[i], sign_src[i]) */
INLINE void vec_copysign(float * RESTRICT y, const float * RESTRICT mag, const float * RESTRICT sign_src, int N) {
    int i;
    uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    uint32x4_t abs_mask  = vdupq_n_u32(0x7fffffffu);
    for (i = 0; i < N - 3; i += 4) {
        float32x4_t M = vld1q_f32(&mag[i]);
        float32x4_t S = vld1q_f32(&sign_src[i]);
        float32x4_t abs_M = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(M), abs_mask));
        uint32x4_t signs  = vandq_u32(vreinterpretq_u32_f32(S), sign_mask);
        vst1q_f32(&y[i], vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(abs_M), signs)));
    }
    for (; i < N; i++) y[i] = (sign_src[i] >= 0.0f) ? fabsf(mag[i]) : -fabsf(mag[i]);
}

/* y[i] = x[i] - scalar */
INLINE void vec_sub_scalar(float * RESTRICT y, const float * RESTRICT x, float scalar, int N) {
    int i;
    float32x4_t vs = vdupq_n_f32(scalar);
    for (i = 0; i < N - 3; i += 4) {
        float32x4_t X = vld1q_f32(&x[i]);
        vst1q_f32(&y[i], vsubq_f32(X, vs));
    }
    for (; i < N; i++) y[i] = x[i] - scalar;
}

/* y[i] = (x[i] * scale) * gamma[i] + beta[i]  =  x[i] * (scale*gamma[i]) + beta[i] */
INLINE void vec_affine(const float * RESTRICT x, float scale, const float * RESTRICT gamma,
                       const float * RESTRICT beta, float * RESTRICT y, int N) {
    int i;
    float32x4_t vs = vdupq_n_f32(scale);
    for (i = 0; i < N - 3; i += 4) {
        float32x4_t X = vld1q_f32(&x[i]);
        float32x4_t G = vld1q_f32(&gamma[i]);
        float32x4_t B = vld1q_f32(&beta[i]);
        vst1q_f32(&y[i], vmlaq_f32(B, vmulq_f32(X, vs), G));
    }
    for (; i < N; i++) y[i] = x[i] * scale * gamma[i] + beta[i];
}

INLINE void vec_set(float* RESTRICT c, const float val, const int n) {
    int i;
    float32x4_t vs = vdupq_n_f32(val);
    for (i = 0; i < n - 3; i += 4)
        vst1q_f32(&c[i], vs);
    for (; i < n; i++) c[i] = val;
}

/* ===== Accumulation ops ===== */

INLINE void vec_scaled_acc(const float* RESTRICT a, const float scale, float* RESTRICT c, const int n) {
    int i;
    float32x4_t vs = vdupq_n_f32(scale);
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        float32x4_t vc = vld1q_f32(&c[i]);
        vst1q_f32(&c[i], vmlaq_f32(vc, vs, va));
    }
    for (; i < n; i++) c[i] += scale * a[i];
}

INLINE void vec_mul_accum(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        float32x4_t vb = vld1q_f32(&b[i]);
        float32x4_t vc = vld1q_f32(&c[i]);
        vst1q_f32(&c[i], vmlaq_f32(vc, va, vb));
    }
    for (; i < n; i++) c[i] += a[i] * b[i];
}

INLINE void vec_accum(const float* RESTRICT a, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        float32x4_t vc = vld1q_f32(&c[i]);
        vst1q_f32(&c[i], vaddq_f32(va, vc));
    }
    for (; i < n; i++) c[i] += a[i];
}

/* ===== Reduction ops ===== */

INLINE float vec_sum(const float* RESTRICT a, const int n) {
    int i;
    float32x4_t sum = vdupq_n_f32(0.0f);
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        sum = vaddq_f32(sum, va);
    }
    float32x2_t s = vadd_f32(vget_high_f32(sum), vget_low_f32(sum));
    float result = vget_lane_f32(vpadd_f32(s, s), 0);
    for (; i < n; i++) result += a[i];
    return result;
}

INLINE float vec_dot(const float* RESTRICT a, const float* RESTRICT b, const int n) {
    int i;
    float32x4_t sum = vdupq_n_f32(0.0f);
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        float32x4_t vb = vld1q_f32(&b[i]);
        sum = vmlaq_f32(sum, va, vb);
    }
    float32x2_t s = vadd_f32(vget_high_f32(sum), vget_low_f32(sum));
    float result = vget_lane_f32(vpadd_f32(s, s), 0);
    for (; i < n; i++) result += a[i] * b[i];
    return result;
}

/* ===== Softmax (non-inplace + inplace pair) ===== */

INLINE void softmax(float * RESTRICT y, const float * RESTRICT x, const int N) {
    /* Find max for numerical stability: softmax(x) ≡ softmax(x - max) */
    float max_val = x[0];
    int i;
    for (i = 1; i < N; i++)
        if (x[i] > max_val) max_val = x[i];
    /* y = exp(x - max), then normalize */
    for (i = 0; i < N; i++)
        y[i] = x[i] - max_val;
    vec_exp_inplace(y, N);
    float inv_sum = 1.0f / vec_sum(y, N);
    vec_scale_inplace(y, inv_sum, N);
}

INLINE void softmax_inplace(float * x, const int n) {
    int i;
    /* Pass 0: find max for numerical stability */
    float max_val = x[0];
    for (i = 1; i < n; i++)
        if (x[i] > max_val) max_val = x[i];

    float32x4_t vsum = vdupq_n_f32(0.0f);
    float sum;
    float32x4_t vmax = vdupq_n_f32(max_val);
    /* Pass 1: exp(x - max) + accumulate sum */
    for (i = 0; i < n - 3; i += 4) {
        float32x4_t X = vsubq_f32(vld1q_f32(&x[i]), vmax);
        float32x4_t Y = exp4_approx(X);
        vst1q_f32(&x[i], Y);
        vsum = vaddq_f32(vsum, Y);
    }
    /* Horizontal sum */
    {
        float32x2_t s = vadd_f32(vget_high_f32(vsum), vget_low_f32(vsum));
        sum = vget_lane_f32(vpadd_f32(s, s), 0);
    }
    for (; i < n; i++) {
        x[i] = celt_exp(x[i] - max_val);
        sum += x[i];
    }
    /* Pass 2: normalize */
    vec_scale_inplace(x, 1.0f / sum, n);
}

/* ===== Matrix-vector multiply ===== */

INLINE void sgemv_accum16(float * RESTRICT out, const float * RESTRICT weights, const int rows, const int cols, const int col_stride, const float * RESTRICT x) {
   int i, j;
   for (i = 0; i < rows; i += 16) {
      float * RESTRICT y = &out[i];
      float32x4_t y0_3, y4_7, y8_11, y12_15;

      y0_3 = vld1q_f32(&y[0]);
      y4_7 = vld1q_f32(&y[4]);
      y8_11 = vld1q_f32(&y[8]);
      y12_15 = vld1q_f32(&y[12]);

      for (j = 0; j < cols; j++) {
         const float * RESTRICT w;
         float32x4_t wvec0_3, wvec4_7, wvec8_11, wvec12_15;
         float32x4_t xj;

         w = &weights[j*col_stride + i];
         wvec0_3 = vld1q_f32(&w[0]);
         wvec4_7 = vld1q_f32(&w[4]);
         wvec8_11 = vld1q_f32(&w[8]);
         wvec12_15 = vld1q_f32(&w[12]);

         xj = vld1q_dup_f32(&x[j]);

         y0_3 = vmlaq_f32(y0_3, wvec0_3, xj);
         y4_7 = vmlaq_f32(y4_7, wvec4_7, xj);
         y8_11 = vmlaq_f32(y8_11, wvec8_11, xj);
         y12_15 = vmlaq_f32(y12_15, wvec12_15, xj);
      }

      vst1q_f32(&y[0], y0_3);
      vst1q_f32(&y[4], y4_7);
      vst1q_f32(&y[8], y8_11);
      vst1q_f32(&y[12], y12_15);
   }
}

/* Sparse sgemv: 8x4 block-structured, NEON SIMD version
 * Each 8x4 block stored column-major: [col0(8), col1(8), col2(8), col3(8)]
 * out[i*8:(i+1)*8] += W_block * x[col_block*4:(col_block+1)*4]
 */
INLINE void sparse_sgemv_accum8x4(float * RESTRICT out, const float * RESTRICT w,
    const int * RESTRICT idx, int nb_8row_blocks, int nb_4col_blocks, const float * RESTRICT x)
{
   int i, j;
   (void)nb_4col_blocks;
   for (i = 0; i < nb_8row_blocks; i++) {
      int cols;
      float32x4_t y0, y1;
      y0 = vld1q_f32(&out[i * 8]);
      y1 = vld1q_f32(&out[i * 8 + 4]);
      cols = *idx++;
      for (j = 0; j < cols; j++) {
         int col_block = *idx++;
         const float *x_block = &x[col_block * 4];
         float32x4_t w0, w1, w2, w3, w4, w5, w6, w7, xk;
         w0 = vld1q_f32(&w[0]);
         w1 = vld1q_f32(&w[4]);
         w2 = vld1q_f32(&w[8]);
         w3 = vld1q_f32(&w[12]);
         w4 = vld1q_f32(&w[16]);
         w5 = vld1q_f32(&w[20]);
         w6 = vld1q_f32(&w[24]);
         w7 = vld1q_f32(&w[28]);
         xk = vld1q_dup_f32(&x_block[0]);
         y0 = vmlaq_f32(y0, w0, xk);
         y1 = vmlaq_f32(y1, w1, xk);
         xk = vld1q_dup_f32(&x_block[1]);
         y0 = vmlaq_f32(y0, w2, xk);
         y1 = vmlaq_f32(y1, w3, xk);
         xk = vld1q_dup_f32(&x_block[2]);
         y0 = vmlaq_f32(y0, w4, xk);
         y1 = vmlaq_f32(y1, w5, xk);
         xk = vld1q_dup_f32(&x_block[3]);
         y0 = vmlaq_f32(y0, w6, xk);
         y1 = vmlaq_f32(y1, w7, xk);
         w += 32;
      }
      vst1q_f32(&out[i * 8], y0);
      vst1q_f32(&out[i * 8 + 4], y1);
   }
}

/* ===== Search ===== */

/* Argmax: return index of maximum value in x[0..N-1] */
INLINE int vec_argmax(const float * RESTRICT x, int N) {
    int i, best = 0;
    float best_val = x[0];
    if (N >= 4) {
        float32x4_t vmax = vld1q_f32(x);
        for (i = 4; i + 4 <= N; i += 4) {
            float32x4_t v = vld1q_f32(x + i);
            vmax = vmaxq_f32(vmax, v);
        }
        float tmp[4];
        vst1q_f32(tmp, vmax);
        best_val = tmp[0];
        best = 0;
        for (i = 1; i < 4; i++) { if (tmp[i] > best_val) { best_val = tmp[i]; best = i; } }
        for (i = 4; i < N; i++) { if (x[i] > best_val) { best_val = x[i]; best = i; } }
    } else {
        for (i = 1; i < N; i++) {
            if (x[i] > best_val) { best_val = x[i]; best = i; }
        }
    }
    return best;
}

#if defined(__cplusplus)
}
#endif

#endif /* VEC_NEON_H */
