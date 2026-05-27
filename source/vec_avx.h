/*
  AVX/AVX2 implementation of vector operations with 64-byte aligned loads/stores.
  Compile with -mavx2 -mfma for best performance, or -mavx for AVX-only.
*/

#ifndef VEC_AVX_H
#define VEC_AVX_H

#include "arch.h"
#include <immintrin.h>
#include <math.h>

#if defined(__cplusplus)
extern "C" {
#endif

#ifdef __AVX2__
static __m256 exp8_approx(__m256 X) {
   const __m256 K0 = _mm256_set1_ps(0.99992522f);
   const __m256 K1 = _mm256_set1_ps(0.69583354f);
   const __m256 K2 = _mm256_set1_ps(0.22606716f);
   const __m256 K3 = _mm256_set1_ps(0.078024523f);
   const __m256 log2_E = _mm256_set1_ps(1.44269504f);
   const __m256 max_in = _mm256_set1_ps(50.f);
   const __m256 min_in = _mm256_set1_ps(-50.f);
   const __m256i mask = _mm256_set1_epi32(0x7fffffff);
   __m256 XF, Y;
   __m256i I;
   X = _mm256_mul_ps(X, log2_E);
   X = _mm256_max_ps(min_in, _mm256_min_ps(max_in, X));
   XF = _mm256_floor_ps(X);
   I = _mm256_cvtps_epi32(XF);
   X = _mm256_sub_ps(X, XF);
   Y = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(K3, X, K2), X, K1), X, K0);
   I = _mm256_slli_epi32(I, 23);
   Y = _mm256_castsi256_ps(_mm256_and_si256(mask, _mm256_add_epi32(I, _mm256_castps_si256(Y))));
   return Y;
}
#else
#define _mm256_fmadd_ps(a,b,c) _mm256_add_ps(_mm256_mul_ps(a, b), c)
#define _mm_fmadd_ps(a,b,c) _mm_add_ps(_mm_mul_ps(a, b), c)
static __m128 exp4_approx(__m128 X) {
   const __m128 K0 = _mm_set1_ps(0.99992522f);
   const __m128 K1 = _mm_set1_ps(0.69583354f);
   const __m128 K2 = _mm_set1_ps(0.22606716f);
   const __m128 K3 = _mm_set1_ps(0.078024523f);
   const __m128 log2_E = _mm_set1_ps(1.44269504f);
   const __m128 max_in = _mm_set1_ps(50.f);
   const __m128 min_in = _mm_set1_ps(-50.f);
   const __m128i mask = _mm_set1_epi32(0x7fffffff);
   __m128 XF, Y;
   __m128i I;
   X = _mm_mul_ps(X, log2_E);
   X = _mm_max_ps(min_in, _mm_min_ps(max_in, X));
   XF = _mm_floor_ps(X);
   I = _mm_cvtps_epi32(XF);
   X = _mm_sub_ps(X, XF);
   Y = _mm_fmadd_ps(_mm_fmadd_ps(_mm_fmadd_ps(K3, X, K2), X, K1), X, K0);
   I = _mm_slli_epi32(I, 23);
   Y = _mm_castsi128_ps(_mm_and_si128(mask, _mm_add_epi32(I, _mm_castps_si128(Y))));
   return Y;
}
static __m256 exp8_approx(__m256 X) {
   __m256 Y;
   __m128 Xhi, Xlo, Yhi, Ylo;
   Xhi = _mm256_extractf128_ps(X, 1);
   Xlo = _mm256_extractf128_ps(X, 0);
   Yhi = exp4_approx(Xhi);
   Ylo = exp4_approx(Xlo);
   Y = _mm256_insertf128_ps(_mm256_setzero_ps(), Yhi, 1);
   Y = _mm256_insertf128_ps(Y, Ylo, 0);
   return Y;
}
#endif

INLINE float celt_exp(float x) {
   ALIGN64 float out[8];
   __m256 X, Y;
   X = _mm256_set1_ps(x);
   Y = exp8_approx(X);
   _mm256_store_ps(out, Y);
   return out[0];
}

/* ===== Elementwise unary ops (non-inplace + inplace pair) ===== */

INLINE void vec_exp(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N - 7; i += 8) {
        __m256 X = _mm256_load_ps(&x[i]);
        __m256 Y = exp8_approx(X);
        _mm256_store_ps(&y[i], Y);
    }
    for (; i < N; i++)
        y[i] = celt_exp(x[i]);
}

INLINE void vec_exp_inplace(float * x, const int n) {
    int i;
    for (i = 0; i < n - 7; i += 8) {
        __m256 X = _mm256_load_ps(&x[i]);
        __m256 Y = exp8_approx(X);
        _mm256_store_ps(&x[i], Y);
    }
    for (; i < n; i++)
        x[i] = celt_exp(x[i]);
}

INLINE void vec_tanh(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N - 7; i += 8) {
        const __m256 two = _mm256_set1_ps(2.f);
        const __m256 one = _mm256_set1_ps(1.f);
        __m256 X = _mm256_load_ps(&x[i]);
        X = _mm256_mul_ps(X, two);
        __m256 Y = exp8_approx(X);
        Y = _mm256_mul_ps(_mm256_sub_ps(Y, one), _mm256_rcp_ps(_mm256_add_ps(Y, one)));
        _mm256_store_ps(&y[i], Y);
    }
    for (; i < N; i++) {
        float ex2 = celt_exp(2*x[i]);
        y[i] = (ex2 - 1) / (ex2 + 1);
    }
}

INLINE void vec_tanh_inplace(float * x, const int n) {
    int i;
    for (i = 0; i < n - 7; i += 8) {
        const __m256 two = _mm256_set1_ps(2.f);
        const __m256 one = _mm256_set1_ps(1.f);
        __m256 X = _mm256_load_ps(&x[i]);
        X = _mm256_mul_ps(X, two);
        __m256 Y = exp8_approx(X);
        Y = _mm256_mul_ps(_mm256_sub_ps(Y, one), _mm256_rcp_ps(_mm256_add_ps(Y, one)));
        _mm256_store_ps(&x[i], Y);
    }
    for (; i < n; i++) {
        float ex2 = celt_exp(2*x[i]);
        x[i] = (ex2 - 1) / (ex2 + 1);
    }
}

INLINE void vec_sigmoid(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    for (i = 0; i < N - 7; i += 8) {
        const __m256 one = _mm256_set1_ps(1.f);
        __m256 X = _mm256_load_ps(&x[i]);
        __m256 Y = exp8_approx(X);
        Y = _mm256_mul_ps(Y, _mm256_rcp_ps(_mm256_add_ps(Y, one)));
        _mm256_store_ps(&y[i], Y);
    }
    for (; i < N; i++) {
        float ex = celt_exp(x[i]);
        y[i] = ex / (ex + 1);
    }
}

INLINE void vec_sigmoid_inplace(float * x, const int n) {
    int i;
    for (i = 0; i < n - 7; i += 8) {
        const __m256 one = _mm256_set1_ps(1.f);
        __m256 X = _mm256_load_ps(&x[i]);
        __m256 Y = exp8_approx(X);
        Y = _mm256_mul_ps(Y, _mm256_rcp_ps(_mm256_add_ps(Y, one)));
        _mm256_store_ps(&x[i], Y);
    }
    for (; i < n; i++) {
        float ex = celt_exp(x[i]);
        x[i] = ex / (ex + 1);
    }
}

INLINE void vec_relu(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    __m256 zero = _mm256_setzero_ps();
    for (i = 0; i < N - 7; i += 8) {
        __m256 X = _mm256_load_ps(&x[i]);
        _mm256_store_ps(&y[i], _mm256_max_ps(zero, X));
    }
    for (; i < N; i++) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

INLINE void vec_relu_inplace(float * x, const int n) {
    int i;
    __m256 zero = _mm256_setzero_ps();
    for (i = 0; i < n - 7; i += 8) {
        __m256 X = _mm256_load_ps(&x[i]);
        _mm256_store_ps(&x[i], _mm256_max_ps(zero, X));
    }
    for (; i < n; i++) x[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

INLINE void vec_abs(float * RESTRICT y, const float * RESTRICT x, const int N) {
    int i;
    __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (i = 0; i < N - 7; i += 8) {
        __m256 X = _mm256_load_ps(&x[i]);
        _mm256_store_ps(&y[i], _mm256_and_ps(X, mask));
    }
    for (; i < N; i++) y[i] = fabsf(x[i]);
}

/* ===== Inplace-only ops ===== */

INLINE void vec_clamp_inplace(float * RESTRICT x, float lo, float hi, int N) {
    int i;
    __m256 vlo = _mm256_set1_ps(lo);
    __m256 vhi = _mm256_set1_ps(hi);
    for (i = 0; i < N - 7; i += 8) {
        __m256 X = _mm256_load_ps(&x[i]);
        X = _mm256_max_ps(vlo, _mm256_min_ps(vhi, X));
        _mm256_store_ps(&x[i], X);
    }
    for (; i < N; i++) {
        if (x[i] > hi) x[i] = hi;
        if (x[i] < lo) x[i] = lo;
    }
}

/* ===== Type conversion ===== */

INLINE void vec_i32_to_f32(float * RESTRICT y, const int * RESTRICT x, int N) {
    int i;
    for (i = 0; i < N - 7; i += 8) {
        __m256i vi = _mm256_loadu_si256((const __m256i *)&x[i]);
        _mm256_store_ps(&y[i], _mm256_cvtepi32_ps(vi));
    }
    for (; i < N; i++) y[i] = (float)x[i];
}

/* ===== Elementwise binary ops (non-inplace + inplace pair) ===== */

/* y[i] = x[i] * scale - bias  (single FMA) */
INLINE void vec_scale_sub(float * RESTRICT y, const float * RESTRICT x, float scale, float bias, int N) {
    int i;
    __m256 vs = _mm256_set1_ps(scale);
    __m256 vb = _mm256_set1_ps(-bias);
    for (i = 0; i < N - 7; i += 8) {
        __m256 X = _mm256_load_ps(&x[i]);
        _mm256_store_ps(&y[i], _mm256_fmadd_ps(X, vs, vb));
    }
    for (; i < N; i++) y[i] = x[i] * scale - bias;
}

INLINE void vec_scale_sub_inplace(float * x, float scale, float bias, int n) {
    int i;
    __m256 vs = _mm256_set1_ps(scale);
    __m256 vb = _mm256_set1_ps(-bias);
    for (i = 0; i < n - 7; i += 8) {
        __m256 X = _mm256_load_ps(&x[i]);
        _mm256_store_ps(&x[i], _mm256_fmadd_ps(X, vs, vb));
    }
    for (; i < n; i++) x[i] = x[i] * scale - bias;
}

INLINE void vec_add(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n - 7; i += 8) {
        __m256 va = _mm256_load_ps(&a[i]);
        __m256 vb = _mm256_load_ps(&b[i]);
        _mm256_store_ps(&c[i], _mm256_add_ps(va, vb));
    }
    for (; i < n; i++) c[i] = a[i] + b[i];
}

INLINE void vec_sub(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n - 7; i += 8) {
        __m256 va = _mm256_load_ps(&a[i]);
        __m256 vb = _mm256_load_ps(&b[i]);
        _mm256_store_ps(&c[i], _mm256_sub_ps(va, vb));
    }
    for (; i < n; i++) c[i] = a[i] - b[i];
}

INLINE void vec_mul(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n - 7; i += 8) {
        __m256 va = _mm256_load_ps(&a[i]);
        __m256 vb = _mm256_load_ps(&b[i]);
        _mm256_store_ps(&c[i], _mm256_mul_ps(va, vb));
    }
    for (; i < n; i++) c[i] = a[i] * b[i];
}

INLINE void vec_mul_inplace(const float* RESTRICT a, float* RESTRICT b, const int n) {
    int i;
    for (i = 0; i < n - 7; i += 8) {
        __m256 va = _mm256_load_ps(&a[i]);
        __m256 vb = _mm256_load_ps(&b[i]);
        _mm256_store_ps(&b[i], _mm256_mul_ps(va, vb));
    }
    for (; i < n; i++) b[i] *= a[i];
}

INLINE void vec_mul_add(const float* RESTRICT a, const float* RESTRICT b, const float* RESTRICT c, float* RESTRICT y, const int n) {
    int i;
    for (i = 0; i < n - 7; i += 8) {
        __m256 va = _mm256_load_ps(&a[i]);
        __m256 vb = _mm256_load_ps(&b[i]);
        __m256 vc = _mm256_load_ps(&c[i]);
        _mm256_store_ps(&y[i], _mm256_fmadd_ps(va, vb, vc));
    }
    for (; i < n; i++) y[i] = a[i] * b[i] + c[i];
}

INLINE void vec_scale(const float* RESTRICT a, const float scale, float* RESTRICT c, const int n) {
    int i;
    __m256 vs = _mm256_set1_ps(scale);
    for (i = 0; i < n - 7; i += 8) {
        __m256 va = _mm256_load_ps(&a[i]);
        _mm256_store_ps(&c[i], _mm256_mul_ps(va, vs));
    }
    for (; i < n; i++) c[i] = a[i] * scale;
}

INLINE void vec_scale_inplace(float * x, const float scale, const int n) {
    int i;
    __m256 vs = _mm256_set1_ps(scale);
    for (i = 0; i < n - 7; i += 8) {
        __m256 X = _mm256_load_ps(&x[i]);
        _mm256_store_ps(&x[i], _mm256_mul_ps(X, vs));
    }
    for (; i < n; i++) x[i] *= scale;
}

/* y[i] = copysign(mag[i], sign_src[i]) */
INLINE void vec_copysign(float * RESTRICT y, const float * RESTRICT mag, const float * RESTRICT sign_src, int N) {
    int i;
    __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000));
    __m256 abs_mask  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (i = 0; i < N - 7; i += 8) {
        __m256 M = _mm256_load_ps(&mag[i]);
        __m256 S = _mm256_load_ps(&sign_src[i]);
        __m256 abs_M = _mm256_and_ps(M, abs_mask);
        __m256 signs = _mm256_and_ps(S, sign_mask);
        _mm256_store_ps(&y[i], _mm256_or_ps(abs_M, signs));
    }
    for (; i < N; i++) y[i] = (sign_src[i] >= 0.0f) ? fabsf(mag[i]) : -fabsf(mag[i]);
}

/* y[i] = x[i] - scalar */
INLINE void vec_sub_scalar(float * RESTRICT y, const float * RESTRICT x, float scalar, int N) {
    int i;
    __m256 vs = _mm256_set1_ps(scalar);
    for (i = 0; i < N - 7; i += 8) {
        __m256 X = _mm256_load_ps(&x[i]);
        _mm256_store_ps(&y[i], _mm256_sub_ps(X, vs));
    }
    for (; i < N; i++) y[i] = x[i] - scalar;
}

/* y[i] = (x[i] * scale) * gamma[i] + beta[i]  =  x[i] * (scale*gamma[i]) + beta[i] */
INLINE void vec_affine(const float * RESTRICT x, float scale, const float * RESTRICT gamma,
                       const float * RESTRICT beta, float * RESTRICT y, int N) {
    int i;
    __m256 vs = _mm256_set1_ps(scale);
    for (i = 0; i < N - 7; i += 8) {
        __m256 X = _mm256_load_ps(&x[i]);
        __m256 G = _mm256_load_ps(&gamma[i]);
        __m256 B = _mm256_load_ps(&beta[i]);
        _mm256_store_ps(&y[i], _mm256_fmadd_ps(_mm256_mul_ps(X, vs), G, B));
    }
    for (; i < N; i++) y[i] = x[i] * scale * gamma[i] + beta[i];
}

INLINE void vec_set(float* RESTRICT c, const float val, const int n) {
    int i;
    __m256 vs = _mm256_set1_ps(val);
    for (i = 0; i < n - 7; i += 8)
        _mm256_store_ps(&c[i], vs);
    for (; i < n; i++) c[i] = val;
}

/* ===== Accumulation ops ===== */

INLINE void vec_scaled_acc(const float* RESTRICT a, const float scale, float* RESTRICT c, const int n) {
    int i;
    __m256 vs = _mm256_set1_ps(scale);
    for (i = 0; i < n - 7; i += 8) {
        __m256 va = _mm256_load_ps(&a[i]);
        __m256 vc = _mm256_load_ps(&c[i]);
        _mm256_store_ps(&c[i], _mm256_fmadd_ps(vs, va, vc));
    }
    for (; i < n; i++) c[i] += scale * a[i];
}

INLINE void vec_mul_accum(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n - 7; i += 8) {
        __m256 va = _mm256_load_ps(&a[i]);
        __m256 vb = _mm256_load_ps(&b[i]);
        __m256 vc = _mm256_load_ps(&c[i]);
        _mm256_store_ps(&c[i], _mm256_fmadd_ps(va, vb, vc));
    }
    for (; i < n; i++) c[i] += a[i] * b[i];
}

INLINE void vec_accum(const float* RESTRICT a, float* RESTRICT c, const int n) {
    int i;
    for (i = 0; i < n - 7; i += 8) {
        __m256 va = _mm256_load_ps(&a[i]);
        __m256 vc = _mm256_load_ps(&c[i]);
        _mm256_store_ps(&c[i], _mm256_add_ps(va, vc));
    }
    for (; i < n; i++) c[i] += a[i];
}

/* ===== Reduction ops ===== */

INLINE float vec_sum(const float* RESTRICT a, const int n) {
    int i;
    __m256 sum = _mm256_setzero_ps();
    for (i = 0; i < n - 7; i += 8) {
        __m256 va = _mm256_load_ps(&a[i]);
        sum = _mm256_add_ps(sum, va);
    }
    /* Horizontal sum of 8 floats */
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 lo = _mm256_extractf128_ps(sum, 0);
    __m128 s = _mm_add_ps(hi, lo);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float result = _mm_cvtss_f32(s);
    for (; i < n; i++) result += a[i];
    return result;
}

INLINE float vec_dot(const float* RESTRICT a, const float* RESTRICT b, const int n) {
    int i;
    __m256 sum = _mm256_setzero_ps();
    for (i = 0; i < n - 7; i += 8) {
        __m256 va = _mm256_load_ps(&a[i]);
        __m256 vb = _mm256_load_ps(&b[i]);
        sum = _mm256_fmadd_ps(va, vb, sum);
    }
    /* Horizontal sum of 8 floats */
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 lo = _mm256_extractf128_ps(sum, 0);
    __m128 s = _mm_add_ps(hi, lo);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float result = _mm_cvtss_f32(s);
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

    __m256 vsum = _mm256_setzero_ps();
    float sum;
    __m256 vmax = _mm256_set1_ps(max_val);
    /* Pass 1: exp(x - max) + accumulate sum */
    for (i = 0; i < n - 7; i += 8) {
        __m256 X = _mm256_sub_ps(_mm256_load_ps(&x[i]), vmax);
        __m256 Y = exp8_approx(X);
        _mm256_store_ps(&x[i], Y);
        vsum = _mm256_add_ps(vsum, Y);
    }
    /* Horizontal sum */
    {
        __m256 vhi = _mm256_permute2f128_ps(vsum, vsum, 1);
        vsum = _mm256_add_ps(vsum, vhi);
        vsum = _mm256_hadd_ps(vsum, vsum);
        vsum = _mm256_hadd_ps(vsum, vsum);
    }
    sum = _mm256_cvtss_f32(vsum);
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
      __m256 y0, y1;
      y0 = _mm256_load_ps(&out[i]);
      y1 = _mm256_load_ps(&out[i + 8]);
      for (j = 0; j < cols; j++) {
         __m256 xj = _mm256_broadcast_ss(&x[j]);
         __m256 w0 = _mm256_load_ps(&weights[j*col_stride + i]);
         __m256 w1 = _mm256_load_ps(&weights[j*col_stride + i + 8]);
         y0 = _mm256_fmadd_ps(w0, xj, y0);
         y1 = _mm256_fmadd_ps(w1, xj, y1);
      }
      _mm256_store_ps(&out[i], y0);
      _mm256_store_ps(&out[i + 8], y1);
   }
}

/* Sparse sgemv: 8x4 block-structured, AVX2 SIMD version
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
      __m256 y0;
      y0 = _mm256_load_ps(&out[i * 8]);
      cols = *idx++;
      for (j = 0; j < cols; j++) {
         int col_block = *idx++;
         const float *x_block = &x[col_block * 4];
         __m256 w0, w1, w2, w3, xj;
         w0 = _mm256_load_ps(&w[0]);
         w1 = _mm256_load_ps(&w[8]);
         w2 = _mm256_load_ps(&w[16]);
         w3 = _mm256_load_ps(&w[24]);
         xj = _mm256_broadcast_ss(&x_block[0]);
         y0 = _mm256_fmadd_ps(w0, xj, y0);
         xj = _mm256_broadcast_ss(&x_block[1]);
         y0 = _mm256_fmadd_ps(w1, xj, y0);
         xj = _mm256_broadcast_ss(&x_block[2]);
         y0 = _mm256_fmadd_ps(w2, xj, y0);
         xj = _mm256_broadcast_ss(&x_block[3]);
         y0 = _mm256_fmadd_ps(w3, xj, y0);
         w += 32;
      }
      _mm256_store_ps(&out[i * 8], y0);
   }
}

/* ===== Search ===== */

/* Argmax: return index of maximum value in x[0..N-1] */
INLINE int vec_argmax(const float * RESTRICT x, int N) {
    int i, best = 0;
    float best_val = x[0];
    if (N >= 8) {
        __m256 vmax = _mm256_loadu_ps(x);
        for (i = 8; i + 8 <= N; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            vmax = _mm256_max_ps(vmax, v);
        }
        /* horizontal max */
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 m = _mm_max_ps(lo, hi);
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        best_val = _mm_cvtss_f32(m);
        /* find index of best_val (scan all elements once) */
        for (i = 0; i < N; i++) {
            if (x[i] == best_val) { best = i; break; }
        }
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

#endif /* VEC_AVX_H */
