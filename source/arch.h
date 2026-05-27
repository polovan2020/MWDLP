#ifndef ARCH_H
#define ARCH_H

/* Standard includes */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__cplusplus)
extern "C" {
#endif

/* ======================================================================
 * Compiler detection
 * ====================================================================== */

#if defined(_MSC_VER)
#  define COMPILER_MSVC 1
#elif defined(__MINGW32__) || defined(__MINGW64__)
#  define COMPILER_MINGW 1
#elif defined(__GNUC__)
#  define COMPILER_GCC 1
#elif defined(__clang__)
#  define COMPILER_CLANG 1
#else
#  define COMPILER_UNKNOWN 1
#endif

/* ======================================================================
 * INLINE and RESTRICT
 * ====================================================================== */

#if defined(COMPILER_MSVC)
#  define INLINE    static __inline
#  define RESTRICT  __restrict
#elif defined(COMPILER_MINGW) || defined(COMPILER_GCC) || defined(COMPILER_CLANG)
#  define INLINE    static inline
#  define RESTRICT  __restrict__
#else
#  define INLINE    static inline
#  define RESTRICT
#endif

/* ======================================================================
 * ALIGN64: declare variables/arrays with 64-byte alignment
 * Must be placed BEFORE the type:  ALIGN64 float buf[N];
 * ====================================================================== */

#if defined(COMPILER_MSVC)
#  define ALIGN64 __declspec(align(64))
#elif defined(COMPILER_MINGW) || defined(COMPILER_GCC) || defined(COMPILER_CLANG)
#  define ALIGN64 __attribute__((aligned(64)))
#else
#  define ALIGN64 alignas(64)
#endif

/* ======================================================================
 * ALIGNED_ALLOC / ALIGNED_FREE: dynamic 64-byte aligned memory
 * Size is rounded up to a multiple of 64 as required by aligned_alloc.
 * ====================================================================== */

#if defined(COMPILER_MSVC) || defined(COMPILER_MINGW)
#  include <malloc.h>
#  define ALIGNED_ALLOC(size) _aligned_malloc(((size) + 63) & ~(size_t)63, 64)
#  define ALIGNED_FREE(ptr)   _aligned_free(ptr)

#elif defined(COMPILER_GCC) || defined(COMPILER_CLANG)
INLINE void* aligned_alloc_posix(size_t size) {
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64, ((size) + 63) & ~(size_t)63) != 0) return NULL;
    return ptr;
}
#  define ALIGNED_ALLOC(size) aligned_alloc_posix((size))
#  define ALIGNED_FREE(ptr)   free(ptr)

#else
#  define ALIGNED_ALLOC(size) aligned_alloc(64, ((size) + 63) & ~(size_t)63)
#  define ALIGNED_FREE(ptr)   free(ptr)
#endif

/* ======================================================================
 * Utility macros
 * ====================================================================== */

#define IMIN(a,b) ((a) < (b) ? (a) : (b))
#define IMAX(a,b) ((a) > (b) ? (a) : (b))
#ifndef MIN
#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) (((a) > (b)) ? (a) : (b))
#endif

/* Pad size up to next multiple of 16 (for sgemv_accum16) */
#define PAD16(x) (((x) + 15) & ~15)

/* ======================================================================
 * Memory copy/set macros
 * ====================================================================== */

#define RNN_COPY(dst, src, n) (memcpy((dst), (src), (n)*sizeof(*(dst)) + 0*((dst)-(src)) ))
#define RNN_MOVE(dst, src, n) (memmove((dst), (src), (n)*sizeof(*(dst)) + 0*((dst)-(src)) ))
#define RNN_CLEAR(dst, n)     (memset((dst), 0, (n)*sizeof(*(dst))))

#if defined(__cplusplus)
}
#endif

#endif /* ARCH_H */
