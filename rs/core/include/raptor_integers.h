/* The integer types of the IR, generated from the integer table of the contract: never edited by hand. */
#ifndef RAPTOR_INTEGERS_H
#define RAPTOR_INTEGERS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  uint32_t bits;
  int32_t is_signed;
  int32_t is_plane;
} rx_integer_row;

/* 0 and *row filled for an integer dtype; 1 for any other dtype name, a null name or a null row (row untouched). */
int rx_integer(const char* dtype, rx_integer_row* row);

#ifdef __cplusplus
}
#endif

#define RAPTOR_I32_BITS 32
#define RAPTOR_I64_BITS 64
#define RAPTOR_INT32_BITS 32
#define RAPTOR_UINT32_BITS 32
#define RAPTOR_UINT64_BITS 64
typedef int32_t raptor_i32;
typedef int64_t raptor_i64;
typedef int32_t raptor_int32;
typedef uint32_t raptor_uint32;
typedef uint64_t raptor_uint64;

#ifndef RAPTOR_ADDRESS_BITS
#define RAPTOR_ADDRESS_BITS 32
#endif
#if RAPTOR_ADDRESS_BITS == 32
typedef uint32_t raptor_address_t;
#elif RAPTOR_ADDRESS_BITS == 64
typedef uint64_t raptor_address_t;
#else
#error "RAPTOR_ADDRESS_BITS is 32 or 64"
#endif
#define RAPTOR_ADDRESS_BYTES (RAPTOR_ADDRESS_BITS / 8)

#endif
