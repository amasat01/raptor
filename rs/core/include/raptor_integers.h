/** The integer types of the IR, generated from the integer table of the contract: never edited by hand. */
#ifndef RAPTOR_INTEGERS_H
#define RAPTOR_INTEGERS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/** One integer dtype of the IR: its width in bits, 1 in is_signed for a signed type, 1 in is_plane for a plane dtype (one that never mixes with another dtype without a cast) and 0 for an index dtype. */
typedef struct {
  uint32_t bits; /**< The width in bits. */
  int32_t is_signed; /**< 1 for a signed type, 0 for an unsigned one. */
  int32_t is_plane; /**< 1 for a plane dtype, 0 for an index dtype. */
} rx_integer_row;

/** 0 and *row filled for an integer dtype; 1 for any other dtype name, a null name or a null row (row untouched). */
int rx_integer(const char* dtype, rx_integer_row* row);

#ifdef __cplusplus
}
#endif

/** The width in bits of the dtype i32. */
#define RAPTOR_I32_BITS 32
/** The width in bits of the dtype i64. */
#define RAPTOR_I64_BITS 64
/** The width in bits of the dtype int32. */
#define RAPTOR_INT32_BITS 32
/** The width in bits of the dtype uint32. */
#define RAPTOR_UINT32_BITS 32
/** The width in bits of the dtype uint64. */
#define RAPTOR_UINT64_BITS 64
/** The C type of the dtype i32. */
typedef int32_t raptor_i32;
/** The C type of the dtype i64. */
typedef int64_t raptor_i64;
/** The C type of the dtype int32. */
typedef int32_t raptor_int32;
/** The C type of the dtype uint32. */
typedef uint32_t raptor_uint32;
/** The C type of the dtype uint64. */
typedef uint64_t raptor_uint64;

/** The width in bits of raptor_address_t, 32 unless the including unit defines it as 64 before this header. */
#ifndef RAPTOR_ADDRESS_BITS
#define RAPTOR_ADDRESS_BITS 32
#endif
/** The unsigned type that holds an element address or count: RAPTOR_ADDRESS_BITS wide. */
#if RAPTOR_ADDRESS_BITS == 32
typedef uint32_t raptor_address_t;
#elif RAPTOR_ADDRESS_BITS == 64
/** The unsigned type that holds an element address or count when RAPTOR_ADDRESS_BITS is 64: 64 bits wide. */
typedef uint64_t raptor_address_t;
#else
#error "RAPTOR_ADDRESS_BITS is 32 or 64"
#endif
/** The size in bytes of raptor_address_t. */
#define RAPTOR_ADDRESS_BYTES (RAPTOR_ADDRESS_BITS / 8)

#endif
