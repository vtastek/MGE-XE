//--------------------------------------
// Generated from Forge Shading Language
//--------------------------------------

#define DIRECT3D12
#define DIRECT3D12
#define STAGE_FRAG
/*
* Copyright (c) 2017-2025 The Forge Interactive Inc.
*
* This file is part of The-Forge
* (see https://github.com/ConfettiFX/The-Forge).
*
* Licensed to the Apache Software Foundation (ASF) under one
* or more contributor license agreements.  See the NOTICE file
* distributed with this work for additional information
* regarding copyright ownership.  The ASF licenses this file
* to you under the Apache License, Version 2.0 (the
* "License"); you may not use this file except in compliance
* with the License.  You may obtain a copy of the License at
*
*   http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing,
* software distributed under the License is distributed on an
* "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
* KIND, either express or implied.  See the License for the
* specific language governing permissions and limitations
* under the License.
*/

#ifndef _D3D_H
#define _D3D_H

#define UINT_MAX 4294967295
#define FLT_MAX  3.402823466e+38F

inline float2 f2(float x) { return float2(x, x); }
#if !defined(DIRECT3D12)
inline float2 f2(bool x) { return float2(x, x); }
inline float2 f2(int x) { return float2(x, x); }
inline float2 f2(uint x) { return float2(x, x); }
#endif

#define packed_float3 float3

#define f4(X) float4(X,X,X,X)
#define f3(X) float3(X,X,X)
// #define f2(X) float2(X,X)
#define u4(X)  uint4(X,X,X,X)
#define u3(X)  uint3(X,X,X)
#define u2(X)  uint2(X,X)
#define i4(X)   int4(X,X,X,X)
#define i3(X)   int3(X,X,X)
#define i2(X)   int2(X,X)

#define h4(X)  half4(X,X,X,X)

#define short4 int4
#define short3 int3
#define short2 int2
#define short  int

#define ushort4 uint4
#define ushort3 uint3
#define ushort2 uint2
#define ushort  uint

#if !defined(DIRECT3D12) 
#define min16float half
#define min16float2 half2
#define min16float3 half3
#define min16float4 half4
#endif


/* Matrix */

// float3x3 f3x3(float4x4 X) { return (float3x3)X; }

#define to_f3x3(M) ((float3x3)M)

// #define f2x3 float3x2
// #define f3x2 float2x3

#define f2x2 float2x2
#define f2x3 float3x2
#define f2x4 float4x2
#define f3x2 float2x3
#define f3x3 float3x3
#define f3x4 float4x3
#define f4x2 float2x4
#define f4x3 float3x4
#define f4x4 float4x4

#define make_f2x2_cols(C0, C1) transpose(f2x2(C0, C1))
#define make_f2x2_rows(R0, R1) f2x2(R0, R1)
#define make_f2x2_col_elems(E00, E01, E10, E11) f2x2(E00, E10, E01, E11)
#define make_f2x3_cols(C0, C1) transpose(f3x2(C0, C1))
#define make_f2x3_rows(R0, R1, R2) f2x3(R0, R1, R2)
#define make_f2x3_col_elems(E00, E01, E10, E11, E20, E21) f2x3(E00, E10, E20, E01, E11, E21)

#define make_f3x3_row_elems  f3x3

inline f3x2 make_f3x2_cols(float2 c0, float2 c1, float2 c2)
{ return transpose(f2x3(c0, c1, c2)); }
// TODO: add all the others

#define make_f3x3_cols(C0, C1, C2) transpose(float3x3(C0, C1, C2))
inline f3x3 make_f3x3_rows(float3 r0, float3 r1, float3 r2)
{ return f3x3(r0, r1, r2); }

#define make_f4x4_col_elems(E00, E01, E02, E03, E10, E11, E12, E13, E20, E21, E22, E23, E30, E31, E32, E33) \
    f4x4(E00, E10, E20, E30, E01, E11, E21, E31, E02, E12, E22, E32, E03, E13, E23, E33)
#define make_f4x4_row_elems f4x4
#define make_f4x4_cols(C0, C1, C2, C3) transpose(f4x4(C0, C1, C2, C3))

inline f4x4 Identity()
{
    return make_f4x4_row_elems(
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    );
}

inline void setElem(inout f4x4 M, int i, int j, float val) { M[j][i] = val; }
inline float getElem(f4x4 M, int i, int j) { return M[j][i]; }

inline float4 getCol(in f4x4 M, const uint i) { return float4(M[0][i], M[1][i], M[2][i], M[3][i]); }
inline float3 getCol(in f4x3 M, const uint i) { return float3(M[0][i], M[1][i], M[2][i]); }
inline float2 getCol(in f4x2 M, const uint i) { return float2(M[0][i], M[1][i]); }

inline float4 getCol(in f3x4 M, const uint i) { return float4(M[0][i], M[1][i], M[2][i], M[3][i]); }
inline float3 getCol(in f3x3 M, const uint i) { return float3(M[0][i], M[1][i], M[2][i]); }
inline float2 getCol(in f3x2 M, const uint i) { return float2(M[0][i], M[1][i]); }

inline float4 getCol(in f2x4 M, const uint i) { return float4(M[0][i], M[1][i], M[2][i], M[3][i]); }
inline float3 getCol(in f2x3 M, const uint i) { return float3(M[0][i], M[1][i], M[2][i]); }
inline float2 getCol(in f2x2 M, const uint i) { return float2(M[0][i], M[1][i]); }

#define getCol0(M) getCol(M, 0)
#define getCol1(M) getCol(M, 1)
#define getCol2(M) getCol(M, 2)
#define getCol3(M) getCol(M, 3)

#define getRow(M, I) (M)[I]
#define getRow0(M) getRow(M, 0)
#define getRow1(M) getRow(M, 1)
#define getRow2(M) getRow(M, 2)
#define getRow3(M) getRow(M, 3)


inline f4x4 setCol(inout f4x4 M, in float4 col, const uint i) { M[0][i] = col[0]; M[1][i] = col[1]; M[2][i] = col[2]; M[3][i] = col[3]; return M; }
inline f4x3 setCol(inout f4x3 M, in float3 col, const uint i) { M[0][i] = col[0]; M[1][i] = col[1]; M[2][i] = col[2];; return M; }
inline f4x2 setCol(inout f4x2 M, in float2 col, const uint i) { M[0][i] = col[0]; M[1][i] = col[1]; return M; }

inline f3x4 setCol(inout f3x4 M, in float4 col, const uint i) { M[0][i] = col[0]; M[1][i] = col[1]; M[2][i] = col[2]; M[3][i] = col[3]; return M; }
inline f3x3 setCol(inout f3x3 M, in float3 col, const uint i) { M[0][i] = col[0]; M[1][i] = col[1]; M[2][i] = col[2];; return M; }
inline f3x2 setCol(inout f3x2 M, in float2 col, const uint i) { M[0][i] = col[0]; M[1][i] = col[1]; return M; }

inline f2x4 setCol(inout f2x4 M, in float4 col, const uint i) { M[0][i] = col[0]; M[1][i] = col[1]; M[2][i] = col[2]; M[3][i] = col[3]; return M; }
inline f2x3 setCol(inout f2x3 M, in float3 col, const uint i) { M[0][i] = col[0]; M[1][i] = col[1]; M[2][i] = col[2];; return M; }
inline f2x2 setCol(inout f2x2 M, in float2 col, const uint i) { M[0][i] = col[0]; M[1][i] = col[1]; return M; }

#define setCol0(M, C) setCol(M, C, 0)
#define setCol1(M, C) setCol(M, C, 1)
#define setCol2(M, C) setCol(M, C, 2)
#define setCol3(M, C) setCol(M, C, 3)

f4x4 setRow(inout f4x4 M, in float4 row, const uint i) { M[i] = row; return M; }
f4x3 setRow(inout f4x3 M, in float4 row, const uint i) { M[i] = row; return M; }
f4x2 setRow(inout f4x2 M, in float4 row, const uint i) { M[i] = row; return M; }

f3x4 setRow(inout f3x4 M, in float3 row, const uint i) { M[i] = row; return M; }
f3x3 setRow(inout f3x3 M, in float3 row, const uint i) { M[i] = row; return M; }
f3x2 setRow(inout f3x2 M, in float3 row, const uint i) { M[i] = row; return M; }

f2x4 setRow(inout f2x4 M, in float2 row, const uint i) { M[i] = row; return M; }
f2x3 setRow(inout f2x3 M, in float2 row, const uint i) { M[i] = row; return M; }
f2x2 setRow(inout f2x2 M, in float2 row, const uint i) { M[i] = row; return M; }

#define setRow0(M, R) setRow(M, R, 0)
#define setRow1(M, R) setRow(M, R, 1)
#define setRow2(M, R) setRow(M, R, 2)
#define setRow3(M, R) setRow(M, R, 3)


// mapping of glsl format qualifiers
#define rgba8 float4

#define VS_MAIN main
#define PS_MAIN main
#define CS_MAIN main
#define TC_MAIN main
#define TE_MAIN main

#ifdef DIRECT3D12
#define FSL_REG(REG_0, REG_1) REG_1
#else
#define FSL_REG(REG_0, REG_1) REG_0
#endif

#ifdef RETURN_TYPE
    #define INIT_MAIN RETURN_TYPE Out
    #define RETURN return Out
#else
    #define INIT_MAIN
    #define RETURN return
#endif

// #if defined(DIRECT3D12) 
//     #define FSL_VertexID(NAME)         uint  NAME : SV_VertexID
//     #define SV_InstanceID(NAME)        uint  NAME : SV_InstanceID
//     #define FSL_GroupID(NAME)          uint3 NAME : SV_GroupID
//     #define FSL_DispatchThreadID(NAME) uint3 NAME : SV_DispatchThreadID
//     #define FSL_GroupThreadID(NAME)    uint3 NAME : SV_GroupThreadID
//     #define FSL_GroupIndex(NAME)       uint  NAME : SV_GroupIndex
//     #define FSL_SampleIndex(NAME)      uint  NAME : SV_SampleIndex
//     #define FSL_PrimitiveID(NAME)      uint  NAME : SV_PrimitiveID
// #endif

#define SV_PointSize NONE

#define packed_float3 float3

#define out_coverage uint

// #define DDX ddx
// #define DDY ddy

// bool greaterThanEqual(float2 a, float b)
// {
//     return all(a >= float2(b, b));
// }
// bool greaterThan(float2 a, float b)
// {
//     return all(a > float2(b, b));
// }

#if defined( ORBIS )
bool2 And(const bool2 a, const bool2 b)
{ return a && b; }
#else
bool2 And(const bool2 a, const bool2 b)
{ return and(a, b); }
#endif

#define _GREATER_THAN(TYPE) \
// bool2 GreaterThan(const TYPE##2 a, const TYPE b) { return a > b; } \
// bool3 GreaterThan(const TYPE##3 a, const TYPE b) { return a > b; } \
// bool4 GreaterThan(const TYPE##4 a, const TYPE b) { return a > b; } \
// bool2 GreaterThan(const TYPE a, const TYPE##2 b) { return a > b; } \
// bool3 GreaterThan(const TYPE a, const TYPE##3 b) { return a > b; } \
// bool4 GreaterThan(const TYPE a, const TYPE##4 b) { return a > b; } 
// _GREATER_THAN(float)
// _GREATER_THAN(int)
// bool4 GreaterThan(const float4 a, const float4 b) { return a > b; }

#define GreaterThan(A, B)      ((A) > (B))
#define GreaterThanEqual(A, B) ((A) >= (B))
#define LessThan(A, B)         ((A) < (B))
#define LessThanEqual(A, B)    ((A) <= (B))

#define AllGreaterThan(X, Y)      all(GreaterThan(X, Y))
#define AllGreaterThanEqual(X, Y) all(GreaterThanEqual(X, Y))
#define AllLessThan(X, Y)         all(LessThan(X, Y))
#define AllLessThanEqual(X, Y)    all(LessThanEqual((X), (Y)))

#define AnyGreaterThan(X, Y)      any(GreaterThan(X, Y))
#define AnyGreaterThanEqual(X, Y) any(GreaterThanEqual(X, Y))
#define AnyLessThan(X, Y)         any(LessThan(X, Y))
#define AnyLessThanEqual(X, Y)    any(LessThanEqual((X), (Y)))

#define select lerp

#define fast_min min
#define fast_max max
#define isordered(X, Y) ( ((X)==(X)) && ((Y)==(Y)) )
#define isunordered(X, Y) (isnan(X) || isnan(Y))

uint extract_bits(uint src, uint off, uint bits) { uint mask = (1u << bits) - 1; return (src >> off) & mask; } // ABfe
// https://docs.microsoft.com/en-us/windows/win32/direct3dhlsl/bfi---sm5---asm-
uint insert_bits(uint src, uint ins, uint off, uint bits)
{ 
    uint bitmask = (((1u << bits)-1) << off) & 0xffffffff;
    return ((ins << off) & bitmask) | (src & ~bitmask);
} // ABfiM

#define Equal(X, Y) ((X) == (Y))

#define row_major(X) X

#if defined(ORBIS)
#define NonUniformResourceIndex(X) (X)
#endif

// #if defined(DIRECT3D12)
//     #define GroupMemoryBarrier GroupMemoryBarrierWithGroupSync
//     #define AllMemoryBarrier AllMemoryBarrierWithGroupSync
// #else
#undef GroupMemoryBarrier
#define GroupMemoryBarrier GroupMemoryBarrierWithGroupSync
#undef AllMemoryBarrier
#define AllMemoryBarrier AllMemoryBarrierWithGroupSync
#undef MemoryBarrier
#define MemoryBarrier DeviceMemoryBarrier
// #endif


#define _DECL_FLOAT_TYPES(EXPR) \
EXPR(half) \
EXPR(half2) \
EXPR(half3) \
EXPR(half4) \
EXPR(float) \
EXPR(float2) \
EXPR(float3) \
EXPR(float4)

#ifndef _DECL_TYPES
#define _DECL_TYPES(EXPR) \
EXPR(int) \
EXPR(int2) \
EXPR(int3) \
EXPR(int4) \
EXPR(uint) \
EXPR(uint2) \
EXPR(uint3) \
EXPR(uint4) \
EXPR(half) \
EXPR(half2) \
EXPR(half3) \
EXPR(half4) \
EXPR(float) \
EXPR(float2) \
EXPR(float3) \
EXPR(float4)
#endif

#define _DECL_SCALAR_TYPES(EXPR) \
EXPR(int) \
EXPR(uint) \
EXPR(half) \
EXPR(float)

#if defined(DIRECT3D12) 
// #define _DECL_AtomicAdd(TYPE) \
// inline void AtomicAdd(inout TYPE dst, TYPE value, out TYPE original_val) \
// { InterlockedAdd(dst, value, original_val); }
// _DECL_AtomicAdd(int)
// _DECL_AtomicAdd(uint)
#define AtomicAdd(DEST, VALUE, ORIGINAL_VALUE) \
    InterlockedAdd(DEST, VALUE, ORIGINAL_VALUE)
	
#define AtomicOr(DEST, VALUE, ORIGINAL_VALUE) \
    InterlockedOr(DEST, VALUE, ORIGINAL_VALUE)

#define AtomicAnd(DEST, VALUE, ORIGINAL_VALUE) \
    InterlockedAnd(DEST, VALUE, ORIGINAL_VALUE)

#define AtomicXor(DEST, VALUE, ORIGINAL_VALUE) \
    InterlockedXor(DEST, VALUE, ORIGINAL_VALUE)
#endif


// #define AtomicStore(DEST, VALUE) \
//     (DEST) = (VALUE)

#define _DECL_AtomicStore(TYPE) \
inline void AtomicStore(inout TYPE dst, TYPE value) \
{ dst = value; }
_DECL_TYPES(_DECL_AtomicStore)

#define AtomicLoad(SRC) \
    SRC

#define AtomicExchange(DEST, VALUE, ORIGINAL_VALUE) \
    InterlockedExchange((DEST), (VALUE), (ORIGINAL_VALUE))
	
#define AtomicCompareExchange(DEST, COMPARE_VALUE, VALUE, ORIGINAL_VALUE) \
    InterlockedCompareExchange((DEST), (COMPARE_VALUE), (VALUE), (ORIGINAL_VALUE))

#if defined(DIRECT3D12) || defined(ORBIS) || defined(PROSPERO)
    #define inout(T) inout T
    #define out(T) out T
    #define in(T) in T
    #define inout_array(T, X) inout T X
    #define out_array(T, X)   out T X
    #define in_array(T, X)    in T X
    #undef groupshared
    #define groupshared(T) inout T
#else
    // fxc macro expansion workaround
    #define inout_float  inout float
    #define inout_float2 inout float2
    #define inout_float3 inout float3
    #define inout_float4 inout float4
    #define inout_uint   inout uint
    #define inout_uint2  inout uint2
    #define inout_uint3  inout uint3
    #define inout_uint4  inout uint4
    #define inout_int    inout int
    #define inout_int2   inout int2
    #define inout_int3   inout int3
    #define inout_int4   inout int4
    #define inout(T)     inout_ ## T

    #define out_float  out float
    #define out_float2 out float2
    #define out_float3 out float3
    #define out_float4 out float4
    #define out_uint   out uint
    #define out_uint2  out uint2
    #define out_uint3  out uint3
    #define out_uint4  out uint4
    #define out_int    out int
    #define out_int2   out int2
    #define out_int3   out int3
    #define out_int4   out int4
    #define out(T)     out_ ## T

    #define in_float  in float
    #define in_float2 in float2
    #define in_float3 in float3
    #define in_float4 in float4
    #define in_uint   in uint
    #define in_uint2  in uint2
    #define in_uint3  in uint3
    #define in_uint4  in uint4
    #define in_int    in int
    #define in_int2   in int2
    #define in_int3   in int3
    #define in_int4   in int4
    #define in(T)     in_ ## T
    
    #define groupshared(T)     inout_ ## T

#endif

#define NUM_THREADS(X, Y, Z) [numthreads(X, Y, Z)]

#define FLAT(X) nointerpolation X
#define CENTROID(X) centroid X

#define STRUCT(NAME) struct NAME

#define DATA(TYPE, NAME, SEM) TYPE NAME : SEM

#define ByteBuffer ByteAddressBuffer
#define RWByteBuffer RWByteAddressBuffer
#define WByteBuffer RWByteAddressBuffer

inline uint LoadByte(ByteBuffer buff, uint address)   { return buff.Load(address);  }
inline uint2 LoadByte2(ByteBuffer buff, uint address) { return buff.Load2(address); }
inline uint3 LoadByte3(ByteBuffer buff, uint address) { return buff.Load3(address); }
inline uint4 LoadByte4(ByteBuffer buff, uint address) { return buff.Load4(address); }

inline uint LoadByte(RWByteBuffer buff, uint address)   { return buff.Load(address);  }
inline uint2 LoadByte2(RWByteBuffer buff, uint address) { return buff.Load2(address); }
inline uint3 LoadByte3(RWByteBuffer buff, uint address) { return buff.Load3(address); }
inline uint4 LoadByte4(RWByteBuffer buff, uint address) { return buff.Load4(address); }

inline void StoreByte(RWByteBuffer buff, uint address, uint val)   { buff.Store(address, val);  }
inline void StoreByte2(RWByteBuffer buff, uint address, uint2 val) { buff.Store2(address, val); }
inline void StoreByte3(RWByteBuffer buff, uint address, uint3 val) { buff.Store3(address, val); }
inline void StoreByte4(RWByteBuffer buff, uint address, uint4 val) { buff.Store4(address, val); }

#define _DECL_SampleLvlTexCube(TYPE) \
inline TYPE SampleLvlTexCube(TextureCube<TYPE> tex, SamplerState smp, float3 p, float l) \
{ return tex.SampleLevel(smp, p, l); }
_DECL_FLOAT_TYPES(_DECL_SampleLvlTexCube)

#define _DECL_SampleLvlTexCubeArray(TYPE) \
inline TYPE SampleLvlTexCubeArray(TextureCubeArray<TYPE> tex, SamplerState smp, float3 p, float l) \
{ return tex.SampleLevel(smp, float4(p, l), 0); }
_DECL_FLOAT_TYPES(_DECL_SampleLvlTexCubeArray)
// _DECL_SampleLvlTexCube(float)
// _DECL_SampleLvlTexCube(float2)
// _DECL_SampleLvlTexCube(float3)
// _DECL_SampleLvlTexCube(float4)

// #define SampleLvlTexCube(NAME, SAMPLER, COORD, LEVEL) NAME.SampleLevel(SAMPLER, COORD, LEVEL)
// #define SampleLvlTex2D(NAME, SAMPLER, COORD, LEVEL) NAME.SampleLevel(SAMPLER, COORD, LEVEL)
#define _DECL_SampleLvlTex2D(TYPE) \
inline TYPE SampleLvlTex2D(Texture2D<TYPE> tex, SamplerState smp, float2 p, float l) \
{ return tex.SampleLevel(smp, p, l); }
_DECL_FLOAT_TYPES(_DECL_SampleLvlTex2D)

// #define SampleLvlTex3D(NAME, SAMPLER, COORD, LEVEL) NAME.SampleLevel(SAMPLER, COORD, LEVEL)
#define _DECL_SampleLvlTex3D(TYPE) \
inline TYPE SampleLvlTex3D(Texture3D<TYPE> tex, SamplerState smp, float3 p, float l) \
{ return tex.SampleLevel(smp, p, l); }
_DECL_FLOAT_TYPES(_DECL_SampleLvlTex3D)

#define _DECL_SampleLvlTex2DArray(TYPE) \
inline TYPE SampleLvlTex2DArray(Texture3D<TYPE> tex, SamplerState smp, float3 p, float l) \
{ return tex.SampleLevel(smp, p, l); }
_DECL_FLOAT_TYPES(_DECL_SampleLvlTex2DArray)

// #define SampleLvlOffsetTex2D(NAME, SAMPLER, COORD, LEVEL, OFFSET) NAME.SampleLevel(SAMPLER, COORD, LEVEL, OFFSET)
#define SampleLvlOffsetTex3D(NAME, SAMPLER, COORD, LEVEL, OFFSET) NAME.SampleLevel(SAMPLER, COORD, LEVEL, OFFSET)

#define _DECL_SampleLvlOffsetTex2D(TYPE) \
inline TYPE SampleLvlOffsetTex2D(Texture2D<TYPE> tex, SamplerState smp, float2 p, float l, int2 o) \
{ return tex.SampleLevel(smp, p, l, o); }
_DECL_FLOAT_TYPES(_DECL_SampleLvlOffsetTex2D)
// _DECL_SampleLvlOffsetTex2D(float)
// _DECL_SampleLvlOffsetTex2D(float2)
// _DECL_SampleLvlOffsetTex2D(float3)
// _DECL_SampleLvlOffsetTex2D(float4)

float4  _to4(in float4  x)  { return x; }
float4  _to4(in float3  x)  { return float4(x, 0); }
float4  _to4(in float2  x)  { return float4(x, 0, 0); }
float4  _to4(in float x)    { return float4(x, 0, 0, 0); }

// #ifdef ORBIS
// #define LoadTex2D(TEX, SMP, P) ((TEX)[P])
// #else
// inline TYPE LoadTex2D(RWTexture2D<TYPE> tex, SamplerState smp, int2 p) { return tex.Load(p); }
// #if 0 && (defined(DIRECT3D12) 
// #define _DECL_LoadTex2D(TYPE) \
// inline TYPE LoadTex2D(Texture2D<TYPE>   tex, SamplerState smp, int2 p) { return tex.Load(int3(p, 0)); } \
// inline TYPE LoadTex2D(RWTexture2D<TYPE> tex, SamplerState smp, int2 p) { return tex[p]; } \
// inline TYPE LoadTex2D(Texture2D<TYPE>   tex, int _, int2 p) { return tex.Load(int3(p, 0)); } \
// inline TYPE LoadTex2D(RWTexture2D<TYPE> tex, int _, int2 p) { return tex[p]; }
// #else
// #define _DECL_LoadTex2D(TYPE) \
// inline TYPE LoadTex2D(Texture2D<TYPE>   tex, SamplerState smp, int2 p) { return tex[p]; } \
// inline TYPE LoadTex2D(RWTexture2D<TYPE> tex, SamplerState smp, int2 p) { return tex[p]; } \
// inline TYPE LoadTex2D(Texture2D<TYPE>   tex, int _, int2 p) { return tex[p]; } \
// inline TYPE LoadTex2D(RWTexture2D<TYPE> tex, int _, int2 p) { return tex[p]; }
// #endif

#define _DECL_LoadTex1D(TYPE) \
inline TYPE LoadTex1D(Texture1D<TYPE>   tex, SamplerState smp, int p, int lod) { return tex.Load(int2(p, lod)); } \
inline TYPE LoadTex1D(Texture1D<TYPE>   tex, int _, int p, int lod) { return tex.Load(int2(p, lod)); } \
inline TYPE LoadRWTex1D(RWTexture1D<TYPE> tex, int p) { return tex[p]; }
_DECL_TYPES(_DECL_LoadTex1D)

#define _DECL_LoadTex2D(TYPE) \
inline TYPE LoadTex2D(Texture2D<TYPE>   tex, SamplerState smp, int2 p, int lod) { return tex.Load(int3(p, lod)); } \
inline TYPE LoadTex2D(Texture2D<TYPE>   tex, int _, int2 p, int lod) { return tex.Load(int3(p, lod)); } \
inline TYPE LoadRWTex2D(RWTexture2D<TYPE> tex, int2 p) { return tex[p]; }
_DECL_TYPES(_DECL_LoadTex2D)

#if defined(DIRECT3D12)
#define _DECL_LoadRasterizerOrderedTexture2D(TYPE) \
inline TYPE LoadRWTex2D(RasterizerOrderedTexture2D<TYPE> tex, int2 p) \
{ return tex[p]; }
_DECL_TYPES(_DECL_LoadRasterizerOrderedTexture2D)
#endif

#define _DECL_LoadTex3D(TYPE) \
inline TYPE LoadTex3D(Texture2DArray<TYPE> tex,     SamplerState smp, int3 p, int lod) { return tex.Load(int4(p, lod)); } \
inline TYPE LoadTex3D(Texture3D<TYPE> tex,          SamplerState smp, int3 p, int lod) { return tex.Load(int4(p, lod)); } \
inline TYPE LoadTex3D(Texture2DArray<TYPE> tex,     int _, int3 p, int lod) { return tex.Load(int4(p, lod)); } \
inline TYPE LoadTex3D(Texture3D<TYPE> tex,          int _, int3 p, int lod) { return tex.Load(int4(p, lod)); } \
inline TYPE LoadRWTex3D(RWTexture3D<TYPE> tex,      int3 p) { return tex[p]; } \
inline TYPE LoadRWTex3D(RWTexture2DArray<TYPE> tex, int3 p) { return tex[p]; }
_DECL_TYPES(_DECL_LoadTex3D)

#define LoadTex2DMS(NAME, SAMPLER, COORD, SMP) NAME.Load(COORD, SMP)
#define LoadTex2DArrayMS(NAME, SAMPLER, COORD, SMP) NAME.Load(COORD, SMP)


#define LoadLvlOffsetTex2D(TEX, SMP, P, L, O) (TEX).Load( int3((P).xy, L), O )

// #define SampleGradTex2D(NAME, SAMPLER, COORD, DX, DY) (NAME).SampleGrad( (SAMPLER), (COORD), (DX), (DY) )
#define _DECL_SampleGradTex2D(TYPE) \
inline TYPE SampleGradTex2D(Texture2D<TYPE> tex, SamplerState smp, float2 p, float2 dx, float2 dy) \
{ return tex.SampleGrad(smp, p, dx, dy); }
_DECL_FLOAT_TYPES(_DECL_SampleGradTex2D)

#define GatherRedTex2D(NAME, SAMPLER, COORD) (NAME).GatherRed( (SAMPLER), (COORD) )
#define GatherRedOffsetTex2D(NAME, SAMPLER, COORD, OFFSET) (NAME).GatherRed( (SAMPLER), (COORD), (OFFSET) )

// #define SampleTexCube(NAME, SAMPLER, COORD) (NAME).Sample( (SAMPLER), (COORD) )

#define _DECL_SampleTexCube(TYPE) \
inline TYPE SampleTexCube(TextureCube<TYPE> tex, SamplerState smp, float3 p) \
{ return tex.Sample(smp, p); }
_DECL_FLOAT_TYPES(_DECL_SampleTexCube)

#define _DECL_SampleTexCubeArray(TYPE) \
inline TYPE SampleTexCubeArray(TextureCubeArray<TYPE> tex, SamplerState smp, float4 p) \
{ return tex.Sample(smp, p); }
_DECL_FLOAT_TYPES(_DECL_SampleTexCubeArray)

#define _DECL_SampleUTexCube(TYPE) \
inline TYPE SampleUTexCube(TextureCube<TYPE> tex, SamplerState smp, float3 p) \
{ return tex.Sample(smp, p); }
_DECL_FLOAT_TYPES(_DECL_SampleUTexCube)

#define _DECL_SampleITexCube(TYPE) \
inline TYPE SampleITexCube(TextureCube<TYPE> tex, SamplerState smp, float3 p) \
{ return tex.Sample(smp, p); }
_DECL_FLOAT_TYPES(_DECL_SampleITexCube)

#define _DECL_SampleTex2D(TYPE) \
inline TYPE SampleTex2D(Texture2D<TYPE> tex, SamplerState smp, float2 p) \
{ return tex.Sample(smp, p); }
_DECL_FLOAT_TYPES(_DECL_SampleTex2D)

#define _DECL_SampleTex1D(TYPE) \
inline TYPE SampleTex1D(Texture1D<TYPE> tex, SamplerState smp, float p) \
{ return tex.Sample(smp, p); }
_DECL_FLOAT_TYPES(_DECL_SampleTex1D)

#define _DECL_SampleTex2DProj(TYPE) \
inline TYPE SampleTex2DProj(Texture2D<TYPE> tex, SamplerState smp, float4 p) \
{ return tex.Sample(smp, p.xy/p.w); }
_DECL_FLOAT_TYPES(_DECL_SampleTex2DProj)

#define _DECL_SampleTex2DArray(TYPE) \
inline TYPE SampleTex2DArray(Texture2DArray<TYPE> tex, SamplerState smp, float3 p) \
{ return tex.Sample(smp, p); }
_DECL_FLOAT_TYPES(_DECL_SampleTex2DArray)


// inline float4 SampleTex2D(Texture2D<float4> tex, SamplerState smp, float2 p)
// { return tex.Sample(smp, p); }

// #define SampleTex1D(NAME, SAMPLER, COORD) NAME.Sample(SAMPLER, COORD)
// #define SampleTex2D SampleTex1D
// #define SampleTex3D SampleTex1D
// #define SampleTex2DArray SampleTex1D

// #define CmpLvl0Tex2D(TEX, SMP, PC) (TEX).SampleCmpLevelZero(SMP, PC.xy, PC.z)

#define _DECL_CompareTex2D(TYPE) \
inline TYPE CompareTex2D(Texture2D<TYPE> tex, SamplerComparisonState smp, float3 p) \
{ return tex.SampleCmpLevelZero(smp, p.xy, p.z); }
_DECL_CompareTex2D(float)

#define _DECL_CompareTex2DProj(TYPE) \
inline float CompareTex2DProj(Texture2D<TYPE> tex, SamplerComparisonState smp, float4 p) \
{ return tex.SampleCmpLevelZero(smp, p.xy/p.w, p.z/p.w); }
_DECL_FLOAT_TYPES(_DECL_CompareTex2DProj)

// inline void Write2D(RWTexture2D<float4> tex, int2 p, float4 val)
// { tex[p] = val; }

#define _DECL_Write2D(TYPE) \
inline void Write2D(RWTexture2D<TYPE> tex, int2 p, TYPE val) \
{ tex[p] = val; }
_DECL_TYPES(_DECL_Write2D)

#if defined(DIRECT3D12)
#define _DECL_WriteRasterizerOrderedTexture2D(TYPE) \
inline void Write2D(RasterizerOrderedTexture2D<TYPE> tex, int2 p, TYPE val) \
{ tex[p] = val; }
_DECL_TYPES(_DECL_WriteRasterizerOrderedTexture2D)
#endif

#define _DECL_Write3D(TYPE) \
inline void Write3D(RWTexture3D<TYPE> tex, int3 p, TYPE val)      { tex[p] = val; } \
inline void Write3D(RWTexture2DArray<TYPE> tex, int3 p, TYPE val) { tex[p] = val; }
_DECL_TYPES(_DECL_Write3D)


#define Load2D(TEX, P) (TEX[(P)])
#define Load3D(TEX, P) (TEX[(P)])


// #define _DECL_Load2D(TYPE) \
// inline TYPE Load2D(Texture2D<TYPE> tex,   SamplerState smp, int2 p) { return tex[p]; }
// _DECL_TYPES(_DECL_Load2D)

// void Write2D(RWTexture2D<float>  dst, int2 coord, float4 val) { dst[coord] = val.x;    }
// void Write2D(RWTexture2D<float2> dst, int2 coord, float4 val) { dst[coord] = val.xy;   }
// void Write2D(RWTexture2D<float3> dst, int2 coord, float4 val) { dst[coord] = val.xyz;  }
// void Write2D(RWTexture2D<float4> dst, int2 coord, float4 val) { dst[coord] = val.xyzw; }

// void Write3D(RWTexture3D<float>  dst, int3 coord, float4 val) { dst[coord] = val.x;    }
// void Write3D(RWTexture3D<float2> dst, int3 coord, float4 val) { dst[coord] = val.xy;   }
// void Write3D(RWTexture3D<float3> dst, int3 coord, float4 val) { dst[coord] = val.xyz;  }
// void Write3D(RWTexture3D<float4> dst, int3 coord, float4 val) { dst[coord] = val.xyzw; }

// void Write3D(RWTexture2DArray<float>  dst, int3 coord, float4 val) { dst[coord] = val.x;    }
// void Write3D(RWTexture2DArray<float2> dst, int3 coord, float4 val) { dst[coord] = val.xy;   }
// void Write3D(RWTexture2DArray<float3> dst, int3 coord, float4 val) { dst[coord] = val.xyz;  }
// void Write3D(RWTexture2DArray<float4> dst, int3 coord, float4 val) { dst[coord] = val.xyzw; }
// void Write3D(RWTexture2DArray<uint>   dst, int3 coord, uint4  val) { dst[coord] = val.x;    }

// #define AtomicMin3D( DST, COORD, VALUE, ORIGINAL_VALUE ) (InterlockedMin((DST)[uint3((COORD).xyz)], (VALUE), (ORIGINAL_VALUE)))
#define _DECL_AtomicMin3D(TYPE) \
inline void AtomicMin3D(RWTexture3D<TYPE> tex, int3 p, TYPE val, out TYPE original_val) \
{ InterlockedMin(tex[p], val, original_val); } \
inline void AtomicMin3D(RWTexture2DArray<TYPE> tex, int3 p, TYPE val, out TYPE original_val) \
{ InterlockedMin(tex[p], val, original_val); }
_DECL_AtomicMin3D(uint)

// #define AtomicMax3D( DST, COORD, VALUE, ORIGINAL_VALUE ) (InterlockedMax((DST)[uint3((COORD).xyz)], (VALUE), (ORIGINAL_VALUE)))
#define _DECL_AtomicMax3D(TYPE) \
inline void AtomicMax3D(RWTexture3D<TYPE> tex, int3 p, TYPE val, out TYPE original_val) \
{ InterlockedMax(tex[p], val, original_val); } \
inline void AtomicMax3D(RWTexture2DArray<TYPE> tex, int3 p, TYPE val, out TYPE original_val) \
{ InterlockedMax(tex[p], val, original_val); }
_DECL_AtomicMax3D(uint)

#define _DECL_AtomicMin2D(TYPE) \
inline void AtomicMin2D(RWTexture2D<TYPE> tex, int2 p, TYPE val, out TYPE original_val) \
{ InterlockedMin(tex[p], val, original_val); }
_DECL_AtomicMin2D(uint)

#define _DECL_AtomicMax2D(TYPE) \
inline void AtomicMax2D(RWTexture2D<TYPE> tex, int2 p, TYPE val, out TYPE original_val) \
{ InterlockedMax(tex[p], val, original_val); }
_DECL_AtomicMax2D(uint)

#if defined(FT_ATOMICS_64)
#define AtomicMinU64(DST, VALUE) InterlockedMin(DST, VALUE)
#define AtomicMaxU64(DST, VALUE) InterlockedMax(DST, VALUE)
#endif

// #define _DECL_AtomicMin2DArray(TYPE) \
// inline void AtomicMin2DArray(RWTexture2DArray<TYPE> tex, int2 p, int layer, TYPE val, out TYPE original_val) \
// { InterlockedMin(tex[int3(p, layer)], val, original_val); }
// _DECL_AtomicMin2DArray(uint)

#if defined(DIRECT3D12)
    #define AtomicMin InterlockedMin
    #define AtomicMax InterlockedMax
#endif

// #ifndef ORBIS
// #if !defined(ORBIS) && !defined(PROSPERO)
// #endif

// #define WRITE2D(NAME, COORD, VAL) NAME[int2(COORD.xy)] = VAL
#define WRITE2D(NAME, COORD, VAL) write2D(NAME, COORD.xy, VAL)
#define WRITE3D(NAME, COORD, VAL) write3D(NAME, COORD.xyz, VAL)

#define UNROLL_N(X) [unroll(X)]
#define UNROLL [unroll]
#define LOOP [loop]
#define FLATTEN [flatten]



#if defined(ORBIS) || defined(PROSPERO)
    #undef Buffer
    #undef RWBuffer
#endif

#define Buffer(TYPE) StructuredBuffer<TYPE>
#define RWBuffer(TYPE) RWStructuredBuffer<TYPE>
#define WBuffer(TYPE) RWStructuredBuffer<TYPE>

#if defined(DIRECT3D12)
#define RWCoherentBuffer(TYPE) globallycoherent RWBuffer(TYPE)
#elif !defined(PROSPERO)
#define RWCoherentBuffer(TYPE) RWBuffer(TYPE)
#endif


#define NO_SAMPLER 0u
#if defined(DIRECT3D12)
inline int2 GetDimensions(RasterizerOrderedTexture2D<uint> t, int _) { uint2 d; t.GetDimensions(d.x, d.y); return d; }
#endif
inline int2 GetDimensions(Texture2D t, int _) { uint2 d; t.GetDimensions(d.x, d.y); return d; }
inline int2 GetDimensions(Texture2D t, SamplerState smp) { return GetDimensions(t, NO_SAMPLER); }
inline int2 GetDimensions(Texture2D<uint> t, int _) { uint2 d; t.GetDimensions(d.x, d.y); return d; }
inline int2 GetDimensions(Texture2D<uint> t, SamplerState smp) { return GetDimensions(t, NO_SAMPLER); }
inline int2 GetDimensions(Texture2D<float> t, int _) { uint2 d; t.GetDimensions(d.x, d.y); return d; }
inline int2 GetDimensions(Texture2D<float> t, SamplerState smp) { return GetDimensions(t, NO_SAMPLER); }
inline int2 GetDimensions(RWTexture2D<uint> t, int _) { uint2 d; t.GetDimensions(d.x, d.y); return d; }
inline int2 GetDimensions(RWTexture2D<uint> t, SamplerState smp) { return GetDimensions(t, NO_SAMPLER); }
inline int2 GetDimensions(RWTexture2D<float> t, int _) { uint2 d; t.GetDimensions(d.x, d.y); return d; }
inline int2 GetDimensions(RWTexture2D<float> t, SamplerState smp) { return GetDimensions(t, NO_SAMPLER); }
inline int2 GetDimensions(RWTexture2D<float4> t, int _) { uint2 d; t.GetDimensions(d.x, d.y); return d; }
inline int2 GetDimensions(RWTexture2D<float4> t, SamplerState smp) { return GetDimensions(t, NO_SAMPLER); }
inline int2 GetDimensions(TextureCube t, int _) { uint2 d; t.GetDimensions(d.x, d.y); return d; }
inline int2 GetDimensions(TextureCube t, SamplerState smp) { return GetDimensions(t, NO_SAMPLER); }

#define GetDimensionsMS(tex, dim) int2 dim; { uint3 d; tex.GetDimensions(d.x, d.y, d.z); dim = int2(d.xy); }
// #define GetDimensions(TEX, SAMPLER) _GetDimensions(TEX)

// int2 GetDimensions(Texture2D t, SamplerState s)
// { uint2 d; t.GetDimensions(d[0], d[1]); return d; }
// int2 GetDimensions(TextureCube t, SamplerState s)
// { uint2 d; t.GetDimensions(d[0], d[1]); return d; }

#define TexCube(ELEM_TYPE) TextureCube<ELEM_TYPE>
#define TexCubeArray(ELEM_TYPE) TextureCubeArray<ELEM_TYPE>

#define Tex1D(ELEM_TYPE) Texture1D<ELEM_TYPE>
#define Tex2D(ELEM_TYPE) Texture2D<ELEM_TYPE>
#define Tex3D(ELEM_TYPE) Texture3D<ELEM_TYPE>

#define Tex2DMS(ELEM_TYPE, SMP_CNT) Texture2DMS<ELEM_TYPE, SMP_CNT>

#define Tex1DArray(ELEM_TYPE) Texture1DArray<ELEM_TYPE>
#define Tex2DArray(ELEM_TYPE) Texture2DArray<ELEM_TYPE>

#define RWTex1D(ELEM_TYPE) RWTexture1D<ELEM_TYPE>
#define RWTex2D(ELEM_TYPE) RWTexture2D<ELEM_TYPE>
#define RWTex3D(ELEM_TYPE) RWTexture3D<ELEM_TYPE>

#define RWTex1DArray(ELEM_TYPE) RWTexture1DArray<ELEM_TYPE>
#define RWTex2DArray(ELEM_TYPE) RWTexture2DArray<ELEM_TYPE>

#define WTex1D RWTex1D
#define WTex2D RWTex2D
#define WTex3D RWTex3D
#define WTex1DArray RWTex1DArray
#define WTex2DArray RWTex2DArray

#define RTex1D RWTex1D
#define RTex2D RWTex2D
#define RTex3D RWTex3D
#define RTex1DArray RWTex1DArray
#define RTex2DArray RWTex2DArray

#ifdef DIRECT3D12
    #define RasterizerOrderedTex2D(ELEM_TYPE, GROUP_INDEX) RasterizerOrderedTexture2D<ELEM_TYPE>
    #define RasterizerOrderedTex2DArray(ELEM_TYPE, GROUP_INDEX) RasterizerOrderedTexture2DArray<ELEM_TYPE>
#elif !defined(PROSPERO)
    #define RasterizerOrderedTex2D(ELEM_TYPE, GROUP_INDEX) RWTex2D(ELEM_TYPE)
    #define RasterizerOrderedTex2DArray(ELEM_TYPE, GROUP_INDEX) RWTex2DArray(ELEM_TYPE)
#endif

#define Depth2D Tex2D
#define Depth2DMS Tex2DMS

#define SHADER_CONSTANT(INDEX, TYPE, NAME, VALUE) const TYPE NAME = VALUE

#define FSL_CONST(TYPE, NAME) static const TYPE NAME
#define STATIC static
#define INLINE inline

#define ToFloat3x3(NAME) ((float3x3) NAME )

#if defined(DIRECT3D12)
    #define CBUFFER(T) ConstantBuffer<T>
#elif defined(ORBIS) || defined(PROSPERO)
    #define CBUFFER(T) T
#else
    #define CBUFFER(T) cbuffer
#endif


#define EARLY_FRAGMENT_TESTS [earlydepthstencil]


// tesselation
#define TESS_VS_SHADER(X)

#define PCF_INIT
#define INPUT_PATCH(T, NC) InputPatch<T, NC>
#define OUTPUT_PATCH(T, NC) OutputPatch<T, NC>
#define FSL_OutputControlPointID(N) uint N : SV_OutputControlPointID
#define PATCH_CONSTANT_FUNC(F) [patchconstantfunc(F)]
#define OUTPUT_CONTROL_POINTS(P) [outputcontrolpoints(P)]
#define MAX_TESS_FACTOR(F) [maxtessfactor(F)]
#define FSL_DomainPartitioning(X, Y) [domain(X)] [partitioning(Y)]
#define FSL_OutputTopology(T) [outputtopology(T)]

#ifdef STAGE_TESE
#define TESS_LAYOUT(D, P, T) \
    [domain(D)]
#endif

#ifdef STAGE_TESC
#define TESS_LAYOUT(D, P, T) \
    [domain(D)] \
    [partitioning(P)] \
    [outputtopology(T)]
#endif

#if defined(DIRECT3D12) 
#define FSL_DomainLocation(N) float3 N : SV_DomainLocation
#else
#define FSL_DomainLocation(N) float2 N : SV_DomainLocation
#endif

#ifdef ENABLE_WAVEOPS

    #define  WaveGetMaxActiveIndex() WaveActiveMax(WaveGetLaneIndex())
	#define	 WaveIsHelperLane()		 IsHelperLane()

    #if !defined(ballot_t)
    #define ballot_t uint4
    #endif

    #if !defined(CountBallot)
    #define CountBallot(B) (countbits((B).x) + countbits((B).y) + countbits((B).z) + countbits((B).w))
    #endif

#endif


#define EnablePSInterlock()
#define BeginPSInterlock()
#define EndPSInterlock()


#ifndef STAGE_VERT
    #define VR_VIEW_ID(VID) (0)
#else
    #define VR_VIEW_ID 0
#endif
#define VR_MULTIVIEW_COUNT 1

#if defined(DIRECT3D12)
#define ADDRESS_MODE_REPEAT TEXTURE_ADDRESS_MODE_WRAP
#define ADDRESS_MODE_MIRROR TEXTURE_ADDRESS_MODE_MIRROR
#define ADDRESS_MODE_CLAMP_TO_EDGE TEXTURE_ADDRESS_MODE_CLAMP
#define ADDRESS_MODE_CLAMP_TO_BORDER TEXTURE_ADDRESS_MODE_BORDER

#define CMP_NEVER COMPARISON_FUNC_NONE
#define CMP_LESS COMPARISON_FUNC_LESS
#define CMP_EQUAL COMPARISON_FUNC_EQUAL
#define CMP_LEQUAL COMPARISON_FUNC_LESS_EQUAL
#define CMP_GREATER COMPARISON_FUNC_GREATER
#define CMP_NOTEQUAL COMPARISON_FUNC_NOT_EQUAL
#define CMP_GEQUAL COMPARISON_FUNC_GREATER_EQUAL
#define CMP_ALWAYS COMPARISON_FUNC_ALWAYS
#endif

#endif // _D3D_H

#line 1 "FSL/shaders.list"
#line 10 "FSL/shaders.list"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
#line 25 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fsl_srt.h"
#line 40 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fsl_srt.h"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/d3d12_srt.h"
#line 41 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fsl_srt.h"
#line 26 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
#line 196 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"

SamplerState gSamplerPointClamp : register( s0 , space100 ) ;
#line 199 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerPointWrap : register( s1 , space100 ) ;
#line 201 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerBilinearClamp : register( s2 , space100 ) ;
#line 203 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerBilinearWrap : register( s3 , space100 ) ;
#line 205 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerTrilinearClamp : register( s4 , space100 ) ;
#line 207 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerTrilinearWrap : register( s5 , space100 ) ;
#line 209 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerPointMirror : register( s6 , space100 ) ;
#line 211 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerPointBorder : register( s7 , space100 ) ;
#line 213 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerTrilinearMirror : register( s8 , space100 ) ;
#line 215 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerTrilinearBorder : register( s9 , space100 ) ;
#line 217 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerAnisotropic : register( s10 , space100 ) ;
#line 237 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerAnisoClampClamp : register( s11 , space100 ) ;
#line 239 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerAnisoClampWrap : register( s12 , space100 ) ;
#line 241 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSamplerAnisoWrapClamp : register( s13 , space100 ) ;
#line 249 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSampler2xWrapWrap : register( s14 , space100 ) ;
#line 251 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSampler2xClampClamp : register( s15 , space100 ) ;
#line 253 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSampler2xClampWrap : register( s16 , space100 ) ;
#line 255 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"
SamplerState gSampler2xWrapClamp : register( s17 , space100 ) ;
#line 258 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/../../../3rdparty/The-Forge/Common_3/Graphics/FSL/defaults.h"

#line 11 "FSL/shaders.list"
#line 506 "FSL/shaders.list"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 31 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
#line 20 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
#line 27 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
STRUCT(ShadowMaskParams)
{
    float4x4 invViewProj;






    float4 screenParams;
    float4 maskParams;
    float4 slotPosRad[ 32 ];
    float4 slotTile[ 32 ];





    float4 biasParams;



    uint4 slotBits;
#line 61 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 slotFlick[ 32 ];










    float4x4 sunViewProj[ 2 ];
#line 86 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 sunParams;


    float4 sunCascadeTexel;
#line 105 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 sunPcf0;







    float4 sunPcf1;







    float4 volFog0;






    float4 volFog1;




    float4 volFog2;






    float4 volFog3;
#line 163 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 volFog4;







    float4 screenAlloc;
#line 183 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 shAr;
    float4 shAg;
    float4 shAb;
#line 198 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 skyParams;










    float4 skyAOMap;
#line 231 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 sunOcc;
#line 247 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 skyAO2;
#line 296 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 toneParams;
#line 310 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterFogCol;
#line 329 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterFogPlane;
#line 346 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterFogLight;
#line 363 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterFogExt;








    float4 waterFogScatter;

    float4 waterFogPhase;









    float4 waterFogPhase2;





    float4 waterFogKd;
#line 427 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 calParams;
#line 446 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 agxCurve;
    float4 agxCurveScale;
    float4 agxLookParams;








    float4 waterFogSun;
#line 473 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterDistort;
#line 487 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCaustic;
#line 526 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCaustic2;
#line 543 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCausticRip;
    float4 waterCausticWake;
#line 564 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCausticDyn;
#line 586 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCaustic3;
#line 601 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCut;
#line 632 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCausticProj;
#line 650 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams;
#line 666 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams2;
#line 679 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams3;
#line 694 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams4;
#line 710 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams5;










    float4 grassParams6;










    float4 grassParams7;
#line 747 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams8;
#line 768 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 maskProf;
#line 786 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 aoBounce;
#line 798 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrParams;
#line 826 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrTerrain;
#line 838 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrTerrainAO;
#line 855 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrStatics;
#line 868 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 terrainTex;
#line 892 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 parallax;
#line 906 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 parallax2;
#line 923 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 parallax3;
#line 940 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 terrainDisp;
#line 953 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 terrainDisp2;





    float4 terrainDisp3;
#line 982 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 terrainMacro;
#line 994 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 terrainMacro2;








    float4 terrainMacro3;
#line 1023 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrShade;
#line 1036 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrShade2;
#line 1051 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 sunny16;









    float4 skyVis;










    float4 skyAOFloor;






    float4 sunNoise;


    float4 weatherState;


    float4 waterFlowMap;
    float4 waterBodyAmp;

    float4 waterFlowParams;

    float4 weatherState2;






    float4 skyAOGround;



    float4 pgiParams0;
    float4 pgiParams1;





    float4 pgiParams2;
    float4 pgiParams3;




    float4 skyHaze0;
    float4 skyHaze1;
    float4 skyHaze2;


    float4 giDebug;





    float4 pgiSpec;







    float4 pgiFine0;
    float4 pgiFine1;
    float4 pgiNearP;



    float4 pgiCapEye;




    float4 apFog0;
    float4 apFog1;



    float4 pgiTrace;





    float4 pgiNearC[8];
    float4 pgiNearCF[2];



    float4 pgiNearLayF[2];

    float4 pgiNearLayP;



    float4 pgiNearO[8];



    float4 pgiVis0;
    float4 pgiVis1;

    float4 pgiVisEye;


    float4 pgiGrid0;



    float4 ddgiR0;
    float4 ddgiR1;


    float4 ddgiR2;


    float4 shadowOrg;




    float4x4 contactVP;
    float4 contactParams;








    float4 apFog2;



    float4 fogMapRow[8];



    float4 apFog3;







    float4 maskCull;


    uint4 slotDynFaces[2];



    float4 slotLight[ 32 ];




    float4 budgetParams;




    float4 slotGobo[ 32  / 2];



    float4 slotDynOff[ 32  / 2];


    uint4 atlasState[2];






    float4 slotPosRadHi[ 32 ];
    float4 slotTileHi[ 32 ];
    float4 slotFlickHi[ 32 ];
    float4 slotLightHi[ 32 ];
    float4 slotGoboHi[ 32  / 2];
    float4 slotDynOffHi[ 32  / 2];
    uint4 slotDynFacesHi[2];
    uint4 slotBitsHi;
    uint4 laneReq[2];






    float4 rainBox;
    float4 rainEye;
    float4 rainFall[4];
    float4 rainVel;
    float4 rainCam;
    float4 rainAhead;
    float4 rainLook;
    float4 rainMapShift;
    float4x4 rainMap;


    float4 boltFoot;
    float4 boltTop;
    float4 boltLook;




    float4x4 giSunVP[2];
    float4 giSunInfo[2];



    float4 ownLean;
#line 1288
};
#line 21 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
#line 27 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyview.h.fsl"
#line 35 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyview.h.fsl"
STRUCT(SkyViewData)
{



    float4x4 invViewProj;
#line 56 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyview.h.fsl"
    float4 radiance;










    float4 sunDirW;







    float4 params;
#line 90 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyview.h.fsl"
    float4 sunDisc;
#line 118 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyview.h.fsl"
    float4 elemRadiance;
#line 119
};
#line 28 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
#line 35 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosparams.h.fsl"
#line 16 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosparams.h.fsl"
STRUCT(AtmosphereParams)
{
    float4 rayleigh;
    float4 mieSca;
    float4 mieExt;

    float4 ozone;

    float4 profGeom;


    float4 planet;
    float4 sunDir;
    float4 solar;
    float4 moonDir;
    float4 nightP;




    float4 marchP;

    float4 lutDims;
    float4 lutDims2;
#line 58 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosparams.h.fsl"
    float4 cloud;
#line 75 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosparams.h.fsl"
    float4 deckMsA;
    float4 deckMsB;
#line 107 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosparams.h.fsl"
    float4 deckMix;



    float4 glowClear;
    float4 glowDeck;
#line 113
};
#line 36 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
#line 83 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
STRUCT(FrameData)
{
    float4x4 viewProj;



    float4 sunDir;
    float4 sunCol;
    float4 ambCol;
    float4 fogColNear;
    float4 fogParams;
    float4 eyePos;


    float4 debugParams;



    float4 dbgScales;








    float4 lodParams;

    float4 lodSunAmb;




    float4 lodEye;




    float4 skyParams;






    float4 gReflWaterClip;










    float4 skyZenith;



    float4 atlasDbg;



    float4 alphaParams;
#line 160 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
    float4 timeParams;






    float4 uvOffsets[8];






    float4 froxelDims;
#line 196 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
    float4 froxelZ;
#line 210 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
    float4 alphaShadowParams;
#line 211
};

STRUCT(BatchData)
{
    float4x4 worlds[ 1024 ];
#line 216
};
#line 237 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
STRUCT(LightData)
{
    float4 lightParams;
    float4 lights[ 512  * 3];









    float4 froxelDimsNear;
    float4 froxelZNear;




    float4 goboNear[ 512  / 2];
#line 257
};

        CBUFFER(FrameData) gFrameData :  register(b0,space1);





        Tex2D(float4) gAO :  register(t1,space1);
#line 293 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2DArray(float4) gWaterNormalVol :  register(t2,space1);
        Tex2D(float4) gRefractColor :  register(t3,space1);
        Tex2D(float4) gSceneLinDepth :  register(t4,space1);
        Tex2D(float4) gReflectColor :  register(t5,space1);






        Tex2D(uint4) gShadowMask :  register(t6,space1);


        Tex2D(uint4) gShadowMask2 :  register(t7,space1);




        Tex2D(float) gShadowAtlas :  register(t8,space1);




        Tex2D(float4) gSunMoments :  register(t9,space1);





        Tex2D(float) gSunDepth :  register(t10,space1);





        Buffer(uint) gFroxelMask :  register(t11,space1);







        Buffer(uint) gFroxelMaskNear :  register(t12,space1);






        Buffer(float4) gUVAnim :  register(t13,space1);








        CBUFFER(ShadowMaskParams) gShadowParams :  register(b14,space1);








        Buffer(uint4) gAlphaStages :  register(t15,space1);









        Buffer(uint) gTerrainHeights :  register(t16,space1);
        Buffer(uint) gTerrainColor :  register(t17,space1);









        Buffer(uint) gTerrainTex :  register(t18,space1);
        Buffer(uint) gTerrainCellGrid :  register(t19,space1);





        Tex2DArray(float4) gTerrainArrays[ 32 ] :  register(t20,space1);










        Tex2D(float) gSkyHeight :  register(t52,space1);







        Tex2D(float) gSunOcc :  register(t53,space1);
#line 427 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gSkyColor :  register(t54,space1);
#line 440 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gReflectMips :  register(t55,space1);
#line 463 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2DArray(float) gWaterSlopeVar :  register(t56,space1);
#line 480 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float) gReflectDepth :  register(t57,space1);









        Tex2D(float4) gRippleField :  register(t58,space1);






        Tex2D(float4) gWakeField :  register(t59,space1);
#line 520 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gPortalGate :  register(t60,space1);
#line 541 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2DArray(float) gCausticField :  register(t61,space1);
#line 555 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gGrassCrush :  register(t62,space1);
#line 568 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gAtmosSkyView :  register(t63,space1);





        Tex2D(float4) gAtmosTransmittance :  register(t64,space1);






        CBUFFER(AtmosphereParams) gAtmosParams :  register(b65,space1);
#line 600 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float2) gMotionVectors :  register(t66,space1);





        Tex2D(float) gReactiveMask :  register(t67,space1);








        Tex2D(float4) gAtmosSkyViewClear :  register(t68,space1);
#line 642 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Buffer(uint) gTerrainParamTex :  register(t69,space1);
        Tex2DArray(float4) gTerrainParamArrays[ 32 ] :  register(t70,space1);
#line 672 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Buffer(uint) gStaticsParamSlot :  register(t102,space1);
        Tex2DArray(float4) gStaticsParamArrays[ 48 ] :  register(t103,space1);





        Tex2DArray(float) gGoboArray :  register(t151,space1);






        Tex2D(float4) gSkyVisScreen :  register(t152,space1);
#line 699 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Depth2D(float) gSceneDepthMS :  register(t153,space1);





        Tex2D(float4) gGiField :  register(t154,space1);



        Tex2D(float4) gWaterBodies :  register(t155,space1);

        Tex2D(float4) gWaterFlow :  register(t156,space1);




        Tex2D(float4) gSwField :  register(t157,space1);




        Tex2D(float) gSkyHeightLow :  register(t158,space1);




        Tex2DArray(float4) gPgiSH :  register(t159,space1);



        Tex2D(uint4) gPgiGBufView :  register(t160,space1);


        Tex2D(float4) gPgiPeekView :  register(t161,space1);



        Tex2DArray(float4) gPgiVol :  register(t162,space1);

        Tex2D(float4) gPgiLitView :  register(t163,space1);





        Tex2D(float2) gEnvBRDF :  register(t164,space1);





        TexCube(float4) gPgiWorldCube :  register(t165,space1);




        TexCubeArray(float4) gPgiNearCubes :  register(t166,space1);



        TexCubeArray(float4) gPgiNearLay :  register(t167,space1);
        TexCubeArray(float) gPgiNearLayD :  register(t168,space1);




        Tex2D(float4) gSkyVisEye :  register(t169,space1);





        Tex2D(float4) gAtmosAerial :  register(t170,space1);





        Tex2D(float4) gSpecVis :  register(t171,space1);



        Tex2D(float4) gLocalVis :  register(t172,space1);


        Tex2D(float4) gLocalDir :  register(t173,space1);



        Tex2D(float2) gSpecVisUv :  register(t174,space1);
        Tex2D(float4) gSpecVisColorPyr :  register(t175,space1);




        Tex2D(float2) gPgiVisAtlas :  register(t176,space1);
        Tex2DArray(uint4) gPgiVisList :  register(t177,space1);
        Buffer(float4) gPgiVisProbes :  register(t178,space1);

        Tex2DArray(float) gPgiVisR :  register(t179,space1);


        Buffer(uint) gPgiGridMap :  register(t180,space1);



        Buffer(uint) gPgiSideCell :  register(t181,space1);



        Buffer(float4) gPgiDdgiProbeV :  register(t182,space1);
        Tex2D(float4) gPgiDdgiIrrV :  register(t183,space1);
        Tex2D(float2) gPgiDdgiDistV :  register(t184,space1);



        Tex2DArray(uint) gPgiWallV :  register(t185,space1);

        Tex2DArray(uint) gPgiWallDistV :  register(t186,space1);

        Tex2DArray(float4) gPgiFlowV :  register(t187,space1);



        Tex2D(uint4) gPgiSideRes0 :  register(t188,space1);
        Tex2D(uint4) gPgiSideRes1 :  register(t189,space1);
        Tex2D(float4) gPgiSideResM :  register(t190,space1);
        Tex2D(uint4) gPgiSideRes2 :  register(t191,space1);
        Tex2D(uint4) gPgiSideRes3 :  register(t192,space1);










        Tex2D(float4) gAddGroup :  register(t193,space1);




        Tex2D(float4) gSeaSkyRefl :  register(t194,space1);
        Tex2D(float4) gSeaSkyCol :  register(t195,space1);
        Tex2D(float4) gSeaSkyAir :  register(t196,space1);








        Tex2DArray(float4) gTCacheA[3] :  register(t197,space1);
        Tex2DArray(float4) gTCacheB[3] :  register(t200,space1);
        Tex2DArray(float4) gTCacheC[3] :  register(t203,space1);
        Buffer(uint) gTCacheGrid :  register(t206,space1);




        Tex2D(float4) gSkyStreak :  register(t207,space1);



        Tex2D(float4) gAirSkyTab :  register(t208,space1);


        Tex2D(float) gRainMap :  register(t209,space1);




        CBUFFER(LightData) gLights :  register(b0,space3);










        CBUFFER(LightData) gLightsNear :  register(b1,space3);
#line 901 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gTextures[ 4064 ] :  register(t0,space0);



        Tex2DArray(float4) gStaticsArrays[ 128 ] :  register(t4064,space0);



        Tex2DArray(float4) gFlipArrays[ 16 ] :  register(t4192,space0);


        Buffer(uint) gReflMaskPrefix :  register(t4208,space0);



        RWBuffer(uint) gMipFeedback :  register(u4209,space0);
        CBUFFER(BatchData) gBatch :  register(b0,space2);
#line 932 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        CBUFFER(SkyViewData) gSkyView :  register(b1,space2);
#line 32 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/texsample.h.fsl"
#line 38 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/texsample.h.fsl"
bool isFlipSlot(uint texIdx) { return (texIdx &  0x8000u ) != 0u; }










float4 sampleFlip(uint texIdxIn, uint clampModeIn, float2 uv, bool lowAF)
{
    const uint texIdx = texIdxIn;
    const uint clampMode = clampModeIn &  3u ;
    const uint bucket = (texIdx >> 11u) & ( 16  - 1u);
    const float3 uvw = float3(uv, (float)(texIdx &  0x7FFu ));
    if (lowAF)
    {
        if (clampMode ==  0u ) { return SampleTex2DArray(gFlipArrays[bucket], gSampler2xClampClamp, uvw); }
        if (clampMode ==  1u ) { return SampleTex2DArray(gFlipArrays[bucket], gSampler2xClampWrap, uvw); }
        if (clampMode ==  2u ) { return SampleTex2DArray(gFlipArrays[bucket], gSampler2xWrapClamp, uvw); }
        return SampleTex2DArray(gFlipArrays[bucket], gSampler2xWrapWrap, uvw);
    }
    if (clampMode ==  0u ) { return SampleTex2DArray(gFlipArrays[bucket], gSamplerAnisoClampClamp, uvw); }
    if (clampMode ==  1u ) { return SampleTex2DArray(gFlipArrays[bucket], gSamplerAnisoClampWrap, uvw); }
    if (clampMode ==  2u ) { return SampleTex2DArray(gFlipArrays[bucket], gSamplerAnisoWrapClamp, uvw); }
    return SampleTex2DArray(gFlipArrays[bucket], gSamplerAnisotropic, uvw);
}






float4 sampleBase(uint texIdx, uint clampModeIn, float2 uv, bool lowAF)
{
    const uint clampMode = clampModeIn &  3u ;



    if (isFlipSlot(texIdx)) { return sampleFlip(texIdx, clampMode, uv, lowAF); }
    if (lowAF)
    {
        if (clampMode ==  0u ) { return SampleTex2D(gTextures[texIdx], gSampler2xClampClamp, uv); }
        if (clampMode ==  1u ) { return SampleTex2D(gTextures[texIdx], gSampler2xClampWrap, uv); }
        if (clampMode ==  2u ) { return SampleTex2D(gTextures[texIdx], gSampler2xWrapClamp, uv); }
        return SampleTex2D(gTextures[texIdx], gSampler2xWrapWrap, uv);
    }
    if (clampMode ==  0u ) { return SampleTex2D(gTextures[texIdx], gSamplerAnisoClampClamp, uv); }
    if (clampMode ==  1u ) { return SampleTex2D(gTextures[texIdx], gSamplerAnisoClampWrap, uv); }
    if (clampMode ==  2u ) { return SampleTex2D(gTextures[texIdx], gSamplerAnisoWrapClamp, uv); }
    return SampleTex2D(gTextures[texIdx], gSamplerAnisotropic, uv);
}
#line 115 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/texsample.h.fsl"
float4 sampleFlipGrad(uint texIdx, uint clampModeIn, float2 uv, float2 dx, float2 dy, bool lowAF)
{
    const uint clampMode = clampModeIn &  3u ;
    const uint bucket = (texIdx >> 11u) & ( 16  - 1u);
    const float3 uvw = float3(uv, (float)(texIdx &  0x7FFu ));
    if (lowAF)
    {
        if (clampMode ==  0u ) { return  gFlipArrays[bucket].SampleGrad(gSampler2xClampClamp, uvw, dx, dy) ; }
        if (clampMode ==  1u ) { return  gFlipArrays[bucket].SampleGrad(gSampler2xClampWrap, uvw, dx, dy) ; }
        if (clampMode ==  2u ) { return  gFlipArrays[bucket].SampleGrad(gSampler2xWrapClamp, uvw, dx, dy) ; }
        return  gFlipArrays[bucket].SampleGrad(gSampler2xWrapWrap, uvw, dx, dy) ;
    }
    if (clampMode ==  0u ) { return  gFlipArrays[bucket].SampleGrad(gSamplerAnisoClampClamp, uvw, dx, dy) ; }
    if (clampMode ==  1u ) { return  gFlipArrays[bucket].SampleGrad(gSamplerAnisoClampWrap, uvw, dx, dy) ; }
    if (clampMode ==  2u ) { return  gFlipArrays[bucket].SampleGrad(gSamplerAnisoWrapClamp, uvw, dx, dy) ; }
    return  gFlipArrays[bucket].SampleGrad(gSamplerAnisotropic, uvw, dx, dy) ;
}

float4 sampleBaseGrad(uint texIdx, uint clampModeIn, float2 uv, float2 dx, float2 dy, bool lowAF)
{
    const uint clampMode = clampModeIn &  3u ;
    if (isFlipSlot(texIdx)) { return sampleFlipGrad(texIdx, clampMode, uv, dx, dy, lowAF); }
    if (lowAF)
    {
        if (clampMode ==  0u ) { return SampleGradTex2D(gTextures[texIdx], gSampler2xClampClamp, uv, dx, dy); }
        if (clampMode ==  1u ) { return SampleGradTex2D(gTextures[texIdx], gSampler2xClampWrap, uv, dx, dy); }
        if (clampMode ==  2u ) { return SampleGradTex2D(gTextures[texIdx], gSampler2xWrapClamp, uv, dx, dy); }
        return SampleGradTex2D(gTextures[texIdx], gSampler2xWrapWrap, uv, dx, dy);
    }
    if (clampMode ==  0u ) { return SampleGradTex2D(gTextures[texIdx], gSamplerAnisoClampClamp, uv, dx, dy); }
    if (clampMode ==  1u ) { return SampleGradTex2D(gTextures[texIdx], gSamplerAnisoClampWrap, uv, dx, dy); }
    if (clampMode ==  2u ) { return SampleGradTex2D(gTextures[texIdx], gSamplerAnisoWrapClamp, uv, dx, dy); }
    return SampleGradTex2D(gTextures[texIdx], gSamplerAnisotropic, uv, dx, dy);
}









void mipFeedback(uint texIdx, float2 uv)
{
    if ((((uint)(gFrameData.alphaParams.w + 0.5f)) &  4u ) == 0u) { return; }
    if (texIdx == 0u || isFlipSlot(texIdx) || texIdx >=  4064 ) { return; }
    uint w = 0u, h = 0u;
    gTextures[texIdx].GetDimensions(w, h);
    const float lod = gTextures[texIdx].CalculateLevelOfDetailUnclamped(gSamplerAnisotropic, uv);
    const uint need = (uint)clamp((float)max(w, h) * exp2(-lod), 1.0f, 65535.0f);
    uint prev;
    if (WaveActiveAllEqual(texIdx))
    {
        const uint m = WaveActiveMax(need);
        if (WaveIsFirstLane()) { InterlockedMax(gMipFeedback[texIdx], m, prev); }
    }
    else
    {
        InterlockedMax(gMipFeedback[texIdx], need, prev);
    }
}

bool useLowAF(float alphaRef, bool alphaBlended)
{
    return (gFrameData.alphaParams.y > 0.5f) && (alphaBlended || (alphaRef > 0.0f));
}
#line 33 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
#line 26 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
float4 pbrParamGrad(uint slot, uint clampModeIn, float2 uv, float2 dx, float2 dy)
{
    const uint clampMode = clampModeIn &  3u ;
    if (clampMode ==  0u ) { return SampleGradTex2D(gTextures[slot], gSamplerAnisoClampClamp, uv, dx, dy); }
    if (clampMode ==  1u ) { return SampleGradTex2D(gTextures[slot], gSamplerAnisoClampWrap, uv, dx, dy); }
    if (clampMode ==  2u ) { return SampleGradTex2D(gTextures[slot], gSamplerAnisoWrapClamp, uv, dx, dy); }
    return SampleGradTex2D(gTextures[slot], gSamplerAnisotropic, uv, dx, dy);
}






float pbrHeightLvl(uint slot, bool clampUV, float2 uv, float lvl)
{
    return clampUV ? SampleLvlTex2D(gTextures[slot], gSamplerBilinearClamp, uv, lvl).a
                   : SampleLvlTex2D(gTextures[slot], gSamplerBilinearWrap, uv, lvl).a;
}
#line 56 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
void pbrBSplineW(float2 f, out float2 w0, out float2 w1, out float2 w2, out float2 w3)
{
    const float2 f2 = f * f;
    const float2 f3 = f2 * f;
    const float2 g = 1.0f - f;
    w0 = g * g * g * (1.0f / 6.0f);
    w1 = (3.0f * f3 - 6.0f * f2 + 4.0f) * (1.0f / 6.0f);
    w2 = (-3.0f * f3 + 3.0f * f2 + 3.0f * f + 1.0f) * (1.0f / 6.0f);
    w3 = f3 * (1.0f / 6.0f);
}




void pbrBSplineDW(float2 f, out float2 d0, out float2 d1, out float2 d2, out float2 d3)
{
    const float2 f2 = f * f;
    const float2 g = 1.0f - f;
    d0 = -0.5f * g * g;
    d1 = 1.5f * f2 - 2.0f * f;
    d2 = -1.5f * f2 + f + 0.5f;
    d3 = 0.5f * f2;
}


float pbrHeightBS(uint slot, bool clampUV, float2 uv, float2 size, float lvl)
{
    const float2 coord = uv * size - 0.5f;
    const float2 k = floor(coord);
    float2 w0, w1, w2, w3;
    pbrBSplineW(coord - k, w0, w1, w2, w3);
    const float2 g0 = w0 + w1, g1 = w2 + w3;
    const float2 p0 = (k - 1.0f + w1 / g0 + 0.5f) / size;
    const float2 p1 = (k + 1.0f + w3 / g1 + 0.5f) / size;
    return g0.y * (g0.x * pbrHeightLvl(slot, clampUV, float2(p0.x, p0.y), lvl)
                 + g1.x * pbrHeightLvl(slot, clampUV, float2(p1.x, p0.y), lvl))
         + g1.y * (g0.x * pbrHeightLvl(slot, clampUV, float2(p0.x, p1.y), lvl)
                 + g1.x * pbrHeightLvl(slot, clampUV, float2(p1.x, p1.y), lvl));
}



float2 pbrHeightGradBS(uint slot, bool clampUV, float2 uv, float2 size, float lvl)
{
    const float2 coord = uv * size - 0.5f;
    const float2 k = floor(coord);
    const float2 f = coord - k;
    float2 w0, w1, w2, w3, d0, d1, d2, d3;
    pbrBSplineW(f, w0, w1, w2, w3);
    pbrBSplineDW(f, d0, d1, d2, d3);
    const float2 g0 = w0 + w1, g1 = w2 + w3;
    const float2 e0 = d0 + d1, e1 = d2 + d3;
    const float2 p0 = (k - 1.0f + w1 / g0 + 0.5f) / size;
    const float2 p1 = (k + 1.0f + w3 / g1 + 0.5f) / size;
    const float2 q0 = (k - 1.0f + d1 / e0 + 0.5f) / size;
    const float2 q1 = (k + 1.0f + d3 / e1 + 0.5f) / size;
    const float hx = g0.y * (e0.x * pbrHeightLvl(slot, clampUV, float2(q0.x, p0.y), lvl)
                           + e1.x * pbrHeightLvl(slot, clampUV, float2(q1.x, p0.y), lvl))
                   + g1.y * (e0.x * pbrHeightLvl(slot, clampUV, float2(q0.x, p1.y), lvl)
                           + e1.x * pbrHeightLvl(slot, clampUV, float2(q1.x, p1.y), lvl));
    const float hy = g0.x * (e0.y * pbrHeightLvl(slot, clampUV, float2(p0.x, q0.y), lvl)
                           + e1.y * pbrHeightLvl(slot, clampUV, float2(p0.x, q1.y), lvl))
                   + g1.x * (e0.y * pbrHeightLvl(slot, clampUV, float2(p1.x, q0.y), lvl)
                           + e1.y * pbrHeightLvl(slot, clampUV, float2(p1.x, q1.y), lvl));
    return float2(hx, hy);
}
#line 185 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
float2 pbrHeightGradUV(uint mode, uint slot, uint clampModeIn, float2 uv,
                       float2 duvdx, float2 duvdy, float2 size0, float radius)
{
    const float r = max(radius, 0.25f);
    const float2 o = r / size0;
    if (mode == 0u)
    {
        const float hL = pbrParamGrad(slot, clampModeIn, uv - float2(o.x, 0.0f), duvdx, duvdy).a;
        const float hR = pbrParamGrad(slot, clampModeIn, uv + float2(o.x, 0.0f), duvdx, duvdy).a;
        const float hD = pbrParamGrad(slot, clampModeIn, uv - float2(0.0f, o.y), duvdx, duvdy).a;
        const float hU = pbrParamGrad(slot, clampModeIn, uv + float2(0.0f, o.y), duvdx, duvdy).a;
        return float2(hR - hL, hU - hD) * (size0 / (2.0f * r));
    }
    const bool clampUV = (clampModeIn &  3u ) !=  3u ;
    const float fp = max(length(duvdx * size0), length(duvdy * size0));
    const float lvl = max(0.0f, floor(log2(max(fp, 1e-8f))));
    const float2 sizeL = max(floor(size0 * exp2(-lvl)), float2(1.0f, 1.0f));
    if (mode == 1u)
    {
        const float hL = pbrHeightBS(slot, clampUV, uv - float2(o.x, 0.0f), sizeL, lvl);
        const float hR = pbrHeightBS(slot, clampUV, uv + float2(o.x, 0.0f), sizeL, lvl);
        const float hD = pbrHeightBS(slot, clampUV, uv - float2(0.0f, o.y), sizeL, lvl);
        const float hU = pbrHeightBS(slot, clampUV, uv + float2(0.0f, o.y), sizeL, lvl);
        return float2(hR - hL, hU - hD) * (size0 / (2.0f * r));
    }
    if (mode == 4u)
    {



        const float blvl = max(lvl, log2(max(2.0f * r, 1.0f)));
        const float2 sizeB = max(floor(size0 * exp2(-blvl)), float2(1.0f, 1.0f));
        const float2 ob = 1.0f / sizeB;
        const float hL = pbrHeightLvl(slot, clampUV, uv - float2(ob.x, 0.0f), blvl);
        const float hR = pbrHeightLvl(slot, clampUV, uv + float2(ob.x, 0.0f), blvl);
        const float hD = pbrHeightLvl(slot, clampUV, uv - float2(0.0f, ob.y), blvl);
        const float hU = pbrHeightLvl(slot, clampUV, uv + float2(0.0f, ob.y), blvl);


        return float2(hR - hL, hU - hD) * (sizeB * 0.5f);
    }
    return pbrHeightGradBS(slot, clampUV, uv, sizeL, lvl) * sizeL;
}
#line 278 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
float solidAngleOcclusion(float nl, float cosAngle)
{
    return (0.674753f + ((0.821827f * cosAngle * (0.600465f + 0.43519f * cosAngle + nl) + 0.495457f)
                         * (-0.340972f + nl))) * (1.0f - cosAngle);
}





float pbrHeightAO(float hSharp, float hAvg, float2 size0, float avgLvl, float depth)
{


    const float2 om = exp2(avgLvl) / size0 * 0.5f;
    const float3 o = float3(om.x, om.y, (hAvg - hSharp) * depth);
    const float c = saturate(o.z * rsqrt(max(dot(o, o), 1e-20f)));


    return saturate(solidAngleOcclusion(1.0f, c));
}
#line 315 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
void pbrTangentFrame(float3 N, float3 dPdx, float3 dPdy, float2 duvdx, float2 duvdy,
                     out float3 T, out float3 B)
{
    const float3 dp2perp = cross(dPdy, N);
    const float3 dp1perp = cross(N, dPdx);
    const float3 t = dp2perp * duvdx.x + dp1perp * duvdy.x;
    const float3 b = dp2perp * duvdx.y + dp1perp * duvdy.y;
    const float det = dot(dPdx, dp2perp);
    const float s = ((det < 0.0f) ? -1.0f : 1.0f) * rsqrt(max(max(dot(t, t), dot(b, b)), 1e-30f));
    T = t * s;
    B = b * s;
}

float3 pbrPerturbCotangent(float3 N, float3 dPdx, float3 dPdy, float2 duvdx, float2 duvdy,
                           float2 dhduv, float depth)
{
    float3 T, B;
    pbrTangentFrame(N, dPdx, dPdy, duvdx, duvdy, T, B);
    const float3 nTS = normalize(float3(-dhduv.x * depth, -dhduv.y * depth, 1.0f));
    return normalize(nTS.x * T + nTS.y * B + nTS.z * N);
}







float3 pbrPerturbSurfGrad(float3 N, float3 dPdx, float3 dPdy, float2 duvdx, float2 duvdy,
                          float2 dhduv, float depth)
{
    const float3 vR1 = cross(dPdy, N);
    const float3 vR2 = cross(N, dPdx);
    const float det = dot(dPdx, vR1);
    const float uvDet = duvdx.x * duvdy.y - duvdx.y * duvdy.x;
    const float L = sqrt(abs(det) / max(abs(uvDet), 1e-30f));
    const float2 dHduv = dhduv * (depth * L);
    const float dHdx = dot(dHduv, duvdx);
    const float dHdy = dot(dHduv, duvdy);
    const float s = ((det < 0.0f) ? -1.0f : 1.0f) / max(abs(det), 1.192093e-15f);
    return normalize(N - s * (dHdx * vR1 + dHdy * vR2));
}

float3 pbrPerturb(uint frameMode, float3 N, float3 dPdx, float3 dPdy, float2 duvdx, float2 duvdy,
                  float2 dhduv, float depth)
{
    return (frameMode == 1u) ? pbrPerturbSurfGrad(N, dPdx, dPdy, duvdx, duvdy, dhduv, depth)
                             : pbrPerturbCotangent(N, dPdx, dPdy, duvdx, duvdy, dhduv, depth);
}
#line 381 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
float2 pbrSpecTerms(float3 N, float3 L, float3 V, float NoL, float NoV, float alpha2)
{
    const float3 H = normalize(V + L);
    const float NoH = saturate(dot(N, H));
    const float m = 1.0f - saturate(dot(H, L));
    const float m5 = (m * m) * (m * m) * m;
    const float dd = (NoH * alpha2 - NoH) * NoH + 1.0f;
    const float D = alpha2 / max(dd * dd, 1e-12f);
    const float lv = NoL * sqrt((-NoV * alpha2 + NoV) * NoV + alpha2);
    const float ll = NoV * sqrt((-NoL * alpha2 + NoL) * NoL + alpha2);
    const float DV = D * (0.5f / max(lv + ll, 1e-6f));
    return float2(DV * (1.0f - m5), DV * m5);
}
#line 405 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
float2 pbrEnvABFit(float NoV, float rough)
{
    const float4 c0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
    const float4 c1 = float4(1.0f, 0.0425f, 1.04f, -0.04f);
    const float4 r = rough * c0 + c1;
    const float a004 = min(r.x * r.x, exp2(-9.28f * NoV)) * r.x + r.y;
    return float2(-1.04f, 1.04f) * a004 + r.zw;
}






float2 pbrEnvAB(float NoV, float rough)
{
    if (gShadowParams.pbrShade2.w > 0.5f)
    {
        const float2 uv = (float2(sqrt(saturate(NoV)), saturate(rough)) * ( 64.0f  - 1.0f) + 0.5f)
                          /  64.0f ;
        return SampleLvlTex2D(gEnvBRDF, gSamplerBilinearClamp, uv, 0).rg;
    }
    return pbrEnvABFit(NoV, rough);
}
float3 pbrEnvBRDF(float3 f0, float NoV, float rough)
{
    const float2 AB = pbrEnvAB(NoV, rough);
    return f0 * AB.x + AB.y;
}
#line 469 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
float3 pbrKdEnergy(float3 f0, float NoV, float rough, float strength)
{
    const float3 eSpec = saturate(pbrEnvBRDF(f0, NoV, rough));
    return lerp(float3(1.0f, 1.0f, 1.0f), saturate(float3(1.0f, 1.0f, 1.0f) - eSpec),
                saturate(strength));
}
#line 488 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
float3 pbrSpecMulti(float3 f0, float2 ab, float strength)
{
    const float ess = max(ab.x + ab.y, 1e-2f);
    return float3(1.0f, 1.0f, 1.0f) + (strength * (1.0f / ess - 1.0f)) * f0;
}
#line 511 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
float pbrSpecAAAlpha2(float alpha2, float3 dNdx, float3 dNdy, float strength, float clampMax)
{
    const float variance = 0.25f * strength * (dot(dNdx, dNdx) + dot(dNdy, dNdy));
    return saturate(alpha2 + min(2.0f * variance, max(clampMax, 0.0f)));
}









float pbrRoughness(float4 param) { return clamp(param.g, 0.05f, 1.0f); }
float pbrMetalness(float4 param) { return saturate(param.r); }






float3 pbrF0(float4 param, float3 albedo, float specBase)
{
    const float b = saturate(param.b);
    return lerp(float3(specBase, specBase, specBase) * (b * b), albedo, pbrMetalness(param));
}
#line 574 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
float2 eonAB(float sigma)
{
    const float A = 1.0f / (1.0f +  0.287793409f  * sigma);
    return float2(A, sigma * A);
}
#line 592 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
float eonSingle(float2 ab, float NoL, float NoV, float LoV, float nlCarried)
{
    const float s = LoV - NoL * NoV;
    const float t = (s > 0.0f) ? max(max(max(NoL, NoV), nlCarried), 1e-4f) : 1.0f;
    return ab.x + ab.y * (s / t);
}





float eonG(float mu)
{
    const float u = 1.0f - saturate(mu);
    return  0.287793409f  * u * (0.132551f + u * (2.136720f + u * (-1.914293f + u * 0.645021f)));
}
#line 620 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pbrmaterial.h.fsl"
float eonMsWeight(float mu) { return  0.287793409f  - eonG(mu); }
float eonMsScale(float2 ab, float sigma, float NoV)
{
    return sigma * ab.x * eonMsWeight(NoV) * (1.0f /  0.215305197f );
}




float3 eonMsAlbedo(float3 rho, float eAvg)
{
    return rho * rho * eAvg / max(1.0f - rho * (1.0f - eAvg), 1e-4f);
}
float eonEavg(float2 ab, float sigma) { return ab.x * (1.0f + sigma *  0.072488212f ); }
#line 34 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/parallax.h.fsl"
#line 42 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/parallax.h.fsl"
float2 parallaxLimitUV(float3 Vts, float depth, float bias)
{
    return (Vts.xy / max(Vts.z + bias, 1e-3f)) * depth;
}








float2 parallaxApplyUV(float2 uvBase, float h, float2 dUV)
{
    return uvBase + (h * 2.0f - 1.0f) * dUV;
}
#line 71 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/parallax.h.fsl"
float3 parallaxViewTS(float3 V, float3 T, float3 B, float3 N)
{
    return float3(dot(V, T), dot(V, B), dot(V, N));
}
#line 86 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/parallax.h.fsl"
float3 parallaxFacingNormal(float3 N, float3 dPdx, float3 dPdy, float3 V)
{
    float3 nf = cross(dPdx, dPdy);
    nf = (dot(nf, V) < 0.0f) ? -nf : nf;
    return (dot(N, nf) < 0.0f) ? -N : N;
}
#line 110 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/parallax.h.fsl"
float2 parallaxOffsetUVTex(uint slot, uint clampMode, float2 uv, float3 Vts,
                           float2 dx, float2 dy, float depth, float bias, uint steps)
{
    const float2 dUV = parallaxLimitUV(Vts, depth, bias);
    float2 uvP = uv;
    LOOP for (uint i = 0u; i < steps; ++i)
    {
        const float h = pbrParamGrad(slot, clampMode, uvP, dx, dy).a;
        uvP = parallaxApplyUV(uv, h, dUV);
    }
    return uvP;
}





float parallaxLandHeight(uint slot, float2 uv, float2 dx, float2 dy)
{
    const uint bucket = slot >> 16u;
    const uint layer = slot & 0xFFFFu;
    return  gTerrainParamArrays[bucket].SampleGrad(gSamplerAnisotropic, float3(uv, float(layer)), dx, dy) .
#line 132 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/parallax.h.fsl"
a;
}










float2 parallaxOffsetUVLand(uint slot, float2 uv, float3 Vts,
                            float2 dx, float2 dy, float depth, float bias, uint steps)
{
    const float2 dUV = parallaxLimitUV(Vts, depth, bias);
    float2 uvP = uv;
    LOOP for (uint i = 0u; i < steps; ++i)
    {
        const float h = parallaxLandHeight(slot, uvP, dx, dy);
        uvP = parallaxApplyUV(uv, h, dUV);
    }
    return uvP;
}
#line 172 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/parallax.h.fsl"
float parallaxSoftShadowTex(uint slot, uint clampMode, float2 uv, float2 Lts,
                            float2 dx, float2 dy, float soften, float scale)
{
    const float2 lDir = Lts * scale;
    const float h0 = 1.0f - pbrParamGrad(slot, clampMode, uv, dx, dy).a;
    float h = 1.0f - pbrParamGrad(slot, clampMode, uv + 0.20f * lDir, dx, dy).a;
    h = min(h, 1.0f - pbrParamGrad(slot, clampMode, uv + 0.35f * lDir, dx, dy).a);
    h = min(h, 1.0f - pbrParamGrad(slot, clampMode, uv + 0.45f * lDir, dx, dy).a);
    h = min(h, 1.0f - pbrParamGrad(slot, clampMode, uv + 0.55f * lDir, dx, dy).a);
    return min(1.0f, 1.0f - saturate((h0 - h) * soften));
}





float parallaxLandHeight4(uint4 slots, float4 w, float invW, bool one,
                          float2 uv, float2 dx, float2 dy)
{
    if (one) { return (slots.x != 0u) ? parallaxLandHeight(slots.x, uv, dx, dy) : 0.5f; }
    float h = 0.0f;
    if (slots.x != 0u) { h += parallaxLandHeight(slots.x, uv, dx, dy) * w.x; }
    if (slots.y != 0u) { h += parallaxLandHeight(slots.y, uv, dx, dy) * w.y; }
    if (slots.z != 0u) { h += parallaxLandHeight(slots.z, uv, dx, dy) * w.z; }
    if (slots.w != 0u) { h += parallaxLandHeight(slots.w, uv, dx, dy) * w.w; }
    return h * invW;
}







float parallaxSoftShadowLand(uint4 slots, float4 w, float invW, bool one, float2 uv, float2 Lts,
                             float2 dx, float2 dy, float soften, float scale)
{
    const float2 lDir = Lts * scale;
    const float h0 = 1.0f - parallaxLandHeight4(slots, w, invW, one, uv, dx, dy);
    float h = 1.0f - parallaxLandHeight4(slots, w, invW, one, uv + 0.20f * lDir, dx, dy);
    h = min(h, 1.0f - parallaxLandHeight4(slots, w, invW, one, uv + 0.35f * lDir, dx, dy));
    h = min(h, 1.0f - parallaxLandHeight4(slots, w, invW, one, uv + 0.45f * lDir, dx, dy));
    h = min(h, 1.0f - parallaxLandHeight4(slots, w, invW, one, uv + 0.55f * lDir, dx, dy));
    return min(1.0f, 1.0f - saturate((h0 - h) * soften));
}






float parallaxSlopeShadow(float2 dh, float2 Lts, float soften, float scale)
{
    return 1.0f - saturate(dot(dh, Lts) * (1.2f * 0.55f * scale * soften));
}


float parallaxSlopeShadowWeight(float2 Lts, float2 dx, float2 dy, float scale)
{
    const float march = max(0.55f * scale * length(Lts), 1e-6f);
    return smoothstep(0.35f, 0.7f, max(length(dx), length(dy)) / march);
}




float parallaxSlopeGain(float2 Lts, float2 dx, float2 dy, float scale)
{
    const float march = max(0.55f * scale * length(Lts), 1e-6f);
    return 1.0f + 0.25f * saturate(0.5f * log2(max(max(length(dx), length(dy)) / (0.7f * march), 1.0f)));
}
#line 289 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/parallax.h.fsl"
float4 parallaxHeightBlend4(float4 h, float4 w, float strength, float contrast, bool soft)
{
    const float c0 = max(contrast, 1e-4f);
    float4 c;
    if (soft)
    {
        const float hm = max(max(h.x, h.y), max(h.z, h.w));


        c = w * exp2(clamp((h - float4(hm, hm, hm, hm)) / c0, -12.0f, 0.0f));
    }
    else
    {
        const float4 b = h + w;
        const float ma = max(max(b.x, b.y), max(b.z, b.w)) - c0;
        c = max(b - ma, float4(0.0f, 0.0f, 0.0f, 0.0f));
    }


    const float s = max(c.x + c.y + c.z + c.w, 1e-6f);
    return lerp(w, c / s, saturate(strength));
}





float4 parallaxLandHeights(uint4 slots, float2 uv, float2 dx, float2 dy)
{
    float4 h = float4(0.5f, 0.5f, 0.5f, 0.5f);
    if (slots.x != 0u) { h.x = parallaxLandHeight(slots.x, uv, dx, dy); }
    if (slots.y != 0u) { h.y = parallaxLandHeight(slots.y, uv, dx, dy); }
    if (slots.z != 0u) { h.z = parallaxLandHeight(slots.z, uv, dx, dy); }
    if (slots.w != 0u) { h.w = parallaxLandHeight(slots.w, uv, dx, dy); }
    return h;
}









float3 parallaxDeltaView(float2 uvShaded, float2 uvBase, float scale)
{
    const float2 d = (uvShaded - uvBase) / max(scale, 1e-6f);
    return float3(saturate(d.x * 0.5f + 0.5f), saturate(d.y * 0.5f + 0.5f), 0.5f);
}
#line 35 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/msmrecv.h.fsl"
#line 45 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/msmrecv.h.fsl"
float4 UnpackMoments(float4 packedMoments)
{
    packedMoments -= float4(0.5f, 0.0f, 0.5f, 0.0f);

    float4x4 inv = make_f4x4_row_elems(-1.0f/3.0f, 0.0f, sqrt(3.0f), 0.0f,
                                        0.0f, 0.125f, 0.0f, 1.0f,
                                       -0.75f, 0.0f, 0.75f * sqrt(3.0f), 0.0f,
                                        0.0f, -1.125f, 0.0f, 1.0f);

    float4 unpackedMoments = mul(inv, packedMoments);
    return lerp(unpackedMoments, float4(0.0f, 0.63f, 0.0f, 0.63f),  6.0e-5f );
}

float3x3 msmInverse3x3(float3x3 A)
{
    float3x3 result;
    float detA = dot(A[0], cross(A[1], A[2]));
    float invDetA = 1.0f / detA;
    result[0] = invDetA * cross(A[1], A[2]);
    result[1] = invDetA * cross(A[2], A[0]);
    result[2] = invDetA * cross(A[0], A[1]);
    result = transpose(result);
    return result;
}


float ComputeMSMShadowIntensity(float4 b, float zf)
{

    float3x3 B = float3x3(float3(1.0f, b.x, b.y),
                          float3(b.x, b.y, b.z),
                          float3(b.y, b.z, b.w));

    float3 c = mul(msmInverse3x3(B), float3(1.0f, zf, zf*zf));


    float discriminant = sqrt(max(c.y * c.y - 4.0f * c.z * c.x, 0.0f));

    float z2 = (-c.y - discriminant) / (2.0f * c.z);
    float z3 = (-c.y + discriminant) / (2.0f * c.z);

    if (z3 < z2) { float temp = z2; z2 = z3; z3 = temp; }

    float case2 = step(z2, zf) * step(zf, z3);
    float case3 = step(z3, zf);

    float result2 = (zf * z3 - b.x * (zf + z3) + b.y) / ((z3 - z2) * (zf - z2));
    float result3 = 1.0f - (z2 * z3 - b.x * (z2 + z3) + b.y) / ((zf - z2) * (zf - z3));

    return saturate(case2 * result2 + case3 * result3);
}






float sunCascadeOcclusion(int c, float3 p, float zBias)
{
    float4 posLS = mul(gShadowParams.sunViewProj[c], float4(p, 1.0f));


    posLS.xyz /= posLS.w;

    float2 uvTile = saturate(posLS.xy * float2(0.5f, -0.5f) + float2(0.5f, 0.5f));
    float2 uv = float2((float(c) + uvTile.x) * (1.0f / float( 2 )), uvTile.y);
    float zf = (1.0f - posLS.z) - zBias;

    float4 moments = UnpackMoments(SampleLvlTex2D(gSunMoments, gSamplerBilinearClamp, uv, 0));
    return ComputeMSMShadowIntensity(moments, zf);
}
#line 148 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/msmrecv.h.fsl"
float2 sunDiscTap(int i, int n, float rot)
{
    float r = sqrt((float(i) + 0.5f) / float(n));
    float th = float(i) * 2.39996323f + rot;
    return float2(r * cos(th), r * sin(th));
}
#line 178 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/msmrecv.h.fsl"
float sunDiscRotation(float3 worldPosRel)
{
    float4 nz = gShadowParams.sunNoise;




    if (nz.x > 3.5f) { return 0.0f; }
    if (nz.x < 0.5f)
    {
        float2 h = float2(dot(worldPosRel, float3(0.7391f, 0.3179f, 0.5107f)),
                          dot(worldPosRel, float3(0.2311f, 0.6203f, 0.1157f)));
        return frac(sin(dot(h, float2(12.9898f, 78.233f))) * 43758.5453f) * 6.2831853f;
    }


    float4 cp = mul(gFrameData.viewProj, float4(worldPosRel, 1.0f));
    float2 px = (cp.xy / max(abs(cp.w), 1.0e-6f) * float2(0.5f, -0.5f) + 0.5f)
              / max(gFrameData.debugParams.yz, f2(1.0e-6f));
    px = floor(px);
    if (nz.x > 1.5f) { px += 5.588238f * nz.y; }
    return frac(52.9829189f * frac(dot(px, float2(0.06711056f, 0.00583715f)))) * 6.2831853f;
}







float sunPcfTap(float2 uv, float ref)
{
    float4 g = GatherRedTex2D(gSunDepth, gSamplerPointClamp, uv);

    float4 occ = step(ref, g);

    float2 t = frac(uv *  float2(float( 2048 * 2 ), float( 2048 ))  - 0.5f);
    return lerp(lerp(occ.w, occ.z, t.x), lerp(occ.x, occ.y, t.x), t.y);
}


float sunPcssOcclusion(int c, float3 p, float3 worldPosRel, float slopeBias)
{
    float4 posLS = mul(gShadowParams.sunViewProj[c], float4(p, 1.0f));
    posLS.xyz /= posLS.w;

    float2 uvTile = saturate(posLS.xy * float2(0.5f, -0.5f) + float2(0.5f, 0.5f));
    float2 uvC = float2((float(c) + uvTile.x) * (1.0f / float( 2 )), uvTile.y);

    float ref = posLS.z + gShadowParams.sunPcf1.x + slopeBias;
    float rot = sunDiscRotation(worldPosRel);
    float srch = gShadowParams.sunPcf0.x;




    float2 lo = float2((float(c) ) * (1.0f / float( 2 )), 0.0f) +  float2(1.0f / float( 2048 * 2 ), 1.0f / float( 2048 )) ;
    float2 hi = float2((float(c) + 1.0f) * (1.0f / float( 2 )), 1.0f) -  float2(1.0f / float( 2048 * 2 ), 1.0f / float( 2048 )) ;


    float blockerSum = 0.0f;
    float blockerCnt = 0.0f;
    UNROLL for (int i = 0; i <  12 ; ++i)
    {
        float2 sp = clamp(uvC + sunDiscTap(i,  12 , rot) * srch *  float2(1.0f / float( 2048 * 2 ), 1.0f / float( 2048 )) , lo, hi);
        float d = SampleLvlTex2D(gSunDepth, gSamplerPointClamp, sp, 0).r;
        float hit = step(ref, d);
        blockerSum += d * hit;
        blockerCnt += hit;
    }

    if (blockerCnt < 0.5f) { return 0.0f; }






    float dzNorm = max(blockerSum / blockerCnt - posLS.z, 0.0f);
    float texelW = max(gShadowParams.sunCascadeTexel[c], 1.0e-3f);
    float radius = clamp(gShadowParams.sunPcf0.y * dzNorm / texelW,
                          gShadowParams.sunPcf0.z, gShadowParams.sunPcf0.w);


    float occlusion = 0.0f;
    UNROLL for (int j = 0; j <  16 ; ++j)
    {
        float2 sp = clamp(uvC + sunDiscTap(j,  16 , rot) * radius *  float2(1.0f / float( 2048 * 2 ), 1.0f / float( 2048 )) , lo, hi);
        occlusion += sunPcfTap(sp, ref);
    }
    return occlusion * (1.0f / float( 16 ));
}
#line 286 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/msmrecv.h.fsl"
float sunOccMapOcclusion(float3 worldAbs)
{
    float4 so = gShadowParams.sunOcc;
    if (so.x <= 0.0f) { return 0.0f; }


    float4 m = gShadowParams.skyAOMap;
    float2 uv = (worldAbs.xy - m.xy) * m.z;



    float2 e = abs(uv - 0.5f) * 2.0f;
    float edge = saturate((1.0f - max(e.x, e.y)) * 8.0f);
    if (edge <= 0.0f) { return 0.0f; }

    float blockZ = SampleLvlTex2D(gSunOcc, gSamplerBilinearClamp, uv, 0).r;




    float t = saturate(((blockZ - so.z) - worldAbs.z) / max(so.y, 1.0e-3f));
    t = t * t * (3.0f - 2.0f * t);
    return t * so.x * edge;
}
#line 340 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/msmrecv.h.fsl"
float sunShadowVolumetric(float3 p)
{
    if (gShadowParams.sunParams.x <= 0.0f) { return 1.0f; }


    int sel = -1;
    float m = 0.0f;
    UNROLL for (int i = 0; i <  2 ; ++i)
    {
        if (sel < 0)
        {
            float4 q = mul(gShadowParams.sunViewProj[i], float4(p, 1.0f));
            float mm = max(abs(q.x), abs(q.y));
            if (mm < 1.0f -  0.008f  && q.z > 0.0f && q.z < 1.0f) { sel = i; m = mm; }
        }
    }

    float mapOcc = sunOccMapOcclusion(p + gFrameData.lodEye.xyz);


    if (sel < 0) { return 1.0f - mapOcc; }

    float occ = sunCascadeOcclusion(sel, p, gShadowParams.sunParams.y);







    float band = 1.0f -  0.008f  -  0.12f ;
    if (m > band && sel + 1 >=  2 )
    {
        occ = lerp(occ, mapOcc, saturate((m - band) /  0.12f ));
    }
    return 1.0f - occ;
}
#line 393 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/msmrecv.h.fsl"
float sunCascadeShadowMode(int c, float3 p, float3 worldPosRel, float zBias, float slopeBias, int cheap)
{
    if (cheap == 0 && gShadowParams.sunPcf1.z > 0.5f) { return sunPcssOcclusion(c, p, worldPosRel, slopeBias); }
    return sunCascadeOcclusion(c, p, zBias);
}

float sunCascadeShadow(int c, float3 p, float3 worldPosRel, float zBias, float slopeBias)
{
    return sunCascadeShadowMode(c, p, worldPosRel, zBias, slopeBias, 0);
}
#line 419 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/msmrecv.h.fsl"
float sunShadowVisibilityMode(float3 worldPosRel, float3 N, int cheap)
{
    float strength = gShadowParams.sunParams.x;
    if (strength <= 0.0f) { return 1.0f; }





    float mapOcc = sunOccMapOcclusion(worldPosRel + gFrameData.lodEye.xyz);




    int sel = -1;
    float m = 0.0f;
    UNROLL for (int i = 0; i <  2 ; ++i)
    {
        if (sel < 0)
        {
            float4 q = mul(gShadowParams.sunViewProj[i], float4(worldPosRel, 1.0f));
            float mm = max(abs(q.x), abs(q.y));


            if (mm < 1.0f -  0.008f  && q.z > 0.0f && q.z < 1.0f) { sel = i; m = mm; }
        }
    }


    if (sel < 0) { return 1.0f - mapOcc * strength; }

    float bias = gShadowParams.sunParams.y;
    float noff = gShadowParams.sunParams.w;
    float4 texel = gShadowParams.sunCascadeTexel;






    float NdotL = saturate(dot(N, -gFrameData.sunDir.xyz));
    float slopeBias = gShadowParams.sunPcf1.y * min(sqrt(1.0f - NdotL * NdotL) / max(NdotL, 0.1f), 10.0f);

    float occlusion = sunCascadeShadowMode(sel, worldPosRel + N * (noff * texel[sel]), worldPosRel,
                                           bias, slopeBias, cheap);






    float band = 1.0f -  0.008f  -  0.12f ;
    float t = (m > band) ? saturate((m - band) /  0.12f ) : 0.0f;
    bool toMap = (sel + 1 >=  2 );
    if (t > 0.0f && !toMap)
    {
        float occNext = sunCascadeShadowMode(sel + 1, worldPosRel + N * (noff * texel[sel + 1]),
                                             worldPosRel, bias, slopeBias, cheap);
        occlusion = lerp(occlusion, occNext, t);
    }
#line 498 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/msmrecv.h.fsl"
    if (cheap != 0 || gShadowParams.sunPcf1.z <= 0.5f)
    {
        float lbr = gShadowParams.sunParams.z;
        occlusion = saturate(occlusion / max(1.0f - lbr, 1.0e-4f));
    }

    if (t > 0.0f && toMap) { occlusion = lerp(occlusion, mapOcc, t); }

    return 1.0f - occlusion * strength;
}



float sunShadowVisibility(float3 worldPosRel, float3 N)
{
    return sunShadowVisibilityMode(worldPosRel, N, 0);
}
#line 36 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowreceive.h.fsl"
#line 47 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowreceive.h.fsl"
int2 shadowMaskPixel(float4 svPos)
{
    int2 px = int2(svPos.xy);
    float dzx = ddx(svPos.z);
    float dzy = ddy(svPos.z);





    float tol = 0.5f * (abs(dzx) + abs(dzy)) + 1e-6f;
    if (abs(LoadTex2D(gSceneLinDepth, NO_SAMPLER, px, 0).r - svPos.z) <= tol) { return px; }






    float ntol = 1.5f * (abs(dzx) + abs(dzy)) + 1e-6f;
    UNROLL
    for (int i = 0; i < 4; ++i)
    {
        int2 o = (i == 0) ? int2(-1, 0)
               : (i == 1) ? int2( 1, 0)
               : (i == 2) ? int2( 0,-1)
                          : int2( 0, 1);
        int2 q = px + o;
        float zq = svPos.z + dzx * float(o.x) + dzy * float(o.y);
        if (abs(LoadTex2D(gSceneLinDepth, NO_SAMPLER, q, 0).r - zq) <= ntol) { return q; }
    }
    return px;
}





uint shadowMaskNib(int2 maskPx, uint lane)
{
    const uint4 mw = (lane < 32u) ? LoadTex2D(gShadowMask, NO_SAMPLER, maskPx, 0).xyzw
                                    : LoadTex2D(gShadowMask2, NO_SAMPLER, maskPx, 0).xyzw;
    const uint q = (lane >> 3u) & 3u;
    const uint word = (q == 0u) ? mw.x : ((q == 1u) ? mw.y : ((q == 2u) ? mw.z : mw.w));
    return (word >> ((lane & 7u) * 4u)) & 0xFu;
}
#line 37 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 40 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
#line 69 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterplane.h.fsl"
#line 38 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterplane.h.fsl"
bool waterFogActive()
{
    return gShadowParams.waterFogPlane.y >= 0.5f;
}
#line 56 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterplane.h.fsl"
bool waterCameraSubmerged()
{
    return gShadowParams.waterFogPlane.z > 0.5f;
}





bool waterPlaneValid()
{
    return gShadowParams.waterFogPlane.w > 0.5f;
}




float waterPlaneRelZ()
{
    return gShadowParams.waterFogPlane.x - gFrameData.lodEye.z;
}


bool waterFogCameraSubmerged()
{
    return waterFogActive() && waterCameraSubmerged();
}
#line 109 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterplane.h.fsl"
float fresnelDielectric(float cosI, float eta)
{
    cosI = saturate(cosI);
    float sin2T = eta * eta * (1.0f - cosI * cosI);
    float cosT = sqrt(max(1.0f - sin2T, 0.0f));
    float a = eta * cosI;
    float rs = (a - cosT) / max(a + cosT, 1.0e-6f);
    float rp = (cosI - eta * cosT) / max(cosI + eta * cosT, 1.0e-6f);
    return (sin2T >= 1.0f) ? 1.0f : saturate(0.5f * (rs * rs + rp * rp));
}
#line 140 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterplane.h.fsl"
float fresnelDielectricRough(float cosI, float alpha, float eta)
{
#line 173 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterplane.h.fsl"
    float sigA = min(atan(alpha * 0.70710678f), 0.9069f);
    float d = 1.7320508f * sigA;
    float sinI = sqrt(saturate(1.0f - cosI * cosI));
    float cd = cos(d);
    float sd = sin(d);
    return (2.0f / 3.0f) * fresnelDielectric(cosI, eta)
         + (1.0f / 6.0f) * fresnelDielectric(cosI * cd + sinI * sd, eta)
         + (1.0f / 6.0f) * fresnelDielectric(cosI * cd - sinI * sd, eta);
}
#line 201 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterplane.h.fsl"
void seaFacetNodes(float g, float sigma, out float3 w, out float3 cosL, out float3 elev)
{
    const float d = 1.7320508f * sigma;
    cosL = sin(float3(g, g + d, g - d));
    w = float3(2.0f / 3.0f, 1.0f / 6.0f, 1.0f / 6.0f) * max(cosL, f3(0.0f));
    elev = abs(float3(g, g + 2.0f * d, g - 2.0f * d));
}




float fresnelDielectricRoughVis(float cosI, float alpha, float eta)
{
    const float sigA = min(atan(alpha * 0.70710678f), 0.9069f);
    float3 w, cosL, elev;
    seaFacetNodes(asin(saturate(cosI)), sigA, w, cosL, elev);
    const float3 F = float3(fresnelDielectric(saturate(cosL.x), eta),
                            fresnelDielectric(saturate(cosL.y), eta),
                            fresnelDielectric(saturate(cosL.z), eta));
    const float sw = w.x + w.y + w.z;
    return (sw > 1.0e-6f) ? dot(w, F) / sw : fresnelDielectric(saturate(cosI), eta);
}
#line 70 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
#line 90 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float skyAOVisibility(float3 worldAbs)
{
    float4 m = gShadowParams.skyAOMap;





    float2 uv = (worldAbs.xy - m.xy) * m.z;
    float2 e = abs(uv - 0.5f) * 2.0f;
    float edge = saturate((1.0f - max(e.x, e.y)) * 8.0f);
    if (edge <= 0.0f) { return 1.0f; }

    float inner = gShadowParams.skyParams.z;
    float outer = gShadowParams.skyParams.w;
    int steps = (int)max(m.w, 1.0f);




    float logRatio = log2(max(outer / max(inner, 1.0f), 1.0f));
    float myH = worldAbs.z;
#line 144 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    float selfH = SampleLvlTex2D(gSkyHeight, gSamplerPointClamp, uv, 0).r;
    float above = selfH - myH;
    float trust = 1.0f - (1.0f - gShadowParams.skyAO2.z)
                       * saturate((above - gShadowParams.skyAO2.x) / max(gShadowParams.skyAO2.y, 1.0f));





    float4 maxS = f4(0.0f);
    float maxS4 = 0.0f;

    for (int k = 0; k < steps; ++k)
    {
        float t = ((float)k + 1.0f) / (float)steps;
        float d = inner * exp2(t * logRatio);

        float r = d * m.z;
        float2 o0 = float2( 0.98769f, 0.15643f) * r;
        float2 o1 = float2( 0.15643f, 0.98769f) * r;
        float2 o2 = float2(-0.89101f, 0.45399f) * r;
        float2 o3 = float2(-0.70711f, -0.70711f) * r;
        float2 o4 = float2( 0.45399f, -0.89101f) * r;



        float4 h;
        h.x = SampleLvlTex2D(gSkyHeight, gSamplerBilinearClamp, uv + o0, 0).r;
        h.y = SampleLvlTex2D(gSkyHeight, gSamplerBilinearClamp, uv + o1, 0).r;
        h.z = SampleLvlTex2D(gSkyHeight, gSamplerBilinearClamp, uv + o2, 0).r;
        h.w = SampleLvlTex2D(gSkyHeight, gSamplerBilinearClamp, uv + o3, 0).r;
        float h4 = SampleLvlTex2D(gSkyHeight, gSamplerBilinearClamp, uv + o4, 0).r;




        float4 dh = h - f4(myH);
        float dh4 = h4 - myH;
        maxS = max(maxS, dh * rsqrt(dh * dh + f4(d * d)));
        maxS4 = max(maxS4, dh4 * rsqrt(dh4 * dh4 + d * d));
    }

    float4 s = saturate(maxS);
    float s4 = saturate(maxS4);
    float4 vis = f4(1.0f) - s * s;
    float vis4 = 1.0f - s4 * s4;








    if (waterPlaneValid())
    {
        float under = saturate((gShadowParams.waterFogPlane.x - myH) /  32.0f );
        if (under > 0.0f)
        {
            const float n2 =  1.333f  *  1.333f ;
            vis = lerp(vis, min(vis * n2, f4(1.0f)), under);
            vis4 = lerp(vis4, min(vis4 * n2, 1.0f), under);
        }
    }
    float ao = (dot(vis, f4(1.0f)) + vis4) * 0.2f;





    ao = lerp(1.0f, ao, trust);


    return lerp(1.0f, ao, gShadowParams.skyParams.y * edge);
}
#line 233 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float skyAOTerm(float3 N, float3 worldPosRel)
{
    return (gShadowParams.skyParams.y > 0.0f) ? skyAOVisibility(worldPosRel + gFrameData.lodEye.xyz)
                                              : 1.0f;
}


float skyAOTermPx(float3 N, float3 worldPosRel, float2 svPos)
{
    float strength = gShadowParams.skyParams.y;
    if (strength <= 0.0f) { return 1.0f; }
    if (gShadowParams.skyVis.x <= 0.0f) { return skyAOTerm(N, worldPosRel); }

    float myD = length(worldPosRel);
    float tol = myD * gShadowParams.skyVis.y + gShadowParams.skyVis.z;


    float2 hc = (svPos - 0.5f) * 0.5f;
    int2 i0 = int2(floor(hc));
    float2 fr = hc - float2(i0);
    int2 mx = int2(GetDimensions(gSkyVisScreen, NO_SAMPLER)) - int2(1, 1);
    float wSum = 0.0f, vSum = 0.0f, cSum = 0.0f;
    UNROLL for (int k = 0; k < 4; ++k)
    {
        int2 o = int2(k & 1, k >> 1);
        float4 s = LoadTex2D(gSkyVisScreen, NO_SAMPLER, clamp(i0 + o, int2(0, 0), mx), 0);
        float wb = ((o.x == 1) ? fr.x : 1.0f - fr.x) * ((o.y == 1) ? fr.y : 1.0f - fr.y) + 1.0e-3f;
        float w = (abs(s.y - myD) <= tol) ? wb : 0.0f;
        wSum += w; vSum += w * s.x; cSum += w * s.z;
    }
    if (wSum <= 0.0f)
    {






        float bestE = 1.0e30f;
        float4 best = f4(0.0f);
        for (int by = -1; by <= 2; ++by)
        {
            for (int bx = -1; bx <= 2; ++bx)
            {
                float4 s = LoadTex2D(gSkyVisScreen, NO_SAMPLER, clamp(i0 + int2(bx, by), int2(0, 0), mx), 0);
                float e = abs(s.y - myD);
                if (s.y >= 0.0f && e < bestE) { bestE = e; best = s; }
            }
        }
        if (bestE > myD * 0.25f + 64.0f) { return skyAOTerm(N, worldPosRel); }
        wSum = 1.0f; vSum = best.x; cSum = best.z;
    }
    float vis = vSum / wSum, cov = cSum / wSum;
    float v = lerp(1.0f, vis, strength);
    if (cov >= 0.999f) { return v; }
    return lerp(skyAOVisibility(worldPosRel + gFrameData.lodEye.xyz), v, cov);
}









float3 pgiWorldFactor(float3 N, float3 fSky)
{
    const float s = gShadowParams.pgiParams3.w;
    if (s <= 0.0f) { return fSky; }
    const float G = gShadowParams.pgiParams0.w;
    const float c = (G - 0.5f) / G;
    const float3 uv = float3(c, c, 0.0f);
    const float4 m = gPgiSH.SampleLevel(gSamplerPointClamp, uv + float3(0.0f, 0.0f, 15.0f), 0.0f);
    if (m.y < 1.0e-3f) { return fSky; }
    float4 q[7];
    UNROLL for (int k = 0; k < 7; ++k) {
        q[k] = gPgiSH.SampleLevel(gSamplerPointClamp, uv + float3(0.0f, 0.0f, 7.0f + (float)k), 0.0f) / m.y;
    }
    const float3 n = normalize(N);
    const float Y[9] = { 0.282095f, 0.488603f * n.y, 0.488603f * n.z, 0.488603f * n.x,
                         1.092548f * n.x * n.y, 1.092548f * n.y * n.z, 0.315392f * (3.0f * n.z * n.z - 1.0f),
                         1.092548f * n.x * n.z, 0.546274f * (n.x * n.x - n.y * n.y) };
    const float f[28] = { q[0].x, q[0].y, q[0].z, q[0].w, q[1].x, q[1].y, q[1].z, q[1].w,
                          q[2].x, q[2].y, q[2].z, q[2].w, q[3].x, q[3].y, q[3].z, q[3].w,
                          q[4].x, q[4].y, q[4].z, q[4].w, q[5].x, q[5].y, q[5].z, q[5].w,
                          q[6].x, q[6].y, q[6].z, q[6].w };
    float3 E = f3(0.0f);
    UNROLL for (int b = 0; b < 9; ++b) { E += float3(f[3 * b + 0], f[3 * b + 1], f[3 * b + 2]) * Y[b]; }
    const float3 fw = max(E, f3(0.0f)) * gShadowParams.pgiParams0.x / max(gFrameData.ambCol.rgb, f3(1.0e-4f));
    return lerp(fSky, fw, s * saturate(m.y));
}






float3 skyAmbFactorAO(float3 N, float ao)
{
#line 344 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    float ambL = dot(gFrameData.ambCol.rgb, float3(0.299f, 0.587f, 0.114f));
    float fl = (ambL > 1.0e-6f) ? min(gShadowParams.skyAOFloor.x / ambL, gShadowParams.skyAOFloor.y) : 0.0f;
    float fill = fl * (1.0f - ao);

    float s = gShadowParams.skyParams.x;
    float3 fs = f3(1.0f);
    if (s > 0.0f)
    {
        float4 n = float4(normalize(N), 1.0f);
        float3 f = float3(dot(gShadowParams.shAr, n),
                          dot(gShadowParams.shAg, n),
                          dot(gShadowParams.shAb, n));








        fs = lerp(float3(1.0f, 1.0f, 1.0f), max(f, float3(0.0f, 0.0f, 0.0f)), s);
    }


    fs = pgiWorldFactor(N, fs);

    return fs * ao + f3(fill);
}
#line 388 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float skyLateralFree(float2 uv, float z)
{


    float top = SampleLvlTex2D(gSkyHeight, gSamplerBilinearClamp, uv, 0).r;
    float low = -SampleLvlTex2D(gSkyHeightLow, gSamplerBilinearClamp, uv, 0).r;
    return max(saturate((z - top) * (1.0f / 32.0f)), saturate((low + 32.0f - z) * (1.0f / 32.0f)));
}

float skyLateralOpen(float3 worldAbs, float R)
{
    float4 m = gShadowParams.skyAOMap;
    float2 uv = (worldAbs.xy - m.xy) * m.z;
    float r = R * m.z;
    float sum = 0.0f;
    UNROLL for (int k = 0; k < 5; ++k)
    {
        float az = 0.15708f + 1.25664f * (float)k;
        float2 d = float2(cos(az), sin(az)) * r;
        float f = skyLateralFree(uv + d * 0.3333f, worldAbs.z);
        f = min(f, skyLateralFree(uv + d * 0.6667f, worldAbs.z));
        f = min(f, skyLateralFree(uv + d, worldAbs.z));
        sum += f;
    }
    return sum * 0.2f;
}
#line 438 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
bool pgiCapEmisPx(float2 pos) { return ((((uint)pos.x) ^ ((uint)pos.y)) & 1u) != 0u; }

bool pgiCapEmisPxD(uint d, float2 pos) { return d ==  67u  || pgiCapEmisPx(pos); }




float3 pgiCapTint(uint vColSource, float3 vcol, float3 matDiffuse) { return (vColSource == 2u) ? vcol : matDiffuse; }
#line 457 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float3 physAlbedo(float3 a)
{
    const float g = gShadowParams.calParams.z;
    if (g <= 0.0f) { return a; }
    const float L = dot(a, float3(0.2126f, 0.7152f, 0.0722f));
    if (L <= 1.0e-6f) { return a; }
    const float w = saturate(L /  0.04f );
    float3 o = a * lerp(1.0f, pow(L, g) / L, w);
    const float mx = max(max(o.r, o.g), o.b);
    return (mx > 0.9f) ? o * (0.9f / mx) : o;
}
#line 480 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float vcolAmbShare()
{
    return (float)((((uint)(gShadowParams.pgiParams1.w + 0.5f)) >> 4u) & 15u) * 0.125f;
}
float vcolSplitLift(uint vColSource, float3 vcol, float ref, uint flags)
{
    if (vColSource != 2u || (flags & 128u) == 0u || ref <= 1.0e-3f) { return 0.0f; }
    return max(0.0f, ref - max(max(vcol.r, vcol.g), vcol.b));
}
#line 501 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
uint pgiOracleAsView(uint d) { return (d ==  68u  || d ==  70u ) ? 6u : d ==  69u  ? 7u : d; }
#line 541 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pgivis.h.fsl"
#line 33 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/pgivis.h.fsl"
float2 pgiOctEncode(float3 d)
{
    const float2 e = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
    if (d.z >= 0.0f) { return e; }
    return (1.0f - abs(e.yx)) * float2(e.x >= 0.0f ? 1.0f : -1.0f, e.y >= 0.0f ? 1.0f : -1.0f);
}

float3 pgiOctDecode(float2 e)
{
    float3 n = float3(e, 1.0f - abs(e.x) - abs(e.y));
    if (n.z < 0.0f) { n.xy = (1.0f - abs(n.yx)) * float2(n.x >= 0.0f ? 1.0f : -1.0f, n.y >= 0.0f ? 1.0f : -1.0f); }
    return normalize(n);
}

int2 pgiVisTile(uint p)
{
    return int2((int)((p %  48u ) *  34u ) + 1, (int)((p /  48u ) *  34u ) + 1);
}
#line 542 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
#line 551 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float4 pgiIrradiance(float3 N, float3 worldAbs, out float below)
{
    below = 0.0f;
    const float4 P0 = gShadowParams.pgiParams0;
    const float4 P1 = gShadowParams.pgiParams1;
    if (P0.x <= 0.0f) { return f4(0.0f); }
    const float2 e = abs(worldAbs.xy - P1.xy) * P1.z;
    const float edge = saturate((1.0f - max(e.x, e.y)) * 6.0f);
    if (edge <= 0.0f) { return f4(0.0f); }
    const float2 uv = worldAbs.xy * P0.y + P0.z;
    const float4 m0 =  gPgiSH.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)(14)), 0.0f) ;
    const float4 m1 =  gPgiSH.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)(15)), 0.0f) ;
    float w0 = 0.0f, w1 = 0.0f;








    if (m0.y > 1.0e-3f) { below = saturate((m0.x / m0.y - worldAbs.z - 64.0f) * (1.0f / 48.0f)); }
    else if (m1.y > 1.0e-3f) { below = saturate((m1.x / m1.y - worldAbs.z - 64.0f) * (1.0f / 48.0f)); }
    if (m0.y > 1.0e-3f && m1.y > 1.0e-3f) {
        const float z0 = m0.x / m0.y, z1 = m1.x / m1.y;
        const float t = saturate((worldAbs.z - z0) / max(z1 - z0, 1.0f));
        w0 = 1.0f - t; w1 = t;
    } else if (m0.y > 1.0e-3f) { w0 = 1.0f; }
    else if (m1.y > 1.0e-3f) { w1 = 1.0f; }





    const float zr = worldAbs.z;
    float v0 = 0.0f, v1 = 0.0f;


    if (m0.y > 1.0e-3f) {
        v0 = saturate((m0.z / m0.y + 384.0f - zr) * (1.0f / 128.0f)) * saturate((zr - m0.w / m0.y + 384.0f) * (1.0f / 128.0f));
    }
    if (m1.y > 1.0e-3f) {
        v1 = saturate((m1.z / m1.y + 384.0f - zr) * (1.0f / 128.0f)) * saturate((zr - m1.w / m1.y + 384.0f) * (1.0f / 128.0f));
    }
    {
        const float a0 = w0 * v0, a1 = w1 * v1, sa = a0 + a1;
        if (sa > 1.0e-4f) { w0 = a0 / sa; w1 = a1 / sa; }
        else if (v0 > 0.0f || v1 > 0.0f) { w0 = (v0 >= v1) ? 1.0f : 0.0f; w1 = 1.0f - w0; }
        else { return f4(0.0f); }
    }
    const float vis = max(v0, v1);
    const float wsum = w0 * m0.y + w1 * m1.y;
    if (wsum < 1.0e-3f) { return f4(0.0f); }



    const float rj0 =  gPgiSH.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)(6)), 0.0f) .w, rj1 =  gPgiSH.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)(13)), 0.0f) .w;
    const float conf = w0 * m0.y / max(1.0f - rj0, 1.0e-3f) + w1 * m1.y / max(1.0f - rj1, 1.0e-3f);
    const float inv = 1.0f / wsum;
    float4 c[7];
    UNROLL for (int k = 0; k < 7; ++k) {
        c[k] = (w0 *  gPgiSH.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)(k)), 0.0f)  + w1 *  gPgiSH.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)(7 + k)), 0.0f) ) * inv;
    }

    const float3 n = normalize(N);
    const float Y[9] = { 0.282095f, 0.488603f * n.y, 0.488603f * n.z, 0.488603f * n.x,
                         1.092548f * n.x * n.y, 1.092548f * n.y * n.z, 0.315392f * (3.0f * n.z * n.z - 1.0f),
                         1.092548f * n.x * n.z, 0.546274f * (n.x * n.x - n.y * n.y) };
    const float f[28] = { c[0].x, c[0].y, c[0].z, c[0].w, c[1].x, c[1].y, c[1].z, c[1].w,
                          c[2].x, c[2].y, c[2].z, c[2].w, c[3].x, c[3].y, c[3].z, c[3].w,
                          c[4].x, c[4].y, c[4].z, c[4].w, c[5].x, c[5].y, c[5].z, c[5].w,
                          c[6].x, c[6].y, c[6].z, c[6].w };
    float3 E = f3(0.0f);
    UNROLL for (int b = 0; b < 9; ++b) {
        E += float3(f[3 * b + 0], f[3 * b + 1], f[3 * b + 2]) * Y[b];
    }
    return float4(max(E, f3(0.0f)), edge * saturate(conf) * vis);
}
#line 645 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
static float sPgiVolEdge = 1.0f;



static float3 sPgiSmoothN = float3(0.0f, 0.0f, 0.0f);


static bool sPgiSkinned = false;
#line 661 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
static float3 sPgiR2 = float3(0.0f, 0.0f, 1.0f);
static float3 sPgiBw2 = float3(1.0f, 1.0f, 1.0f);
static float3 sPgiE2 = float3(0.0f, 0.0f, 0.0f);
static float3 sPgiI2 = float3(0.0f, 0.0f, 0.0f);
void pgiEval2(float f[28], float scale)
{
    const float3 n = sPgiR2;
    const float Y[9] = { 0.282095f, 0.488603f * n.y, 0.488603f * n.z, 0.488603f * n.x,
                         1.092548f * n.x * n.y, 1.092548f * n.y * n.z, 0.315392f * (3.0f * n.z * n.z - 1.0f),
                         1.092548f * n.x * n.z, 0.546274f * (n.x * n.x - n.y * n.y) };
    float3 b0 = float3(f[0], f[1], f[2]) * Y[0], b1 = f3(0.0f), b2 = f3(0.0f);
    UNROLL for (int i = 1; i < 4; ++i) { b1 += float3(f[3 * i + 0], f[3 * i + 1], f[3 * i + 2]) * Y[i]; }
    UNROLL for (int j = 4; j < 9; ++j) { b2 += float3(f[3 * j + 0], f[3 * j + 1], f[3 * j + 2]) * Y[j]; }
    sPgiE2 = max(b0 * sPgiBw2.x + b1 * sPgiBw2.y + b2 * sPgiBw2.z, f3(0.0f)) * scale;
    sPgiI2 = max(b0 + b1 + b2, f3(0.0f)) * scale;
}




float3 pgiMaskHold(float3 c, float3 o, int3 sc, uint mk, out float3 dbg, out bool ok)
{
    dbg = f3(0.0f);
    ok = false;
    if (mk == 0u) { return c; }
    const float3 g = c - 0.5f;
    const float3 i0 = floor(g), fr3 = g - i0;
    const int3 cb = int3(i0 - o) - int3(sc.x >> 2, sc.y >> 2, sc.z >> 2);
    uint bad = 0u;
    UNROLL for (uint b = 0u; b < 8u; ++b) {
        const int3 d = cb + int3((int)(b & 1u), (int)((b >> 1u) & 1u), (int)((b >> 2u) & 1u));
        if (all(d >= int3(-1, -1, -1)) && all(d <= int3(1, 1, 1))) {
            if ((mk & (1u << (uint)((d.x + 1) + 3 * (d.y + 1) + 9 * (d.z + 1)))) == 0u) { bad |= 1u << b; }
        }
    }
    if (bad == 0u) { ok = true; return c; }


    const uint MY[3] = { 0x33u, 0xCCu, 0xFFu }, MZ[3] = { 0x0Fu, 0xF0u, 0xFFu };
    const float WY[3] = { 1.0f - fr3.y, fr3.y, 1.0f }, WZ[3] = { 1.0f - fr3.z, fr3.z, 1.0f };
    float best = 0.0f;
    int3 pick = int3(2, 2, 2);
    UNROLL for (int k = 0; k < 9; ++k) {
        const int ey = k % 3, ez = k / 3;
        const uint m = bad & MY[ey] & MZ[ez];
        const bool lo = (m & 0x55u) == 0u, hi = (m & 0xAAu) == 0u;
        const float wx = (lo && hi) ? 1.0f : max(lo ? 1.0f - fr3.x : 0.0f, hi ? fr3.x : 0.0f);
        const float w = wx * WY[ey] * WZ[ez];
        if (w > best) { best = w; pick = int3((lo && hi) ? 2 : (lo && (!hi || fr3.x < 0.5f)) ? 0 : 1, ey, ez); }
    }
    ok = true;
    if (best <= 0.0f) {



        const float3 v0 = o + float3((float)(sc.x >> 2), (float)(sc.y >> 2), (float)(sc.z >> 2)) + 0.5f;
        float bd = 1.0e9f;
        float3 r1 = c;
        LOOP for (int d = 0; d < 27; ++d) {
            if ((mk & (1u << (uint)d)) == 0u) { continue; }
            const float3 vc = v0 + float3((float)(d % 3 - 1), (float)((d / 3) % 3 - 1), (float)(d / 9 - 1));
            const float3 e = vc - c;
            const float d2 = dot(e, e);
            if (d2 < bd) { bd = d2; r1 = vc; }
        }
        dbg = float3(0.03f, 0.012f, 0.0f);
        return r1;
    }
    float3 r = c;
    UNROLL for (uint a = 0u; a < 3u; ++a) {
        if (pick[a] == 0) { r[a] = i0[a] + 0.5f; } else if (pick[a] == 1) { r[a] = i0[a] + 1.5f; }
    }
    dbg = float3(0.0f, (pick.x != 2 || pick.y != 2) ? 0.03f : 0.0f, (pick.z != 2) ? 0.03f : 0.0f);
    return r;
}






float pgiWallBound(uint d, int s, float oa, float ca)
{
    const uint dm = d & 15u, dp = (d >> 4u) & 15u;
    float lo = -1.0e9f, hi = 1.0e9f;
    if (dp < 15u) {
        const float x = oa + ((float)s + (float)dp) * 0.25f + 0.25f - 0.5f;
        hi = floor(x) + 0.5f + smoothstep(0.75f, 1.0f, frac(x));
    }
    if (dm < 15u) {
        const float x = oa + ((float)s - (float)dm + 1.0f) * 0.25f - 0.25f - 0.5f;
        lo = ceil(x) + 0.5f - smoothstep(0.75f, 1.0f, frac(-x));
    }
    return (lo <= hi) ? clamp(ca, lo, hi) : ca;
}
float4 pgiVolWindow(float3 N, float3 worldAbs, float3 bw, float invVox, float3 o, float base,
                    out float vis, out float3 lan, out float3 eIrr)
{

    sPgiE2 = f3(0.0f); sPgiI2 = f3(0.0f);

    vis = 1.0f;
    lan = f3(0.0f);
    eIrr = f3(0.0f);
    const float4 P2 = gShadowParams.pgiParams2;
    const float VX = P2.y, VZ = P2.z;






    {
        const uint fl0 = (uint)(gShadowParams.pgiParams1.w + 0.5f);
        const float3 r0 = worldAbs * invVox - o;
        const float3 dims = float3(VX, VX, VZ);
        const float3 m0 = ((fl0 & (2097152u | 4194304u)) != 0u) ? dims : f3(16.0f);
        if ((fl0 & (16384u | 8388608u | 16777216u)) == 0u
            && (any(r0 < -m0) || any(r0 > dims + m0))) {
            if (base < 0.5f) { sPgiVolEdge = 0.0f; }
            return f4(0.0f);
        }
    }







    const float wq = P2.w - 1.0f;
    const float vk = floor(wq * 0.25f);
    const float3 eyeG = gFrameData.lodEye.xyz + gShadowParams.pgiVisEye.xyz;
    const float3 Vd = normalize(eyeG - worldAbs);



    const float3 nn = normalize(N);
    float3 bd = lerp(nn, Vd, vk * 0.125f * saturate(1.0f - nn.z));
    bd = (dot(bd, bd) > 1.0e-6f) ? normalize(bd) : Vd;



    if ((((uint)(gShadowParams.pgiParams1.w + 0.5f)) & 512u) != 0u) { bd = nn + Vd; }


    if ((((uint)(gShadowParams.pgiParams1.w + 0.5f)) & 1024u) != 0u) { bd = float3(nn.x, nn.y, max(nn.z, 0.0f)) + Vd; }
    float3 push = bd * ((wq - 4.0f * vk) / invVox);




    if ((((uint)(gShadowParams.pgiParams1.w + 0.5f)) & 4096u) != 0u) {
        const float pl = length(push), cap = 0.75f * length(eyeG - worldAbs);
        if (pl > cap) { push *= cap / max(pl, 1.0e-3f); }
    }
    float3 c = (worldAbs + push) * invVox;



    if ((((uint)(gShadowParams.pgiParams1.w + 0.5f)) & 2048u) != 0u) {
        c = clamp(c, min(worldAbs, eyeG) * invVox, max(worldAbs, eyeG) * invVox);
    }


    if ((((uint)(gShadowParams.pgiParams1.w + 0.5f)) & 8u) != 0u) {


        const float3 nsb = (dot(sPgiSmoothN, sPgiSmoothN) > 0.25f) ? normalize(sPgiSmoothN) : nn;
        const float3 cs = worldAbs * invVox;
        const float3 g0 = cs - 0.5f + step(f3(0.0f), nsb);
        float3 fr = floor(g0) + 0.5f;



        if ((((uint)(gShadowParams.pgiParams1.w + 0.5f)) & 524288u) != 0u) { fr += smoothstep(f3(0.75f), f3(1.0f), frac(g0)); }
        c = lerp(c, fr, smoothstep(f3(0.5f), f3(0.8f), abs(nsb)));
    }







    const uint evF = (uint)(gShadowParams.pgiParams1.w + 0.5f);
    if (base < 0.5f && (evF & 8192u) != 0u) {
        const bool inv = (evF & 16384u) != 0u;




        const uint passes = ((evF & 131072u) != 0u && !inv) ? 2u : 1u;
        for (uint pass = 0u; pass < passes; ++pass) {
            const float3 g = c - 0.5f;
            const float3 i0 = floor(g), fr3 = g - i0;
            float3 hi = f3(0.0f);
            float tot = 0.0f;
            UNROLL for (uint b = 0u; b < 8u; ++b) {
                const float3 bb = float3((float)(b & 1u), (float)((b >> 1u) & 1u), (float)((b >> 2u) & 1u));
                const float3 ic = i0 + bb;
                const float3 sc = ic - float3(VX, VX, VZ) * floor(ic / float3(VX, VX, VZ));
                const float sv = gPgiVol.Load(int4((int)sc.x, (int)sc.y, (int)(18.0f * VZ + sc.z), 0)).x;
                const float3 wa = lerp(f3(1.0f) - fr3, fr3, bb);
                const float wv = wa.x * wa.y * wa.z * (inv ? (1.0f - sv) : sv);
                hi += bb * wv;
                tot += wv;
            }
            if (tot > 1.0e-4f) { c = i0 + 0.5f + hi / tot; break; }
            if (inv) { return f4(0.0f); }


            if (pass + 1u < passes) { c = (worldAbs + Vd * (0.5f / invVox)) * invVox; }
        }
    }






    if (base < 0.5f && (evF & 262144u) != 0u) {
        const float3 ng = (dot(sPgiSmoothN, sPgiSmoothN) > 0.25f) ? normalize(sPgiSmoothN) : nn;
        const float3 rc = floor(worldAbs * invVox + ng * 0.5f);
        const float3 sr = rc - float3(VX, VX, VZ) * floor(rc / float3(VX, VX, VZ));
        const uint side = (uint)(gPgiVol.Load(int4((int)sr.x, (int)sr.y, (int)(19.0f * VZ + sr.z), 0)).w + 0.5f);
        if (side != 0u && side < 64u) {
            const float3 ctr = rc + 0.5f;
            if ((side & 1u) != 0u) { c.x = max(c.x, ctr.x); }
            if ((side & 2u) != 0u) { c.x = min(c.x, ctr.x); }
            if ((side & 4u) != 0u) { c.y = max(c.y, ctr.y); }
            if ((side & 8u) != 0u) { c.y = min(c.y, ctr.y); }
            if ((side & 16u) != 0u) { c.z = max(c.z, ctr.z); }
            if ((side & 32u) != 0u) { c.z = min(c.z, ctr.z); }
        }
    }






    bool cornersOn = base < 0.5f && (evF & 1048576u) != 0u;



    if (cornersOn && (evF & 2097152u) != 0u) {
        const float3 nq = (dot(sPgiSmoothN, sPgiSmoothN) > 0.25f) ? normalize(sPgiSmoothN) : nn;
        cornersOn = false;
        if (abs(nq.z) > 0.7f) {
            const int3 qc = int3(floor((worldAbs * invVox - o) * 4.0f + nq));
            if (qc.x >= 0 && qc.y >= 0 && qc.z >= 0 && qc.x < 128 && qc.y < 128 && qc.z < 64) {
                const uint qk = gPgiWallDistV.Load(int4(qc.x, qc.y, qc.z, 0));
                const uint dmin = min(min(qk & 15u, (qk >> 4u) & 15u), min((qk >> 8u) & 15u, (qk >> 12u) & 15u));
                cornersOn = dmin <= 6u;
            }
        }
    }
    if (cornersOn) {
        const float3 nw = (dot(sPgiSmoothN, sPgiSmoothN) > 0.25f) ? normalize(sPgiSmoothN) : nn;
        const float3 s0 = (worldAbs * invVox - o) * 4.0f + nw;
        const float3 g = c - 0.5f;
        const float3 i0 = floor(g), fr3 = g - i0;
        float3 hi = f3(0.0f);
        float tot = 0.0f, wAll = 0.0f;


        const int3 sc0 = int3(floor(s0));
        uint occ0 = 0u;
        if (sc0.x >= 0 && sc0.y >= 0 && sc0.z >= 0 && sc0.x < 128 && sc0.y < 128 && sc0.z < 64) { occ0 = gPgiWallV.Load(int4(sc0.x, sc0.y, sc0.z, 0)); }
        UNROLL for (uint b = 0u; b < 8u; ++b) {
            const float3 bb = float3((float)(b & 1u), (float)((b >> 1u) & 1u), (float)((b >> 2u) & 1u));
            const float3 wa = lerp(f3(1.0f) - fr3, fr3, bb);
            const float w = wa.x * wa.y * wa.z;
            wAll += w;
            if (w < 1.0e-4f) { continue; }
            const float3 e1 = (i0 + bb + 0.5f - o) * 4.0f;
            const float3 dv = e1 - s0;
            const uint ns = min((uint)ceil(length(dv) * 2.0f), 16u);
            bool lead = occ0 != 0u, clear = true;
            for (uint k = 1u; k <= ns && clear; ++k) {
                const int3 wc = int3(floor(s0 + dv * ((float)k / (float)ns)));
                uint occ = 0u;
                if (wc.x >= 0 && wc.y >= 0 && wc.z >= 0 && wc.x < 128 && wc.y < 128 && wc.z < 64) { occ = gPgiWallV.Load(int4(wc.x, wc.y, wc.z, 0)); }
                if (occ == 0u) { lead = false; }
                else if (!lead) { clear = false; }
            }
            if (clear) { hi += bb * w; tot += w; }
        }
        if (tot > 1.0e-4f && tot < wAll - 1.0e-4f) { c = i0 + 0.5f + hi / tot; }
    }




    const float3 cPreWall = c;


    const bool wcDbg = (evF & (4194304u | 8388608u)) == 8388608u;
    float3 wcCol = f3(-1.0f);
    if (base < 0.5f && (evF & 2097152u) != 0u) {
        const float3 cPre = c;
        const float3 nw = (dot(sPgiSmoothN, sPgiSmoothN) > 0.25f) ? normalize(sPgiSmoothN) : nn;
        const float3 sb = (worldAbs * invVox - o) * 4.0f;


        int3 sc = int3(floor(sb + nw));
        uint pk = 1u << 24u;
        const float3 offs[4] = { nw, 2.0f * nw, nw + float3(0.0f, 0.0f, 1.0f), nw - float3(0.0f, 0.0f, 1.0f) };
        UNROLL for (uint t = 0u; t < 4u; ++t) {
            const int3 q = int3(floor(sb + offs[t]));
            if ((pk & (1u << 24u)) != 0u && q.x >= 0 && q.y >= 0 && q.z >= 0 && q.x < 128 && q.y < 128 && q.z < 64) {
                const uint v = gPgiWallDistV.Load(int4(q.x, q.y, q.z, 0));
                if ((v & (1u << 24u)) == 0u) { pk = v; sc = q; }
            }
        }




        const bool zOnly = (evF & 4194304u) != 0u || wcDbg;
        if (zOnly && (pk & (1u << 24u)) != 0u) {
            sc = int3(floor(sb + nw));
            if (sc.x >= 0 && sc.y >= 0 && sc.z >= 0 && sc.x < 128 && sc.y < 128 && sc.z < 64) { pk = gPgiWallDistV.Load(int4(sc.x, sc.y, sc.z, 0)) & ~(1u << 24u); }
        }
        {
            if ((pk & (1u << 24u)) == 0u) {



                const bool flatSides = (evF & 8388608u) != 0u && abs(nw.z) > 0.7f;
                const uint a0 = (zOnly && !flatSides) ? 2u : 0u;
                for (uint a = a0; a < 3u; ++a) {
                    if (a < 2u) {



                        const uint b = 1u - a;
                        float sum = pgiWallBound(pk >> (8u * a), sc[a], o[a], c[a]);
                        float cnt = 1.0f;
                        UNROLL for (int k = -2; k <= 2; ++k) {
                            if (k == 0) { continue; }
                            int3 q = sc; q[b] += k;
                            if (q.x < 0 || q.y < 0 || q.z < 0 || q.x >= 128 || q.y >= 128 || q.z >= 64) { continue; }
                            const uint v = gPgiWallDistV.Load(int4(q.x, q.y, q.z, 0));
                            if ((v & (1u << 24u)) != 0u) { continue; }
                            sum += pgiWallBound(v >> (8u * a), sc[a], o[a], c[a]);
                            cnt += 1.0f;
                        }
                        c[a] = sum / cnt;
                    } else {
                        c[a] = pgiWallBound(pk >> (8u * a), sc[a], o[a], c[a]);
                    }
                }
            }
        }
        if (wcDbg) {
            const float3 dc = abs(c - cPre);
            wcCol = float3(((pk & (1u << 24u)) != 0u) ? 0.03f : 0.0f, 0.03f * saturate(2.0f * max(dc.x, dc.y)), 0.03f * saturate(2.0f * dc.z)) + f3(0.002f);
        }
    }







    const bool wView = base < 0.5f && (evF & (2097152u | 4194304u | 8388608u)) == 8388608u;
    if (base < 0.5f && ((evF & (2097152u | 4194304u)) == 4194304u || wView) && !sPgiSkinned) {







        const bool fView = (evF & 16777216u) != 0u;
        const bool mDbg = (evF & 8388608u) != 0u && !wView && !fView;
        const float3 cCage = c;
        const float3 nw = (dot(sPgiSmoothN, sPgiSmoothN) > 0.25f) ? normalize(sPgiSmoothN) : nn;
        const float3 sb = (worldAbs * invVox - o) * 4.0f;
        int3 sc = int3(0, 0, 0);
        bool open = false, stepped = false;
        float3 spos = f3(0.5f);
        const float3 offs[4] = { nw, 2.0f * nw, nw + float3(0.0f, 0.0f, 1.0f), nw - float3(0.0f, 0.0f, 1.0f) };
        UNROLL for (uint t = 0u; t < 4u; ++t) {
            const int3 q = int3(floor(sb + offs[t]));
            if (!open && q.x >= 0 && q.y >= 0 && q.z >= 0 && q.x < 128 && q.y < 128 && q.z < 64) {
                if ((gPgiWallDistV.Load(int4(q.x, q.y, q.z, 0)) & (1u << 24u)) == 0u) { open = true; sc = q; spos = sb + offs[t]; }
            }
        }


        if (!open) {
            const float3 sp = sb + nw;
            const int3 q0 = int3(floor(sp));
            if (q0.x >= 0 && q0.y >= 0 && q0.z >= 0 && q0.x < 128 && q0.y < 128 && q0.z < 64) {
                const uint wv = gPgiWallV.Load(int4(q0.x, q0.y, q0.z, 0));
                const uint ax = min((wv >> 2u) & 3u, 2u);
                const bool sided = wv != 0u && abs(nw[ax]) < 0.7f;
                const float wp = ((float)(wv >> 4u) + 0.5f) / 16.0f;
                const int side = (frac(sp[ax]) < wp) ? -1 : 1;
                if (sided) {
                    UNROLL for (int k = 1; k <= 2; ++k) {
                        int3 q = q0; q[ax] += side * k;
                        if (!open && q.x >= 0 && q.y >= 0 && q.z >= 0 && q.x < 128 && q.y < 128 && q.z < 64) {
                            if ((gPgiWallDistV.Load(int4(q.x, q.y, q.z, 0)) & (1u << 24u)) == 0u) { open = true; stepped = true; sc = q; }
                        }
                    }
                }



                if (!open && wv != 0u) {
                    float bestD = 1.0e9f;
                    LOOP for (int n = 0; n < 27; ++n) {
                        const int3 q = q0 + int3(n % 3, (n / 3) % 3, n / 9) - 1;
                        if (n == 13 || q.x < 0 || q.y < 0 || q.z < 0 || q.x >= 128 || q.y >= 128 || q.z >= 64) { continue; }
                        const float3 qc = float3(q) + 0.5f;
                        const float3 dq = qc - sp;
                        const float d2 = dot(dq, dq);
                        if (d2 >= bestD || dot(qc - sb, nw) <= 0.0f) { continue; }
                        if (sided && (qc[ax] - ((float)q0[ax] + wp)) * (float)side <= 0.0f) { continue; }
                        if ((gPgiWallDistV.Load(int4(q.x, q.y, q.z, 0)) & (1u << 24u)) == 0u) { bestD = d2; sc = q; open = true; stepped = true; }
                    }
                }
            }
        }
        float3 dbg = float3(open ? 0.0f : 0.03f, 0.0f, 0.0f);
        if (open) {



            const uint mk0 = gPgiWallDistV.Load(int4(sc.x, sc.y, sc.z + 64, 0));
            bool ok0;
            const float3 c0 = pgiMaskHold(c, o, sc, mk0, dbg, ok0);
            if (ok0) { c = c0; }
            else {
                const float3 an = abs(nw);
                const uint ad = (an.x >= an.y && an.x >= an.z) ? 0u : (an.y >= an.z) ? 1u : 2u;
                const uint a1 = (ad + 1u) % 3u, a2 = (ad + 2u) % 3u;
                const float f1 = frac(spos[a1]) - 0.5f, f2 = frac(spos[a2]) - 0.5f;
                const bool first1 = abs(f1) >= abs(f2);
                bool got = false;
                LOOP for (uint k = 1u; k < 4u && !got; ++k) {
                    int3 q = sc;
                    const bool m1 = (k == 3u) || ((k == 1u) == first1), m2 = (k == 3u) || ((k == 1u) != first1);
                    if (m1) { q[a1] += (f1 < 0.0f) ? -1 : 1; }
                    if (m2) { q[a2] += (f2 < 0.0f) ? -1 : 1; }
                    if (q.x < 0 || q.y < 0 || q.z < 0 || q.x >= 128 || q.y >= 128 || q.z >= 64) { continue; }
                    float3 dk;
                    bool ok;
                    const float3 ck = pgiMaskHold(c, o, q, gPgiWallDistV.Load(int4(q.x, q.y, q.z + 64, 0)), dk, ok);
                    if (ok) { c = ck; got = true; dbg = dk; }
                }
                if (!got) { dbg = float3(0.03f, 0.03f, 0.0f); }
            }
        }
        if (mDbg) { wcCol = dbg + f3(0.002f) + (stepped ? float3(0.02f, 0.0f, 0.02f) : f3(0.0f)); }
        if (fView) {
            const float vS = 0.9f / max(gShadowParams.calParams.y, 1.0e-4f);
            float3 fc = f3(0.2f * vS);
            if (open && (evF & 8388608u) != 0u) {
                const uint dE = gPgiWallDistV.Load(int4(sc.x, sc.y, sc.z + 128, 0));
                const float t = (float)dE;
                fc = (dE >= 0xFFFFu) ? float3(1.0f, 0.0f, 1.0f)
                   : (t < 16.0f) ? lerp(float3(0.0f, 1.0f, 0.0f), float3(1.0f, 1.0f, 0.0f), t / 16.0f)
                   : (t < 32.0f) ? lerp(float3(1.0f, 1.0f, 0.0f), float3(1.0f, 0.0f, 0.0f), (t - 16.0f) / 16.0f)
                   : lerp(float3(1.0f, 0.0f, 0.0f), float3(0.4f, 0.0f, 1.0f), saturate((t - 32.0f) / 32.0f));
                fc *= ((((dE >> 2u) & 1u) != 0u) ? 1.0f : 0.5f) * vS;
            } else if (open) {
                const uint mkF = gPgiWallDistV.Load(int4(sc.x, sc.y, sc.z + 64, 0));
                const int3 cb = int3(floor(cCage - 0.5f) - o) - int3(sc.x >> 2, sc.y >> 2, sc.z >> 2);
                float nSet = 0.0f, nFar = 0.0f, nCut = 0.0f, nOut = 0.0f;
                LOOP for (uint b = 0u; b < 8u; ++b) {
                    const int3 d3 = cb + int3((int)(b & 1u), (int)((b >> 1u) & 1u), (int)((b >> 2u) & 1u));
                    if (any(d3 < int3(-1, -1, -1)) || any(d3 > int3(1, 1, 1))) { nOut += 1.0f; continue; }
                    const int d = (d3.x + 1) + 3 * (d3.y + 1) + 9 * (d3.z + 1);
                    const uint D = (gPgiWallDistV.Load(int4(sc.x, sc.y, 192 + sc.z * 5 + d / 6, 0)) >> (uint)(5 * (d % 6))) & 31u;
                    if ((mkF & (1u << (uint)d)) != 0u) { nSet += 1.0f; } else if (D < 31u) { nFar += 1.0f; } else { nCut += 1.0f; }
                }
                fc = (float3(nCut, nSet, nFar) * (1.0f / 8.0f) + f3(nOut * (0.25f / 8.0f))) * vS;
            }
            wcCol = fc;
        }
    }
    if (wcCol.x >= 0.0f) { eIrr = wcCol; return float4(wcCol, 1.0f); }



    if (any(c != cPreWall)) {
        const float czh = c.z - 0.5f;
        const float zh = floor(czh), th = czh - zh;
        const float h0 = zh - VZ * floor(zh / VZ), h1 = (zh + 1.0f) - VZ * floor((zh + 1.0f) / VZ);
        const float mh = lerp( gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(c.xy / VX, (float)((base + 7.0f) * VZ + h0)), 0.0f) .x,  gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(c.xy / VX, (float)((base + 7.0f) * VZ + h1)), 0.0f) .x, th);
        if (mh < 0.05f) { c = cPreWall; }
    }
    const float3 r = c - o;
    const float3 e = min(r, float3(VX, VX, VZ) - r);
    const float edge = min(saturate((min(e.x, e.y) - 1.0f) / ((base < 0.5f) ?  4.0f  : 1.0f)), saturate(e.z * 2.0f - 1.0f));
    if (base < 0.5f) { sPgiVolEdge = edge; }
    if (edge <= 0.0f) { return f4(0.0f); }
    const float2 uv = c.xy / VX;
    const float cz = c.z - 0.5f;
    const float z0 = floor(cz), t = cz - z0;
    const float s0 = z0 - VZ * floor(z0 / VZ), s1 = (z0 + 1.0f) - VZ * floor((z0 + 1.0f) / VZ);
    const float4 m = lerp( gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)((base + 7.0f) * VZ + s0)), 0.0f) ,  gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)((base + 7.0f) * VZ + s1)), 0.0f) , t);
    if (wView) {
        const float3 wc = (m.x < 0.05f) ? float3(0.03f, 0.0f, 0.0f) : (m.x < 0.25f) ? float3(0.03f, 0.03f, 0.0f) : (m.x < 1.0f) ? float3(0.0f, 0.03f, 0.0f) : float3(0.0f, 0.0f, 0.03f);
        eIrr = wc; vis = 0.0f; lan = f3(0.0f);
        return float4(wc, 1.0f);
    }
    if (m.x < 1.0e-3f) { return f4(0.0f); }
    const float inv = 1.0f / m.x;
    vis = saturate(m.y * inv);
    const float4 lanS = lerp( gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)((base + 8.0f) * VZ + s0)), 0.0f) ,  gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)((base + 8.0f) * VZ + s1)), 0.0f) , t);
    lan = lanS.rgb * inv;



    float dirG = 1.0f;
    if ((((uint)(gShadowParams.pgiParams1.w + 0.5f)) & 256u) != 0u) {



        const float3 nw = (dot(sPgiSmoothN, sPgiSmoothN) > 0.25f) ? normalize(sPgiSmoothN) : nn;
        float3 pd = float3(m.z, m.w, lanS.w) * inv;



        if ((((uint)(gShadowParams.pgiParams1.w + 0.5f)) & 65536u) != 0u) {
            const float3 cg = worldAbs * invVox + nw * 0.5f;
            const float3 rg = cg - o;
            if (all(rg >= f3(0.0f)) && all(rg < float3(VX, VX, VZ))) {
                const float2 uvg = cg.xy / VX;
                const float czg = cg.z - 0.5f;
                const float zg = floor(czg), tg = czg - zg;
                const float g0 = zg - VZ * floor(zg / VZ), g1 = (zg + 1.0f) - VZ * floor((zg + 1.0f) / VZ);
                const float4 mg = lerp( gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uvg, (float)((base + 7.0f) * VZ + g0)), 0.0f) ,  gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uvg, (float)((base + 7.0f) * VZ + g1)), 0.0f) , tg);
                const float4 lg = lerp( gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uvg, (float)((base + 8.0f) * VZ + g0)), 0.0f) ,  gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uvg, (float)((base + 8.0f) * VZ + g1)), 0.0f) , tg);
                if (mg.x >= 1.0e-3f) { pd = float3(mg.z, mg.w, lg.w) / mg.x; }
            }
        }
        dirG = saturate(1.0f + 2.0f * dot(nw, pd));
        lan *= dirG;
    }
    float4 q[7];
    UNROLL for (int k = 0; k < 7; ++k) {
        q[k] = lerp( gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)((base + (float)k) * VZ + s0)), 0.0f) ,  gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)((base + (float)k) * VZ + s1)), 0.0f) , t) * inv;
    }
    const float3 n = normalize(N);
    const float Y[9] = { bw.x * 0.282095f, bw.y * 0.488603f * n.y, bw.y * 0.488603f * n.z, bw.y * 0.488603f * n.x,
                         bw.z * 1.092548f * n.x * n.y, bw.z * 1.092548f * n.y * n.z, bw.z * 0.315392f * (3.0f * n.z * n.z - 1.0f),
                         bw.z * 1.092548f * n.x * n.z, bw.z * 0.546274f * (n.x * n.x - n.y * n.y) };
    const float f[28] = { q[0].x, q[0].y, q[0].z, q[0].w, q[1].x, q[1].y, q[1].z, q[1].w,
                          q[2].x, q[2].y, q[2].z, q[2].w, q[3].x, q[3].y, q[3].z, q[3].w,
                          q[4].x, q[4].y, q[4].z, q[4].w, q[5].x, q[5].y, q[5].z, q[5].w,
                          q[6].x, q[6].y, q[6].z, q[6].w };
    float3 E = f3(0.0f);
    UNROLL for (int b = 0; b < 9; ++b) { E += float3(f[3 * b + 0], f[3 * b + 1], f[3 * b + 2]) * Y[b]; }
    const float Yi[9] = { 0.282095f, 0.488603f * n.y, 0.488603f * n.z, 0.488603f * n.x,
                          1.092548f * n.x * n.y, 1.092548f * n.y * n.z, 0.315392f * (3.0f * n.z * n.z - 1.0f),
                          1.092548f * n.x * n.z, 0.546274f * (n.x * n.x - n.y * n.y) };
    float3 Ei = f3(0.0f);
    UNROLL for (int b = 0; b < 9; ++b) { Ei += float3(f[3 * b + 0], f[3 * b + 1], f[3 * b + 2]) * Yi[b]; }
    eIrr = max(Ei, f3(0.0f)) * dirG;

    pgiEval2(f, dirG);

    return float4(max(E, f3(0.0f)) * dirG, saturate(m.x) * edge);
}










float4 pgiFlowWindow(float3 N, float3 worldAbs, float3 bw, out float vis, out float3 lan, out float3 eIrr)
{

    sPgiE2 = f3(0.0f); sPgiI2 = f3(0.0f);

    vis = 1.0f;
    lan = f3(0.0f);
    eIrr = f3(0.0f);
    const float4 P2 = gShadowParams.pgiParams2;
    const float VX = P2.y, VZ = P2.z;
    const float3 n = normalize(N);
    const float3 nw = (dot(sPgiSmoothN, sPgiSmoothN) > 0.25f) ? normalize(sPgiSmoothN) : n;
    const float3 r = worldAbs * P2.x - gShadowParams.pgiParams3.xyz;
    const float3 e = min(r, float3(VX, VX, VZ) - r);
    const float edge = min(saturate((min(e.x, e.y) - 1.0f) /  4.0f ), saturate(e.z * 2.0f - 1.0f));
    sPgiVolEdge = edge;
    if (edge <= 0.0f) { return f4(0.0f); }




    const float FZ = 4.0f * VZ;








    const float escMode = floor(gShadowParams.pgiFine1.w * 0.25f);
    const bool escSolid = escMode > 0.5f;




    const bool escEmpty = escMode > 2.5f;
    const float fView = gShadowParams.pgiFine1.w - 4.0f * escMode;
    float3 dUp = nw + float3(0.0f, 0.0f, 1.0f);
    dUp = (dot(dUp, dUp) > 0.09f) ? normalize(dUp) : float3(0.0f, 0.0f, 1.0f);
    float4 pl[10];
    UNROLL for (int k0 = 0; k0 < 10; ++k0) { pl[k0] = f4(0.0f); }
    float tw = 1.0f;
    for (int tap = 0; tap < 3; ++tap) {
        const float3 q = (escMode > 1.5f && tap > 0) ? r * 4.0f + dUp * (1.25f * (float)tap)
                                                      : r * 4.0f + nw * (gShadowParams.pgiFine1.z * (float)(1 << tap));
        const float2 uv = q.xy / (4.0f * VX);
        const float cz = clamp(q.z - 0.5f, 0.0f, FZ - 1.0f);
        const float s0 = floor(cz), t = cz - s0, s1 = min(s0 + 1.0f, FZ - 1.0f);
        float tapPr = 0.0f;
        UNROLL for (int k1 = 0; k1 < 10; ++k1) {
            const float4 sk = lerp( gPgiFlowV.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)((float)k1 * FZ + s0)), 0.0f) ,  gPgiFlowV.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)((float)k1 * FZ + s1)), 0.0f) , t);
            pl[k1] += tw * sk;
            if (k1 == 9) { tapPr = sk.x; }
        }
        tw *= 1.0f - saturate(pl[9].x * 4.0f);
        if (escSolid) {
            const int3 qc = int3(floor(q));
            const bool inMap = all(qc >= int3(0, 0, 0)) && qc.x < 128 && qc.y < 128 && qc.z < 64;
            const bool solidC = !inMap || (gPgiWallDistV.Load(int4(qc.x, qc.y, qc.z, 0)) & (1u << 24u)) != 0u;
            if (!inMap || (!solidC && !(escEmpty && tapPr < 0.05f))) { break; }
        }
        if (tw <= 0.0f) { break; }
    }
    const float4 m = pl[7];


    if (fView > 1.5f) {
        float3 wc = f3(0.0f);
        UNROLL for (int tp = 0; tp < 3; ++tp) {
            const int3 qc = int3(floor((escMode > 1.5f && tp > 0) ? r * 4.0f + dUp * (1.25f * (float)tp)
                                                                  : r * 4.0f + nw * (gShadowParams.pgiFine1.z * (float)(1 << tp))));
            if (all(qc >= int3(0, 0, 0)) && qc.x < 128 && qc.y < 128 && qc.z < 64) {
                if ((gPgiWallDistV.Load(int4(qc.x, qc.y, qc.z, 0)) & (1u << 24u)) != 0u) { wc[tp] = 1.0f; }
            }
        }
        wc = (wc * 0.8f + 0.1f) * (0.9f / max(gShadowParams.calParams.y, 1.0e-6f));
        eIrr = wc; vis = 0.0f;
        return float4(wc, 1.0f);
    }
    const float pr = pl[9].x;
    const float fS = max(gShadowParams.pgiFine1.x, 1.0f);
    if (fView > 0.5f) {
        const float3 wc = ((pr < 0.05f) ? float3(0.03f, 0.0f, 0.0f) : (pr < 0.25f) ? float3(0.03f, 0.03f, 0.0f) : (pr < 0.999f) ? float3(0.0f, 0.03f, 0.0f) : float3(0.0f, 0.0f, 0.03f))
                          * (30.0f * 0.9f / max(gShadowParams.calParams.y, 1.0e-6f));
        eIrr = wc; vis = 0.0f;
        return float4(wc, 1.0f);
    }
    if (pr < 1.0e-6f || m.x < 1.0e-3f * pr * fS) { return f4(0.0f); }
    const float inv = 1.0f / m.x;
    vis = saturate(m.y * inv);
    const float4 lanS = pl[8];
    lan = lanS.rgb * inv;
    float dirG = 1.0f;
    if ((((uint)(gShadowParams.pgiParams1.w + 0.5f)) & 256u) != 0u) {
        dirG = saturate(1.0f + 2.0f * dot(nw, float3(m.z, m.w, lanS.w) * inv));
        lan *= dirG;
    }
    float4 qp[7];
    UNROLL for (int k = 0; k < 7; ++k) { qp[k] = pl[k] * inv; }
    const float Yi[9] = { 0.282095f, 0.488603f * n.y, 0.488603f * n.z, 0.488603f * n.x,
                          1.092548f * n.x * n.y, 1.092548f * n.y * n.z, 0.315392f * (3.0f * n.z * n.z - 1.0f),
                          1.092548f * n.x * n.z, 0.546274f * (n.x * n.x - n.y * n.y) };
    const float bb[9] = { bw.x, bw.y, bw.y, bw.y, bw.z, bw.z, bw.z, bw.z, bw.z };
    const float f[28] = { qp[0].x, qp[0].y, qp[0].z, qp[0].w, qp[1].x, qp[1].y, qp[1].z, qp[1].w,
                          qp[2].x, qp[2].y, qp[2].z, qp[2].w, qp[3].x, qp[3].y, qp[3].z, qp[3].w,
                          qp[4].x, qp[4].y, qp[4].z, qp[4].w, qp[5].x, qp[5].y, qp[5].z, qp[5].w,
                          qp[6].x, qp[6].y, qp[6].z, qp[6].w };
    float3 E = f3(0.0f), Ei = f3(0.0f);
    UNROLL for (int b = 0; b < 9; ++b) {
        const float3 cf = float3(f[3 * b + 0], f[3 * b + 1], f[3 * b + 2]) * Yi[b];
        E += cf * bb[b];
        Ei += cf;
    }
    eIrr = max(Ei, f3(0.0f)) * dirG;

    pgiEval2(f, dirG);

    return float4(max(E, f3(0.0f)) * dirG, saturate(m.x / (pr * fS)) * edge);
}
float4 pgiVolCascades(float3 N, float3 worldAbs, out float vis, out float3 lan, float3 bw, out float3 eIrr)
{
    const float4 P2 = gShadowParams.pgiParams2;
    if (gShadowParams.pgiFine1.z > 0.0f) { return pgiFlowWindow(N, worldAbs, bw, vis, lan, eIrr); }
    const float4 C = pgiVolWindow(N, worldAbs, bw, P2.x, gShadowParams.pgiParams3.xyz, 0.0f, vis, lan, eIrr);
    if (gShadowParams.pgiFine1.x < 0.5f) { return C; }
    float visF; float3 lanF, eIrrF;

    const float3 E2C = sPgiE2, I2C = sPgiI2;

    const float4 F = pgiVolWindow(N, worldAbs, bw, gShadowParams.pgiFine0.x, gShadowParams.pgiFine0.yzw, 9.0f, visF, lanF, eIrrF);
    const float wF = saturate(F.a);

    if (wF <= 0.0f) { sPgiE2 = E2C; sPgiI2 = I2C; return C; }
#line 1380 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    const float wC = saturate(C.a) * (1.0f - wF);
    const float a = wC + wF;
    const float ia = 1.0f / a;
    vis = (wC * vis + wF * visF) * ia;
    lan = (wC * lan + wF * lanF) * ia;
    eIrr = (wC * eIrr + wF * eIrrF) * ia;

    sPgiE2 = (wC * E2C + wF * sPgiE2) * ia;
    sPgiI2 = (wC * I2C + wF * sPgiI2) * ia;

    return float4((wC * C.rgb + wF * F.rgb) * ia, a);
}






float4 pgiVisLookup(float3 N, float3 worldAbs, float3 bw, out float3 eIrr)
{
    eIrr = f3(0.0f);
    const float3 n = normalize(N);
    const float4 V0 = gShadowParams.pgiVis0;
    const float4 P2 = gShadowParams.pgiParams2;
    const float3 Q = worldAbs + n * V0.y;

    const float3 c = floor(Q * P2.x);
    const float3 r = c - gShadowParams.pgiParams3.xyz;
    const float3 dims = float3(P2.y, P2.y, P2.z);
    if (any(r < f3(0.0f)) || any(r >= dims)) { return f4(0.0f); }
    const int3 id = int3(c - dims * floor(c / dims));
    const uint4 l0 = gPgiVisList.Load(int4(id.xy, id.z, 0));
    const uint4 l1 = gPgiVisList.Load(int4(id.xy, id.z + (int)P2.z, 0));
    const uint list[8] = { l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w };

    const float cz = Q.z * P2.x - 0.5f, z0 = floor(cz);
    const float s0 = z0 - P2.z * floor(z0 / P2.z), s1 = (z0 + 1.0f) - P2.z * floor((z0 + 1.0f) / P2.z);
    const float2 uvR = Q.xy * P2.x / P2.y;
    const float R = lerp( gPgiVisR.SampleLevel(gSamplerBilinearWrap, float3(uvR, (float)(s0)), 0.0f) .r,  gPgiVisR.SampleLevel(gSamplerBilinearWrap, float3(uvR, (float)(s1)), 0.0f) .r, cz - z0);
    const float dbg = gShadowParams.pgiVis1.y;
    float4 acc[7];
    UNROLL for (uint k = 0u; k < 7u; ++k) { acc[k] = f4(0.0f); }
    float sumW = 0.0f, nList = 0.0f, nSeen = 0.0f;
    const float G = gShadowParams.pgiParams0.w;
    const uint uG = (uint)G;
    const float2 atlas = float2((float)( 48u  *  34u ), (float)( 24u  *  34u ));
    float3 dbgC = f3(0.0f);
    for (uint i = 0u; i < 8u; ++i) {
        const uint p = list[i];
        if (p >=  2047u ) { break; }
        const float4 pr = gPgiVisProbes[p];
        if (pr.w < 0.5f || pr.w > 2.5f) { continue; }
        nList += 1.0f;
        const float3 toP = pr.xyz - Q;
        const float dd = dot(toP, toP);
        if (dd >= R * R) { continue; }
        const float dist = sqrt(max(dd, 1.0e-4f));
        const float3 dir = toP / dist;
        const float k1 = 1.0f - dd / (R * R);
        float wgt = k1 * k1;
        const float bf = 0.5f + 0.5f * dot(dir, n);
        wgt *= bf * bf + 0.2f;

        const float3 aP = abs(dir);
        const uint f = (aP.x >= aP.y && aP.x >= aP.z) ? (dir.x < 0.0f ? 0u : 1u)
                     : (aP.y >= aP.z) ? (dir.y < 0.0f ? 2u : 3u) : (dir.z < 0.0f ? 4u : 5u);
        const uint fmask = (uint)(frac(pr.w) * 128.0f + 0.5f) & 63u;
        float seen = 1.0f;
        float mean = 0.0f;
        if ((fmask & (1u << f)) != 0u) {
            const float2 t = (pgiOctEncode(-dir) * 0.5f + 0.5f) * (float) 32u ;
            const float2 m = SampleLvlTex2D(gPgiVisAtlas, gSamplerBilinearClamp, (float2(pgiVisTile(p)) + t) / atlas, 0).rg;
            const float dU = dist /  64.0f ;
            mean = m.x;
            if (dU > m.x) {
                const float floorV = V0.z * dU;
                const float var = max(abs(m.y - m.x * m.x), floorV * floorV);
                const float gap = dU - m.x;
                seen = pow(saturate(var / (var + gap * gap)), V0.w);
            }
        }


        if (dbg > 1.5f && dbg < 2.5f && nList < 1.5f) {
            dbgC = float3(1.0f - seen, seen, saturate(log2(max(mean, 0.125f) + 1.0f) / 6.0f));
        }
        wgt *= seen;
        nSeen += seen;
        const uint layer = p / (uG * uG), slot = p % (uG * uG), cx = slot % uG, cy = slot / uG;
        const float4 meta = gPgiSH.Load(int4((int)cx, (int)cy, (int)(14u + layer), 0));
        float4 q[7];
        UNROLL for (uint k = 0u; k < 7u; ++k) { q[k] = gPgiSH.Load(int4((int)cx, (int)cy, (int)(layer * 7u + k), 0)); }
        if (q[6].w > 0.5f) { continue; }

        UNROLL for (uint k = 0u; k < 7u; ++k) { acc[k] += wgt * q[k]; }
        sumW += wgt * meta.y;
    }

    if (dbg > 0.5f && dbg < 1.5f) { eIrr = float3(1.0f - nList / 8.0f, nSeen / max(nList, 1.0f), (nList < 0.5f) ? 1.0f : 0.0f); return float4(eIrr, 1.0f); }
    if (dbg > 1.5f && dbg < 2.5f) { eIrr = dbgC; return float4(dbgC, 1.0f); }
    if (sumW < 1.0e-6f) { return f4(0.0f); }
    const float inv = 1.0f / sumW;
    const float Y[9] = { bw.x * 0.282095f, bw.y * 0.488603f * n.y, bw.y * 0.488603f * n.z, bw.y * 0.488603f * n.x,
                         bw.z * 1.092548f * n.x * n.y, bw.z * 1.092548f * n.y * n.z, bw.z * 0.315392f * (3.0f * n.z * n.z - 1.0f),
                         bw.z * 1.092548f * n.x * n.z, bw.z * 0.546274f * (n.x * n.x - n.y * n.y) };
    const float Yi[9] = { 0.282095f, 0.488603f * n.y, 0.488603f * n.z, 0.488603f * n.x,
                          1.092548f * n.x * n.y, 1.092548f * n.y * n.z, 0.315392f * (3.0f * n.z * n.z - 1.0f),
                          1.092548f * n.x * n.z, 0.546274f * (n.x * n.x - n.y * n.y) };
    const float fl[28] = { acc[0].x, acc[0].y, acc[0].z, acc[0].w, acc[1].x, acc[1].y, acc[1].z, acc[1].w,
                           acc[2].x, acc[2].y, acc[2].z, acc[2].w, acc[3].x, acc[3].y, acc[3].z, acc[3].w,
                           acc[4].x, acc[4].y, acc[4].z, acc[4].w, acc[5].x, acc[5].y, acc[5].z, acc[5].w,
                           acc[6].x, acc[6].y, acc[6].z, acc[6].w };
    float3 E = f3(0.0f), Ei = f3(0.0f);
    UNROLL for (uint b = 0u; b < 9u; ++b) {
        const float3 cf = float3(fl[3u * b + 0u], fl[3u * b + 1u], fl[3u * b + 2u]) * inv;
        E += cf * Y[b];
        Ei += cf * Yi[b];
    }
    eIrr = max(Ei, f3(0.0f));
    return float4(max(E, f3(0.0f)), saturate(sumW / max(gShadowParams.pgiVis1.x, 1.0e-4f)));
}







float4 pgiGridLookup(float3 N, float3 worldAbs, float3 bw, out float3 eIrr)
{
    eIrr = f3(0.0f);
    const float3 n = normalize(N);
    const float4 V0 = gShadowParams.pgiVis0;
    const float4 G0 = gShadowParams.pgiGrid0;
    const float S = G0.x;
    const float3 Q = worldAbs + n * V0.y;


    const float3 g = Q / S - G0.yzw;
    const float3 rel = floor(g);
    const float3 al = g - rel;
    const float3 dims = float3((float) 32u , (float) 32u , (float) 16u );
    if (any(rel < f3(0.0f)) || any(rel >= dims - 1.0f)) { return f4(0.0f); }
    const int3 b = int3(rel);
    const float dbg = gShadowParams.pgiVis1.y;
    const float G = gShadowParams.pgiParams0.w;
    const uint uG = (uint)G;
    const float2 atlas = float2((float)( 48u  *  34u ), (float)( 24u  *  34u ));



    const bool sideOn = gShadowParams.ddgiR2.y > 0.5f;
    uint sideW = 0u;
    if (sideOn) {
        const int3 sc = int3(floor(g * ((float) 4u  * max(1.0f, floor(gShadowParams.pgiVis1.z + 0.5f)))));
        if (any(sc < int3(0, 0, 0)) || sc.x >= (int) 128u  || sc.y >= (int) 128u  || sc.z >= (int) 64u ) { return f4(0.0f); }
        sideW = gPgiSideCell[(uint)sc.x +  128u  * ((uint)sc.y +  128u  * (uint)sc.z)];
        if (sideW == 0u) { return f4(0.0f); }
    }
    float4 acc[7];
    UNROLL for (uint k = 0u; k < 7u; ++k) { acc[k] = f4(0.0f); }
    float sumW = 0.0f, triIn = 0.0f, triReady = 0.0f, nIn = 0.0f, bestTri = -1.0f;
    float3 dbgC = float3(0.0f, 0.0f, 1.0f);
    for (uint i = 0u; i < 8u; ++i) {
        const int3 o = int3((int)(i & 1u), (int)((i >> 1u) & 1u), (int)(i >> 2u));
        const int3 c = b + o;
        uint side = 0u;
        if (sideOn) {
            const uint bits = (sideW >> (3u * i)) & 7u;
            if ((bits & 4u) == 0u) { continue; }
            side = bits & 3u;
        }
        const uint e = gPgiGridMap[(uint)c.x +  32u  * ((uint)c.y +  32u  * (uint)c.z) + side * ( 32u  *  32u  *  16u )];
        if (e == 0u) { continue; }
        const float3 t3 = lerp(f3(1.0f) - al, al, float3(o));
        const float tri = t3.x * t3.y * t3.z;
        triIn += tri; nIn += 1.0f;
        const uint p = e - 1u;
        const float4 pr = gPgiVisProbes[p];
        if (pr.w < 0.5f || pr.w > 2.5f) { continue; }
        const uint layer = p / (uG * uG), slot = p % (uG * uG), cx = slot % uG, cy = slot / uG;
        float4 q[7];
        UNROLL for (uint k = 0u; k < 7u; ++k) { q[k] = gPgiSH.Load(int4((int)cx, (int)cy, (int)(layer * 7u + k), 0)); }
        triReady += tri;
        if (q[6].w > 0.5f) { continue; }
        const float3 toP = pr.xyz - Q;
        const float dist = sqrt(max(dot(toP, toP), 1.0e-4f));
        const float3 dir = toP / dist;
        float wgt = 1.0f;
        const float bf = 0.5f + 0.5f * dot(normalize(pr.xyz - worldAbs), n);
        wgt *= bf * bf + 0.2f;
        const float3 aP = abs(dir);
        const uint f = (aP.x >= aP.y && aP.x >= aP.z) ? (dir.x < 0.0f ? 0u : 1u)
                     : (aP.y >= aP.z) ? (dir.y < 0.0f ? 2u : 3u) : (dir.z < 0.0f ? 4u : 5u);
        const uint fmask = (uint)(frac(pr.w) * 128.0f + 0.5f) & 63u;
        float seen = 1.0f, mean = 0.0f;
        if ((fmask & (1u << f)) != 0u) {
            const float2 t = (pgiOctEncode(-dir) * 0.5f + 0.5f) * (float) 32u ;
            const float2 m = SampleLvlTex2D(gPgiVisAtlas, gSamplerBilinearClamp, (float2(pgiVisTile(p)) + t) / atlas, 0).rg;
            const float dU = dist /  64.0f ;
            mean = m.x;
            if (dU > m.x) {
                const float floorV = V0.z * dU;
                const float var = max(abs(m.y - m.x * m.x), floorV * floorV);
                const float gap = dU - m.x;
                seen = pow(saturate(var / (var + gap * gap)), V0.w);
            }
        }
        if (tri > bestTri) { bestTri = tri; dbgC = float3(1.0f - seen, seen, saturate(log2(max(mean, 0.125f) + 1.0f) / 6.0f)); }
        wgt *= max(seen, 0.05f);
        wgt = max(wgt, 1.0e-6f);
        if (wgt < 0.2f) { wgt *= wgt * wgt * 25.0f; }
        wgt *= tri;
        UNROLL for (uint k = 0u; k < 7u; ++k) { acc[k] += wgt * q[k]; }
        const float4 meta = gPgiSH.Load(int4((int)cx, (int)cy, (int)(14u + layer), 0));
        sumW += wgt * meta.y;
    }


    if (dbg > 0.5f && dbg < 1.5f) { eIrr = float3(1.0f - nIn / 8.0f, triReady / max(triIn, 1.0e-6f), (nIn < 0.5f) ? 1.0f : 0.0f); return float4(eIrr, 1.0f); }
    if (dbg > 1.5f && dbg < 2.5f) { eIrr = dbgC; return float4(dbgC, 1.0f); }
    if (sumW < 1.0e-9f || triIn < 1.0e-6f) { return f4(0.0f); }
    const float inv = 1.0f / sumW;
    const float Y[9] = { bw.x * 0.282095f, bw.y * 0.488603f * n.y, bw.y * 0.488603f * n.z, bw.y * 0.488603f * n.x,
                         bw.z * 1.092548f * n.x * n.y, bw.z * 1.092548f * n.y * n.z, bw.z * 0.315392f * (3.0f * n.z * n.z - 1.0f),
                         bw.z * 1.092548f * n.x * n.z, bw.z * 0.546274f * (n.x * n.x - n.y * n.y) };
    const float Yi[9] = { 0.282095f, 0.488603f * n.y, 0.488603f * n.z, 0.488603f * n.x,
                          1.092548f * n.x * n.y, 1.092548f * n.y * n.z, 0.315392f * (3.0f * n.z * n.z - 1.0f),
                          1.092548f * n.x * n.z, 0.546274f * (n.x * n.x - n.y * n.y) };
    const float fl[28] = { acc[0].x, acc[0].y, acc[0].z, acc[0].w, acc[1].x, acc[1].y, acc[1].z, acc[1].w,
                           acc[2].x, acc[2].y, acc[2].z, acc[2].w, acc[3].x, acc[3].y, acc[3].z, acc[3].w,
                           acc[4].x, acc[4].y, acc[4].z, acc[4].w, acc[5].x, acc[5].y, acc[5].z, acc[5].w,
                           acc[6].x, acc[6].y, acc[6].z, acc[6].w };
    float3 E = f3(0.0f), Ei = f3(0.0f);
    UNROLL for (uint k = 0u; k < 9u; ++k) {
        const float3 cf = float3(fl[3u * k + 0u], fl[3u * k + 1u], fl[3u * k + 2u]) * inv;
        E += cf * Y[k];
        Ei += cf * Yi[k];
    }
    eIrr = max(Ei, f3(0.0f));
    return float4(max(E, f3(0.0f)), saturate(triReady / triIn));
}
#line 1659 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float4 pgiSideFetch(float3 N, float3 worldAbs, float3 bw, out float3 eIrr, bool spec)
{
    eIrr = f3(0.0f);
    const float3 n = normalize(N);
    const float3 rel = worldAbs - gFrameData.lodEye.xyz;
    const float4 cs = mul(gFrameData.viewProj, float4(rel, 1.0f));
    if (cs.w <= 1.0e-4f) { return f4(0.0f); }
    const float2 invScr = gFrameData.debugParams.yz;
    const float2 pix = float2(cs.x / cs.w * 0.5f + 0.5f, 0.5f - cs.y / cs.w * 0.5f) / max(invScr, f2(1.0e-6f));
    const float2 hc = (pix - 0.5f) * 0.5f;
    const int2 i0 = int2(floor(hc));
    const float2 fr = hc - float2(i0);
    const int2 mx = int2(GetDimensions(gPgiSideResM, NO_SAMPLER)) - int2(1, 1);
    const float myD = length(rel);
    const float tol = myD * 0.02f + 16.0f;
    int2 best = int2(-1, -1); float bestW = -1.0f; float4 bestM = f4(0.0f);
    int2 bestD = int2(-1, -1); float bestDW = -1.0f; float4 bestDM = f4(0.0f);







    const bool behindOk = (((uint)(max(gShadowParams.pgiVis1.w, 0.0f) + 0.5f) & 32u) != 0u)
                       && all(hc >= f2(-0.5f)) && all(hc <= float2(mx) + 0.5f);
    int2 bestB = int2(-1, -1); float bestBW = -1.0f; float4 bestBM = f4(0.0f);




    const bool nearOk = (((uint)(max(gShadowParams.pgiVis1.w, 0.0f) + 0.5f) & 128u) != 0u);
    int2 bestC = int2(-1, -1); float bestCd = 1.0e30f; float4 bestCM = f4(0.0f); int bestCk = -1;
    float wR[4];


    float wN[4], wD[4]; int2 tK[4]; float aK[4];
    UNROLL for (int k = 0; k < 4; ++k) {
        wN[k] = 0.0f; wD[k] = 0.0f; aK[k] = 0.0f; wR[k] = 0.0f;
        const int2 o = int2(k & 1, k >> 1);
        const int2 t = clamp(i0 + o, int2(0, 0), mx);
        tK[k] = t;
        const float4 m = LoadTex2D(gPgiSideResM, NO_SAMPLER, t, 0);
        if (m.x <= 0.0f) { continue; }
        const float3 rn = float3(m.z, m.w, ((m.y < 0.0f) ? -1.0f : 1.0f) * sqrt(saturate(1.0f - m.z * m.z - m.w * m.w)));
        const float wb = ((o.x == 1) ? fr.x : 1.0f - fr.x) * ((o.y == 1) ? fr.y : 1.0f - fr.y);
        {
            const float dd = abs(abs(m.y) - myD);
            if (nearOk && dd <= 8.0f * tol && dd < bestCd && (spec || dot(rn, n) >= 0.0f)) { bestCd = dd; bestC = t; bestCM = m; bestCk = k; }
        }
        if (abs(m.y) - myD > tol) {


            if (behindOk && abs(m.y) - myD <= max(4.0f * tol, 96.0f) && (spec || dot(rn, n) >= 0.7f)) {
                aK[k] = m.x; wR[k] = max(wb, 1.0e-4f);
                if (wb > bestBW) { bestBW = wb; bestB = t; bestBM = m; }
            }
            continue;
        }
        if (abs(abs(m.y) - myD) > tol) { continue; }
        aK[k] = m.x;
        wD[k] = max(wb, 1.0e-4f);
        if (wb > bestDW) { bestDW = wb; bestD = t; bestDM = m; }
        if (!spec && dot(rn, n) < 0.7f) { continue; }
        wN[k] = wD[k];
        if (wb > bestW) { bestW = wb; best = t; bestM = m; }
    }





    const bool byN = (best.x >= 0);
    if (best.x < 0) { best = bestD; bestM = bestDM; }
    const bool byB = (best.x < 0 && bestB.x >= 0);
    if (byB) { best = bestB; bestM = bestBM; }
    const bool byC = (best.x < 0 && bestC.x >= 0);
    if (byC) { best = bestC; bestM = bestCM; }







    bool wide = false;
    if (best.x < 0 && (((uint)(max(gShadowParams.pgiVis1.w, 0.0f) + 0.5f)) & 131072u) != 0u) {
        const int2 c0 = int2(floor(hc + 0.5f));
        float bd = 1.0e30f;
        int2 bW = int2(-1, -1); float4 bWM = f4(0.0f);
        for (int r = 1; r <=  5  && bW.x < 0; ++r) {
            for (int dy = -r; dy <= r; ++dy) {
                for (int dx = -r; dx <= r; dx += ((abs(dy) == r) ? 1 : 2 * r)) {
                    const int2 t = c0 + int2(dx, dy);
                    if (any(t < int2(0, 0)) || any(t > mx)) { continue; }
                    const float4 m = LoadTex2D(gPgiSideResM, NO_SAMPLER, t, 0);
                    if (m.x <= 0.0f) { continue; }
                    const float dd = abs(abs(m.y) - myD);
                    if (dd > 4.0f * tol || dd >= bd) { continue; }
                    const float3 rn = float3(m.z, m.w, ((m.y < 0.0f) ? -1.0f : 1.0f) * sqrt(saturate(1.0f - m.z * m.z - m.w * m.w)));
                    if (!spec && dot(rn, n) < -0.3f) { continue; }
                    bd = dd; bW = t; bWM = m;
                }
            }
        }
        if (bW.x >= 0) { best = bW; bestM = bWM; wide = true; }
    }


    if (!spec && gShadowParams.pgiVis1.y > 6.5f && gShadowParams.pgiVis1.y < 7.5f) {
        eIrr = (best.x < 0) ? float3(1.0f, 0.0f, 1.0f) : wide ? float3(0.0f, 1.0f, 1.0f) : float3(0.0f, 1.0f, 0.0f);
        return float4(eIrr, 1.0f);
    }
    if (best.x < 0) {
        if (!spec && gShadowParams.pgiVis1.y > 5.5f && gShadowParams.pgiVis1.y < 6.5f) { eIrr = float3(1.0f, 0.0f, 1.0f); return float4(eIrr, 1.0f); }
        return f4(0.0f);
    }


    const bool dbgSel = !spec && gShadowParams.pgiVis1.y > 4.5f && gShadowParams.pgiVis1.y < 6.5f;
    const bool blend = ((uint)(max(gShadowParams.pgiVis1.w, 0.0f) + 0.5f) & 1u) != 0u && !dbgSel && !wide;
    float wB[4]; float wSum = 0.0f, aBl = 0.0f;
    UNROLL for (int k = 0; k < 4; ++k) {
        wB[k] = byC ? ((k == bestCk) ? 1.0f : 0.0f) : (byB ? wR[k] : (byN ? wN[k] : wD[k]));
        if (byC && k == bestCk) { aK[k] = bestCM.x; }
        wSum += wB[k]; aBl += wB[k] * aK[k];
    }
    aBl = blend ? aBl / max(wSum, 1.0e-6f) : bestM.x;
    if (gShadowParams.pgiVis1.y > 2.5f && gShadowParams.pgiVis1.y < 3.5f) {
        eIrr = float3(1.0f - aBl, aBl, 0.0f); return float4(eIrr, 1.0f);
    }


    float fl[28];
    UNROLL for (uint k = 0u; k < 28u; ++k) { fl[k] = 0.0f; }
    UNROLL for (int q = 0; q < 4; ++q) {
        float wq = 1.0f;
        int2 tq = best;
        if (blend) { if (wB[q] <= 0.0f) { continue; } wq = wB[q] / wSum; tq = tK[q]; }
        else if (q > 0) { continue; }
        const uint4 ra = LoadTex2D(gPgiSideRes0, NO_SAMPLER, tq, 0);
        const uint4 rb = LoadTex2D(gPgiSideRes1, NO_SAMPLER, tq, 0);
        const uint4 rc = LoadTex2D(gPgiSideRes2, NO_SAMPLER, tq, 0);
        const uint2 rd = LoadTex2D(gPgiSideRes3, NO_SAMPLER, tq, 0).xy;
        const uint pk[14] = { ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w, rc.x, rc.y, rc.z, rc.w, rd.x, rd.y };
        if (!blend) {
            UNROLL for (uint k = 0u; k < 14u; ++k) { fl[2u * k] = f16tof32(pk[k] & 0xFFFFu); fl[2u * k + 1u] = f16tof32(pk[k] >> 16u); }
        } else {
            UNROLL for (uint k = 0u; k < 14u; ++k) {
                fl[2u * k] += wq * f16tof32(pk[k] & 0xFFFFu); fl[2u * k + 1u] += wq * f16tof32(pk[k] >> 16u);
            }
        }
    }
    const float Y[9] = { bw.x * 0.282095f, bw.y * 0.488603f * n.y, bw.y * 0.488603f * n.z, bw.y * 0.488603f * n.x,
                         bw.z * 1.092548f * n.x * n.y, bw.z * 1.092548f * n.y * n.z, bw.z * 0.315392f * (3.0f * n.z * n.z - 1.0f),
                         bw.z * 1.092548f * n.x * n.z, bw.z * 0.546274f * (n.x * n.x - n.y * n.y) };
    const float Yi[9] = { 0.282095f, 0.488603f * n.y, 0.488603f * n.z, 0.488603f * n.x,
                          1.092548f * n.x * n.y, 1.092548f * n.y * n.z, 0.315392f * (3.0f * n.z * n.z - 1.0f),
                          1.092548f * n.x * n.z, 0.546274f * (n.x * n.x - n.y * n.y) };
    float3 E = f3(0.0f), Ei = f3(0.0f);
    UNROLL for (uint k = 0u; k < 9u; ++k) {
        const float3 cf = float3(fl[3u * k + 0u], fl[3u * k + 1u], fl[3u * k + 2u]);
        E += cf * Y[k];
        Ei += cf * Yi[k];
    }



    if (dbgSel && gShadowParams.pgiVis1.y > 5.5f) { eIrr = float3(fl[0], fl[1], fl[2]); return float4(eIrr, 1.0f); }
    if (dbgSel) {
        const int2 q = int2(floor(pix)) & int2(1, 1);
        eIrr = (q.x == q.y) ? f3(1.0f) : (q.x == 1) ? float3(fl[0] / 32.0f, fl[1], fl[2] / 32.0f) : float3(fl[3], fl[4] / 32.0f, fl[5]);
        return float4(eIrr, 1.0f);
    }


    if (!spec && gShadowParams.pgiVis1.y > 3.5f && gShadowParams.pgiVis1.y < 4.5f) {
        const float l = dot(Ei, float3(0.2126f, 0.7152f, 0.0722f));
        const float l0 = dot(float3(fl[0], fl[1], fl[2]), float3(0.2126f, 0.7152f, 0.0722f)) * 0.282095f;
        eIrr = float3(l < 0.0f ? 1.0f : 0.0f, l > 0.0f ? 1.0f : 0.0f, l0 > 0.0f ? 1.0f : 0.0f); return float4(eIrr, 1.0f);
    }
    eIrr = max(Ei, f3(0.0f));

    pgiEval2(fl, 1.0f);

    return float4(max(E, f3(0.0f)), aBl);
}




float4 pgiVolIrradianceW(float3 N, float3 worldAbs, out float vis, out float3 lan, float3 bw, out float3 eIrr, bool spec)
{




    const bool sideOn = gShadowParams.ddgiR2.y > 0.5f && gShadowParams.ddgiR2.z > 0.5f;
    float4 V = f4(0.0f);
    float3 eS = f3(0.0f);
    if (sideOn) {
        V = pgiSideFetch(N, worldAbs, bw, eS, spec);
        if (V.a >= 0.999f && gShadowParams.pgiFine1.z > 0.0f && gShadowParams.pgiFine1.w < 0.5f + 4.0f * floor(gShadowParams.pgiFine1.w * 0.25f)
            && gShadowParams.giDebug.z <= 0.0f) {
            vis = 1.0f; lan = f3(0.0f); eIrr = eS;
            const float VX = gShadowParams.pgiParams2.y, VZ = gShadowParams.pgiParams2.z;
            const float3 r = worldAbs * gShadowParams.pgiParams2.x - gShadowParams.pgiParams3.xyz;
            const float3 e = min(r, float3(VX, VX, VZ) - r);
            sPgiVolEdge = min(saturate((min(e.x, e.y) - 1.0f) /  4.0f ), saturate(e.z * 2.0f - 1.0f));
            return float4(V.rgb, 1.0f);
        }
    }

    const float3 E2S = sPgiE2, I2S = sPgiI2;


    float4 C = pgiVolCascades(N, worldAbs, vis, lan, bw, eIrr);
#line 1889 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    if (V.a > 0.0f) {
        C.rgb = lerp(C.rgb, V.rgb, V.a);
        eIrr = lerp(eIrr, eS, V.a);
        C.a = max(C.a, V.a);

        sPgiE2 = lerp(sPgiE2, E2S, V.a);
        sPgiI2 = lerp(sPgiI2, I2S, V.a);

    }
#line 1930 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    return C;
}
float4 pgiVolIrradiance(float3 N, float3 worldAbs, out float vis, out float3 lan)
{
    float3 eIrr;
    return pgiVolIrradianceW(N, worldAbs, vis, lan, f3(1.0f), eIrr, false);
}





bool pgiFogFieldOn()
{
    return gShadowParams.pgiParams0.x > 0.0f && (((uint)(gShadowParams.pgiParams1.w + 0.5f)) & 4u) != 0u;
}
float4 pgiFogField(float3 worldAbs)
{
    const float4 P2 = gShadowParams.pgiParams2;
    const float VX = P2.y, VZ = P2.z;
    const float3 c = worldAbs * P2.x;
    const float3 r = c - gShadowParams.pgiParams3.xyz;
    const float3 e = min(r, float3(VX, VX, VZ) - r);
    const float edge = min(saturate((min(e.x, e.y) - 1.0f) /  4.0f ), saturate(e.z * 2.0f - 1.0f));
    if (edge <= 0.0f) { return f4(0.0f); }
    const float2 uv = c.xy / VX;
    const float cz = c.z - 0.5f;
    const float z0 = floor(cz), t = cz - z0;
    const float s0 = z0 - VZ * floor(z0 / VZ), s1 = (z0 + 1.0f) - VZ * floor((z0 + 1.0f) / VZ);
    const float m = lerp( gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)(7.0f * VZ + s0)), 0.0f) .x,  gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)(7.0f * VZ + s1)), 0.0f) .x, t);
    if (m < 1.0e-3f) { return f4(0.0f); }
    const float3 l0 = lerp( gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)(s0)), 0.0f) .xyz,  gPgiVol.SampleLevel(gSamplerBilinearWrap, float3(uv, (float)(s1)), 0.0f) .xyz, t) / m;
    return float4(max(l0 * 0.282095f, f3(0.0f)) * gShadowParams.pgiParams0.x, saturate(m) * edge);
}
#line 1979 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float3 pgiSpecBands(float rough, float k)
{
    const float a2 = max(rough * rough * rough * rough, 1.0e-4f);
    const float s = max(2.0f / a2 - 2.0f, 1.0e-3f);
    const float b1 = max(exp(-0.5f / s), 2.0f / 3.0f) * 1.5f;
    const float b2 = max(exp(-2.0f / s), 0.25f) * 4.0f;
    return float3(1.0f, lerp(1.0f, b1, k), lerp(1.0f, b2, k));
}



float3 pgiWorldE(float3 N, float3 bw, out float valid)
{
    const float G = gShadowParams.pgiParams0.w;
    const float c = (G - 0.5f) / G;
    const float3 uv = float3(c, c, 0.0f);
    const float4 m = gPgiSH.SampleLevel(gSamplerPointClamp, uv + float3(0.0f, 0.0f, 15.0f), 0.0f);
    valid = m.y;
    if (m.y < 1.0e-3f) { return f3(0.0f); }
    float4 q[7];
    UNROLL for (int k = 0; k < 7; ++k) {
        q[k] = gPgiSH.SampleLevel(gSamplerPointClamp, uv + float3(0.0f, 0.0f, 7.0f + (float)k), 0.0f) / m.y;
    }
    const float3 n = normalize(N);
    const float Y[9] = { bw.x * 0.282095f, bw.y * 0.488603f * n.y, bw.y * 0.488603f * n.z, bw.y * 0.488603f * n.x,
                         bw.z * 1.092548f * n.x * n.y, bw.z * 1.092548f * n.y * n.z, bw.z * 0.315392f * (3.0f * n.z * n.z - 1.0f),
                         bw.z * 1.092548f * n.x * n.z, bw.z * 0.546274f * (n.x * n.x - n.y * n.y) };
    const float f[28] = { q[0].x, q[0].y, q[0].z, q[0].w, q[1].x, q[1].y, q[1].z, q[1].w,
                          q[2].x, q[2].y, q[2].z, q[2].w, q[3].x, q[3].y, q[3].z, q[3].w,
                          q[4].x, q[4].y, q[4].z, q[4].w, q[5].x, q[5].y, q[5].z, q[5].w,
                          q[6].x, q[6].y, q[6].z, q[6].w };
    float3 E = f3(0.0f);
    UNROLL for (int b = 0; b < 9; ++b) { E += float3(f[3 * b + 0], f[3 * b + 1], f[3 * b + 2]) * Y[b]; }
    return max(E, f3(0.0f));
}
#line 2033 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float pgiCubeLod(float rough, float cut)
{
    const float K = gShadowParams.pgiTrace.z;
    if (K <= 0.0f) { return saturate(rough / cut) * 5.0f; }
    return clamp(log2(max(2.0f * K * rough * rough, 1.0e-4f)), 0.0f,  7.0f );
}


float3 pgiSlotE(float slotF, float3 N, out float valid)
{
    const float G = gShadowParams.pgiParams0.w;
    const uint g = (uint)G;
    const uint slot = (uint)max(slotF, 0.0f);
    const uint layer = slot / (g * g), s2 = slot % (g * g);
    const float3 uv = float3(((float)(s2 % g) + 0.5f) / G, ((float)(s2 / g) + 0.5f) / G, 0.0f);
    const float4 m = gPgiSH.SampleLevel(gSamplerPointClamp, uv + float3(0.0f, 0.0f, 14.0f + (float)layer), 0.0f);
    valid = m.y;
    if (m.y < 1.0e-3f) { return f3(0.0f); }
    float4 q[7];
    UNROLL for (int k = 0; k < 7; ++k) {
        q[k] = gPgiSH.SampleLevel(gSamplerPointClamp, uv + float3(0.0f, 0.0f, (float)layer * 7.0f + (float)k), 0.0f) / m.y;
    }
    const float3 n = normalize(N);
    const float Y[9] = { 0.282095f, 0.488603f * n.y, 0.488603f * n.z, 0.488603f * n.x,
                         1.092548f * n.x * n.y, 1.092548f * n.y * n.z, 0.315392f * (3.0f * n.z * n.z - 1.0f),
                         1.092548f * n.x * n.z, 0.546274f * (n.x * n.x - n.y * n.y) };
    const float f[28] = { q[0].x, q[0].y, q[0].z, q[0].w, q[1].x, q[1].y, q[1].z, q[1].w,
                          q[2].x, q[2].y, q[2].z, q[2].w, q[3].x, q[3].y, q[3].z, q[3].w,
                          q[4].x, q[4].y, q[4].z, q[4].w, q[5].x, q[5].y, q[5].z, q[5].w,
                          q[6].x, q[6].y, q[6].z, q[6].w };
    float3 E = f3(0.0f);
    UNROLL for (int b = 0; b < 9; ++b) { E += float3(f[3 * b + 0], f[3 * b + 1], f[3 * b + 2]) * Y[b]; }
    return max(E, f3(0.0f));
}








float4 pgiNearSample(uint which, float3 dir, float lod)
{
    return gPgiNearCubes.SampleLevel(gSamplerTrilinearClamp, float4(dir, (float)which), lod);
}

float pgiNearInvDist(uint which, float3 dir, float lod)
{
    return pgiNearSample(which, dir, lod).a;
}


float4 pgiNearFilled(uint which, float3 dir, float lod)
{
    float4 L = pgiNearSample(which, dir, lod);
    if (L.a < 0.0f) { L = pgiNearSample(which, dir, lod + 2.0f); }
    return L;
}


float4 pgiNearLaySample(uint which, float3 dir, float lod)
{
    return gPgiNearLay.SampleLevel(gSamplerTrilinearClamp, float4(dir, (float)which), lod);
}






bool pgiNearLayerIn(float3 X, uint which, float shell)
{
    const float lx = length(X);
    const float4 q = float4(X / max(lx, 1.0e-4f), (float)which);
    const float cov = gPgiNearLay.SampleLevel(gSamplerTrilinearClamp, q,  2.0f ).a;
    if (cov <= 0.25f) { return false; }
    const float f = lx - cov / max(gPgiNearLayD.SampleLevel(gSamplerTrilinearClamp, q,  2.0f ).r, 1.0e-6f);
    return f >= 0.0f && f <= shell;
}





bool pgiNearLaySphereDir(float3 d, float3 R, uint which, out(float3) dir, out(float) hitK)
{
    dir = R;
    hitK = 1.0f;
    bool found = false;
    UNROLL for (int it = 0; it < 2; ++it) {
        const float lodR = (it == 0) ?  7.0f  :  5.0f ;
        const float4 q = float4(dir, (float)which);
        const float cov = gPgiNearLay.SampleLevel(gSamplerTrilinearClamp, q, lodR).a;
        if (cov <= 1.0e-3f) { continue; }
        const float r = cov / max(gPgiNearLayD.SampleLevel(gSamplerTrilinearClamp, q, lodR).r, 1.0e-6f);
        const float b = dot(d, R), c = dot(d, d) - r * r, disc = b * b - c;
        if (c > 0.0f || disc < 0.0f) { continue; }
        const float t = -b + sqrt(disc);
        dir = normalize(d + R * t);
        hitK = t / max(r, 1.0f);
        found = true;
    }
    return found;
}









float4 pgiNearLayCard(float3 d, float3 R, uint which, float lobe)
{
    const float4 C = gShadowParams.pgiNearLayP;
    if (C.w <= 0.0f) { return f4(0.0f); }
    const float3 p = C.xyz - gShadowParams.pgiNearC[which].xyz;
    const float r = max(length(p), 1.0f);
    const float3 n = p / r;
    const float dn = dot(R, n);
    if (abs(dn) < 1.0e-3f) { return f4(0.0f); }
    const float t = dot(p - d, n) / dn;
    if (t <= 0.0f) { return f4(0.0f); }
    const float3 X = d + R * t;
    const float w = 1.0f - smoothstep( 160.0f ,  256.0f , length(X - p));
    if (w <= 0.0f) { return f4(0.0f); }
    const float lx = max(length(X), 1.0f);
    const float lod = clamp(lobe + gShadowParams.pgiTrace.w * log2(clamp(t / lx, 1.0f / 64.0f, 4.0f)), 0.0f,  7.0f );
    return pgiNearLaySample(which, X / lx, lod) * w;
}




bool pgiNearLayerHit(float3 d, float3 R, uint which, float range, float tMax, out(float3) dir, out(float) hitK)
{
    dir = R;
    hitK = 1.0f;
    const float b = dot(d, R), disc = b * b - dot(d, d) + range * range;
    if (disc <= 0.0f) { return false; }
    const float sq = sqrt(disc);
    const float tA = max(-b - sq, 0.0f) + 1.0f, tB = min(-b + sq, tMax);
    if (tB <= tA) { return false; }
    const float s = (tB - tA) / (float)( 16  - 1);
    const float shell = max( 32.0f , 1.25f * s);
    bool armed = false;
    for (int i = 0; i <  16 ; ++i) {
        const float t = tA + s * (float)i;
        if (!pgiNearLayerIn(d + R * t, which, shell)) { armed = true; continue; }



        if (!armed && dot(R, d + R * t) >= 0.0f) { continue; }




        float tH = t;
        UNROLL for (int k = 0; k < 3; ++k) {
            const float3 Xk = d + R * tH;
            const float lk = length(Xk);
            const float4 qk = float4(Xk / max(lk, 1.0e-4f), (float)which);
            const float rate = dot(R, qk.xyz);
            const float ck = gPgiNearLay.SampleLevel(gSamplerTrilinearClamp, qk,  2.0f ).a;
            if (abs(rate) < 0.15f || ck <= 0.05f) { break; }
            const float rk = ck / max(gPgiNearLayD.SampleLevel(gSamplerTrilinearClamp, qk,  2.0f ).r, 1.0e-6f);
            tH = clamp(tH - (lk - rk) / rate, t - 1.5f * s, t + 1.5f * s);
        }
        const float3 X = d + R * tH;
        const float lx = length(X);
        dir = X / max(lx, 1.0e-4f);
        hitK = tH / max(lx, 1.0f);
        return true;
    }
    return false;
}
#line 2224 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
int pgiNearMarch(float3 d, float3 R, uint which, out(float3) dir, out(float) hitK, out(float) tHit)
{
    dir = R;
    hitK = 1.0f;
    tHit =  1.0e30f ;
    const float steps = gShadowParams.pgiTrace.x;
    if (steps < 1.0f) { return 0; }
    const int n = (int)min(steps, 32.0f);
    const float tFar = max(gShadowParams.pgiTrace.y, 128.0f);
    const float t0 = max(2.0f, 0.01f * length(d));
    const float k = pow(tFar / t0, 1.0f / max((float)(n - 1), 1.0f));
    float t = t0, tPrev = 0.0f, fPrev = 0.0f;
    bool front = false, behind = false;
    for (int i = 0; i < n; ++i) {
        const float3 X = d + R * t;
        const float lx = length(X);
        const float inv = pgiNearInvDist(which, X / max(lx, 1.0e-4f),  2.0f );
        if (inv >= 0.0f) {
            const float f = lx - 1.0f / max(inv, 1.0e-5f);
            if (f < 0.0f) {
                front = true;
            } else if (!front) {
                behind = true;
            } else {
                float ta = tPrev, fa = fPrev, tb = t, fb = f;
                UNROLL for (int s = 0; s < 2; ++s) {
                    const float tm = ta - fa * (tb - ta) / max(fb - fa, 1.0e-4f);
                    const float3 Xm = d + R * tm;
                    const float lm = length(Xm);
                    const float im = pgiNearInvDist(which, Xm / max(lm, 1.0e-4f),  2.0f );
                    const float fm = lm - 1.0f / max(im, 1.0e-5f);
                    if (im < 0.0f) { break; }
                    if (fm < 0.0f) { ta = tm; fa = fm; } else { tb = tm; fb = fm; }
                }
                const float3 Xh = d + R * tb;
                if (fb <= 8.0f + 0.1f * length(Xh)) { dir = normalize(Xh); hitK = tb / max(length(Xh), 1.0f); tHit = tb; return 1; }
                front = false;
                behind = true;
            }
            tPrev = t; fPrev = f;
        }
        t *= k;
    }
    return behind ? -1 : 0;
}



float3 pgiNearSphereDir(float3 d, float3 R, uint which, out(float) hitK, out(float) tHit)
{
    float3 dir = R;
    hitK = 1.0f;
    tHit =  1.0e30f ;
    UNROLL for (int it = 0; it < 2; ++it) {
        const float lodR = (it == 0) ?  5.0f  :  5.0f  - 2.0f;
        const float inv = pgiNearInvDist(which, dir, lodR);
        if (inv < 0.0f) { return dir; }
        const float r = 1.0f / max(inv, 1.0e-5f);
        const float b = dot(d, R);
        const float c = dot(d, d) - r * r;
        const float disc = b * b - c;
        if (c > 0.0f || disc < 0.0f) { return dir; }
        const float t = -b + sqrt(disc);
        dir = normalize(d + R * t);
        hitK = t / max(r, 1.0f);
        tHit = t;
    }
    return dir;
}




static float4 sPgiNearObj = float4(0.0f, 0.0f, 0.0f, 0.0f);






float pgiNearHitFade(float tHit)
{
    const float z0 = gShadowParams.pgiNearP.z, z1 = gShadowParams.pgiNearP.w;
    if (z1 <= 0.0f) { return 1.0f; }
    return 1.0f - smoothstep(z0, max(z1, z0 + 1.0f), tHit);
}







float pgiNearCover(float4 nP, float fade, float3 P, out float dist)
{
    dist = 1.0e30f;
    if (nP.w < 0.0f || gShadowParams.pgiNearP.x <= 0.0f || fade <= 0.0f) { return -1.0f; }
    const float reach = max(gShadowParams.pgiNearP.y, 1.0f);
    dist = length(P - nP.xyz);
    return gShadowParams.pgiNearP.x * (1.0f - smoothstep(0.75f * reach, reach, dist));
}






float4 pgiNearOne(uint c, int alt, float3 P, float3 R, float rough, float cut, float3 eIrr, float w)
{
    float4 nP = gShadowParams.pgiNearC[c];
    float valid;
    float3 Ep = pgiSlotE(nP.w, R, valid);
    if (valid < 1.0e-3f) { return f4(0.0f); }
    const float3 Rn = normalize(R);
    uint use = c;
    float3 dir = Rn;
    float hitK = 1.0f, tHit =  1.0e30f ;






    const float mw = 1.0f - smoothstep(0.08f, 0.2f, rough);
    const float3 Ec = Ep;
#line 2361 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    const int m = 0;

    if (m <= 0 && use == c) { dir = pgiNearSphereDir(P - nP.xyz, Rn, c, hitK, tHit); }




    float4 Lc = f4(0.0f);
#line 2392 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    const bool hasLc = Lc.a > 0.0f;

    float near = pgiNearHitFade(tHit);
    if (near <= 0.0f && !hasLc) { return f4(0.0f); }
    float3 Lr = f3(0.0f);
    if (near > 0.0f) {


        const float lod = clamp(pgiCubeLod(rough, cut) + gShadowParams.pgiTrace.w * log2(clamp(hitK, 1.0f / 64.0f, 4.0f)),
                                 0.0f,  7.0f );
        const float4 L0 = pgiNearFilled(use, dir, lod);
        if (L0.a < 0.0f) {
            if (!hasLc) { return f4(0.0f); }
            near = 0.0f;
        } else {
            const float3 ratio = lerp(f3(1.0f), min(eIrr / max(Ep, f3(1.0e-4f)), f3(8.0f)), saturate(gShadowParams.pgiSpec.w));
            Lr = L0.rgb * ratio;


            if (mw < 1.0f && (m > 0 || use != c)) {
                float hkS, tS;
                const float4 nC = gShadowParams.pgiNearC[c];
                const float3 dS = pgiNearSphereDir(P - nC.xyz, Rn, c, hkS, tS);
                const float lodS = clamp(pgiCubeLod(rough, cut) + gShadowParams.pgiTrace.w * log2(clamp(hkS, 1.0f / 64.0f, 4.0f)),
                                         0.0f,  7.0f );
                const float4 LS = pgiNearFilled(c, dS, lodS);
                if (LS.a >= 0.0f) {
                    const float3 ratioS = lerp(f3(1.0f), min(eIrr / max(Ec, f3(1.0e-4f)), f3(8.0f)), saturate(gShadowParams.pgiSpec.w));
                    Lr = lerp(LS.rgb * ratioS, Lr, mw);
                }
            }
        }
    }


    if (hasLc) {
        const float3 ratioC = lerp(f3(1.0f), min(eIrr / max(Ec, f3(1.0e-4f)), f3(8.0f)), saturate(gShadowParams.pgiSpec.w));
        const float a = saturate(Lc.a);
        const float W = near + (1.0f - near) * a;
        Lr = (Lc.rgb * ratioC + Lr * (1.0f - a) * near) / max(W, 1.0e-4f);
        near = W;
    }
    return float4(Lr, w * saturate(valid) * near);
}



float3 pgiHiSpec(float3 R, float rough, float3 E, float3 eIrr, float3 P)
{
    const float4 H = gShadowParams.pgiSpec;
    const float cut = max(H.z, 0.05f);
    const float rw = saturate(1.0f - rough / cut);
    if (rw <= 0.0f) { return E; }




    float3 hi = E;
    float wb = 1.0f;
    float valid = 0.0f;
    const float3 Ew = (H.y > 0.0f) ? pgiWorldE(R, f3(1.0f), valid) : f3(0.0f);
    if (H.y > 0.0f && valid >= 1.0e-3f) {

        const float lod = pgiCubeLod(rough, cut);
        const float4 L0 = SampleLvlTexCube(gPgiWorldCube, gSamplerTrilinearClamp, R, lod);
        const float3 L = (L0.a >= 0.999f) ? L0.rgb
                         : lerp(SampleLvlTexCube(gPgiWorldCube, gSamplerTrilinearClamp, R, lod + 2.0f).rgb, L0.rgb, saturate(L0.a));


        const float3 ratio = lerp(f3(1.0f), min(eIrr / max(Ew, f3(1.0e-4f)), f3(8.0f)), saturate(H.w));
        hi = L * ratio;
        wb = H.y * saturate(valid);
    }









    float k[8], dd[8];
    float dmin = 1.0e30f;
    UNROLL for (uint c = 0u; c < 8u; ++c) {
        k[c] = pgiNearCover(gShadowParams.pgiNearC[c], gShadowParams.pgiNearCF[c >> 2u][c & 3u], P, dd[c]);
        if (k[c] > 0.0f && sPgiNearObj.w > 0.0f) {




            const float4 o = gShadowParams.pgiNearO[c];
            if (o.w < 0.0f && dd[c] > -o.w) { k[c] = 0.0f; }
            dd[c] = length(sPgiNearObj.xyz - (o.w > 0.0f ? o.xyz : gShadowParams.pgiNearC[c].xyz));
            if (o.w > 0.0f && dd[c] > o.w) { k[c] = 0.0f; }
        }
        if (k[c] > 0.0f) { dmin = min(dmin, max(dd[c], 1.0f)); }
    }
    if (dmin < 1.0e29f) {
        float eSum = 0.0f, F = 0.0f;
        int i0 = -1, i1 = -1;
        float e0 = 0.0f, e1 = 0.0f;
        float k0 = 0.0f, k1 = 0.0f;
        UNROLL for (uint c = 0u; c < 8u; ++c) {
            if (k[c] > 0.0f) {
                const float fc = gShadowParams.pgiNearCF[c >> 2u][c & 3u];
                const float r = dmin / max(dd[c], 1.0f);
                const float r2 = r * r, r4 = r2 * r2;
                const float ec = fc * k[c] * r4 * r4;
                F += fc;
                eSum += ec;
                if (ec > e0) { i1 = i0; e1 = e0; k1 = k0; i0 = (int)c; e0 = ec; k0 = k[c]; }
                else if (ec > e1) { i1 = (int)c; e1 = ec; k1 = k[c]; }
            }
        }
        if (eSum > 0.0f && i0 >= 0) {

            int n0 = -1, n1 = -1;
            float b0 = 1.0e30f, b1 = 1.0e30f;
            UNROLL for (uint c = 0u; c < 8u; ++c) {
                if (k[c] > 0.0f) {
                    if ((int)c != i0 && dd[c] < b0) { b0 = dd[c]; n0 = (int)c; }
                    if ((int)c != i1 && dd[c] < b1) { b1 = dd[c]; n1 = (int)c; }
                }
            }



            const uint nLook = (sPgiNearObj.w <= 0.0f && i1 >= 0 && e1 / eSum >= 0.1f) ? 2u : 1u;
            float3 acc = f3(0.0f);
            float wa = 0.0f, sFetched = 0.0f, K = 0.0f;
            LOOP for (uint j = 0u; j < nLook; ++j) {
                const int ic = (j == 0u) ? i0 : i1;
                const float sj = ((j == 0u) ? e0 : e1) / eSum;
                const float4 m = pgiNearOne((uint)ic, (j == 0u) ? n0 : n1, P, R, rough, cut, eIrr, sj);
                acc += m.rgb * m.a; wa += m.a; sFetched += sj; K += sj * ((j == 0u) ? k0 : k1);
            }
            if (wa > 0.0f) { hi = lerp(hi, acc / wa, saturate(K / sFetched * saturate(F) * (wa / sFetched))); }
        }
    }
    return lerp(E, hi, rw * wb);
}






float3 pgiCapSpec(float3 R, float rough)
{
    if (gShadowParams.pgiSpec.y <= 0.0f) { return f3(0.0f); }
    const float cut = max(gShadowParams.pgiSpec.z, 0.05f);
    const float lod = pgiCubeLod(rough, cut);
    const float rw = saturate(1.0f - rough / cut);




    int near = -1;
    if (gShadowParams.pgiCapEye.w > 1.5f && sPgiNearObj.w > 0.0f) {
        UNROLL for (uint c = 0u; c < 8u; ++c) {
            const float4 o = gShadowParams.pgiNearO[c];
            if (near < 0 && o.w > 0.0f && gShadowParams.pgiNearC[c].w >= 0.0f && length(sPgiNearObj.xyz - o.xyz) <= o.w) { near = (int)c; }
        }
    }


    float valid = 0.0f;
    const float3 E = (near >= 0) ? pgiSlotE(gShadowParams.pgiNearC[(uint)near].w, R, valid) : pgiWorldE(R, f3(1.0f), valid);
    if (rw <= 0.0f && valid >= 1.0e-3f) { return E; }
    float4 L = SampleLvlTexCube(gPgiWorldCube, gSamplerTrilinearClamp, R, lod);
    if (near >= 0) {
        const float4 Ln = pgiNearFilled((uint)near, R, lod);
        if (Ln.a >= 0.0f) { L = Ln; }
    }
    return (valid >= 1.0e-3f) ? lerp(E, max(L.rgb, f3(0.0f)), rw) : max(L.rgb, f3(0.0f));
}



float3 skyAmbFactorAOpOld(float3 N, float ao, float3 worldPosRel)
{







    const float oldOpen = gShadowParams.pgiFine1.y;
    if (oldOpen > 0.0f && gShadowParams.pgiParams3.w > 0.0f)
    {
        ao = lerp(ao, saturate(ao / ((0.5f + 0.5f * max(normalize(N).z, 0.0f)) * oldOpen)), gShadowParams.pgiParams3.w);
    }






    const float openRef = gShadowParams.skyAOGround.y;


    float open = (openRef > 0.0f) ? smoothstep(0.0f, openRef, ao) : 1.0f;
    const float aoPos = ao;


    const float latR = gShadowParams.skyAOGround.w;
    if (open < 1.0f && latR > 0.0f && normalize(N).z < 0.9f && gShadowParams.skyAOMap.z > 0.0f)
    {
        open = max(open, skyLateralOpen(worldPosRel + gFrameData.lodEye.xyz, latR));
    }







    ao = lerp(ao, 1.0f, gShadowParams.skyAOGround.x * open * saturate(0.5f - 0.5f * normalize(N).z));
    float3 f = skyAmbFactorAO(N, ao);
    float g = gShadowParams.skyAOFloor.z;
    if (g <= 0.0f || aoPos >= 1.0f) { return f; }
    float4 m = gShadowParams.skyAOMap;
    float2 uv = (worldPosRel.xy + gFrameData.lodEye.xy - m.xy) * m.z;
    float2 e = abs(uv - 0.5f) * 2.0f;
    float edge = saturate((1.0f - max(e.x, e.y)) * 8.0f);
    float4 fld = SampleLvlTex2D(gGiField, gSamplerBilinearClamp, uv, 0.0f);




    float w = saturate(fld.a * 1.0e4f) * edge;
    if (w <= 0.0f) { return f; }

    float ambL = dot(gFrameData.ambCol.rgb, float3(0.299f, 0.587f, 0.114f));
    float fl = (ambL > 1.0e-6f) ? min(gShadowParams.skyAOFloor.x / ambL, gShadowParams.skyAOFloor.y) : 0.0f;
    float3 amb = max(gFrameData.ambCol.rgb, f3(1.0e-4f));
    float3 bounce = (fld.rgb / max(fld.a, 1.0e-3f)) * g / amb;





    const float under = gShadowParams.skyAOGround.z * max(ao - aoPos, 0.0f);
    return f + (bounce * ((1.0f - ao) + under) - f3(fl) * (1.0f - ao)) * (w * open);
}
#line 2654 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float skyOpenness(float ao, float3 worldPosRel)
{
    const float openRef = gShadowParams.skyAOGround.y;
    float open = (openRef > 0.0f) ? smoothstep(0.0f, openRef, ao) : 1.0f;
    const float latR = gShadowParams.skyAOGround.w;
    if (open < 1.0f && latR > 0.0f && gShadowParams.skyAOMap.z > 0.0f) {
        open = max(open, skyLateralOpen(worldPosRel + gFrameData.lodEye.xyz, latR));
    }
    return open;
}







float skyAOTermEye(float3 N, float3 worldPosRel)
{

    const float strength = gShadowParams.skyParams.y;
    if (strength > 0.0f && gShadowParams.skyVis.x > 0.0f && gShadowParams.skyVis.w > 0.5f)
    {
        const float4 e = LoadTex2D(gSkyVisEye, NO_SAMPLER, int2(0, 0), 0);
        const float v = lerp(1.0f, e.x, strength);





        return lerp(skyAOVisibility(worldPosRel + gFrameData.lodEye.xyz), v, saturate(e.z * 4.0f));
    }

    return skyAOTerm(N, worldPosRel);
}









static float4 sPgiPg = float4(0.0f, 0.0f, 0.0f, 0.0f);
static float sPgiPv = 1.0f;
static float3 sPgiPl = float3(0.0f, 0.0f, 0.0f);

float3 skyAmbientAOpW(float3 N, float ao, float3 worldPosRel, float3 bw, float hiRough)
{
    const bool fpAO = ao < 0.0f;
    if (fpAO) { ao = skyAOTermEye(N, worldPosRel); }

    if (gShadowParams.pgiParams0.x > 0.0f) {
        float below = 0.0f;
        float4 pg;


        float pvis = 1.0f;
        float3 plan = f3(0.0f);
        float3 eIrr = f3(0.0f);
        if (gShadowParams.pgiParams2.w > 0.5f) {
            pg = pgiVolIrradianceW(N, worldPosRel + gFrameData.lodEye.xyz, pvis, plan, bw, eIrr, hiRough >= 0.0f);

            sPgiPg = pg; sPgiPv = pvis; sPgiPl = plan;










            const bool eyeAO = gShadowParams.skyVis.w > 0.5f && gShadowParams.skyVis.x > 0.0f;
            if (fpAO && !eyeAO && pg.a > 0.0f && gShadowParams.skyParams.y > 0.0f) {
                const float pa = lerp(1.0f, pvis * (0.5f + 0.5f * max(normalize(N).z, 0.0f)), gShadowParams.skyParams.y);
                ao = lerp(ao, pa, saturate(pg.a));
            }









            const float rv = gShadowParams.giDebug.z;





            if (rv > 2.5f && rv < 3.5f) { return float3(ao, pvis, 0.0f) * 1.5f; }
            if (rv > 0.0f) {
                const float pv = (rv > 1.5f) ? 1.0f : pvis;
                const float nz = normalize(N).z;







                float r = saturate((ao + 0.003f) / (pv * (0.5f + 0.5f * max(nz, 0.0f)) + 0.003f));

                if (nz < 0.0f) { r = max(r, ((rv > 3.5f) ? pvis : pvis * pvis) * saturate(-2.0f * nz)); }
                const float t = saturate(r / max(gShadowParams.giDebug.w, 0.01f));



                const float3 keep = min(pg.rgb, plan);
                pg.rgb = keep + (pg.rgb - keep) * (t * t);
                const float3 keepI = min(eIrr, plan);
                eIrr = keepI + (eIrr - keepI) * (t * t);
            }
        }
        else {
            pg = pgiIrradiance(N, worldPosRel + gFrameData.lodEye.xyz, below);
            if (pg.a > 0.0f && below > 0.0f) { pg.a *= lerp(1.0f, skyOpenness(ao, worldPosRel), below); }
        }

        const uint pgiFl = (uint)(gShadowParams.pgiParams1.w + 0.5f);


        if ((pgiFl & 1u) != 0u) {
            const float sh = ((pgiFl & 2u) != 0u && pg.a > 0.0f) ? sPgiVolEdge : saturate(pg.a);
            return float3(1.0f - sh, sh, 0.1f) * 1.5f;
        }








        float wF = (pg.a <= 0.0f) ? 0.0f : ((pgiFl & 2u) != 0u) ? sPgiVolEdge : pg.a;



        if ((pgiFl & 32768u) != 0u && sPgiVolEdge > 0.0f) { wF *= saturate(pg.a / (0.25f * sPgiVolEdge)); }
        float3 E = pg.rgb * gShadowParams.pgiParams0.x;
        float3 Ei = eIrr * gShadowParams.pgiParams0.x;





        if (wF < 0.999f) {
            const float3 old = ((pgiFl & 32768u) != 0u) ? f3(0.0f) : gFrameData.ambCol.rgb * skyAmbFactorAOpOld(N, ao, worldPosRel);
            E = lerp(old, E, wF);
            Ei = lerp(old, Ei, wF);
        }


        if (hiRough >= 0.0f && gShadowParams.pgiParams2.w > 0.5f) { E = pgiHiSpec(N, hiRough, E, Ei, worldPosRel + gFrameData.lodEye.xyz); }
        return E;
    }

    return gFrameData.ambCol.rgb * skyAmbFactorAOpOld(N, ao, worldPosRel);
}




float3 skyAmbientPair(float3 N, float3 R, float rough, bool on, float ao, float3 worldPosRel, out float3 spec)
{
    spec = f3(0.0f);
    const bool vol = gShadowParams.pgiParams0.x > 0.0f && gShadowParams.pgiParams2.w > 0.5f;
    sPgiR2 = R;
    sPgiBw2 = pgiSpecBands(rough, saturate(gShadowParams.pgiSpec.x));
    sPgiE2 = f3(0.0f); sPgiI2 = f3(0.0f); sPgiPg = f4(0.0f); sPgiPv = 1.0f; sPgiPl = f3(0.0f);
    const float3 E = skyAmbientAOpW(N, ao, worldPosRel, f3(1.0f), -1.0f);
    if (!on) { return E; }
    const bool fpAO = ao < 0.0f;
    if (fpAO) { ao = skyAOTermEye(N, worldPosRel); }
    if (!vol) { spec = gFrameData.ambCol.rgb * skyAmbFactorAOpOld(R, ao, worldPosRel); return E; }
    const uint pgiFl = (uint)(gShadowParams.pgiParams1.w + 0.5f);
    const float rv = gShadowParams.giDebug.z;
    if ((pgiFl & 1u) != 0u || (rv > 2.5f && rv < 3.5f)) { spec = E; return E; }
    const float a = sPgiPg.a;
    float3 E2 = sPgiE2, I2 = sPgiI2;
    const bool eyeAO = gShadowParams.skyVis.w > 0.5f && gShadowParams.skyVis.x > 0.0f;
    if (fpAO && !eyeAO && a > 0.0f && gShadowParams.skyParams.y > 0.0f) {
        ao = lerp(ao, lerp(1.0f, sPgiPv * (0.5f + 0.5f * max(R.z, 0.0f)), gShadowParams.skyParams.y), saturate(a));
    }
    if (rv > 0.0f) {
        const float pv = (rv > 1.5f) ? 1.0f : sPgiPv;
        float r = saturate((ao + 0.003f) / (pv * (0.5f + 0.5f * max(R.z, 0.0f)) + 0.003f));
        if (R.z < 0.0f) { r = max(r, ((rv > 3.5f) ? sPgiPv : sPgiPv * sPgiPv) * saturate(-2.0f * R.z)); }
        const float t = saturate(r / max(gShadowParams.giDebug.w, 0.01f));
        const float3 k2 = min(E2, sPgiPl), kI = min(I2, sPgiPl);
        E2 = k2 + (E2 - k2) * (t * t);
        I2 = kI + (I2 - kI) * (t * t);
    }
    float wF = (a <= 0.0f) ? 0.0f : ((pgiFl & 2u) != 0u) ? sPgiVolEdge : a;
    if ((pgiFl & 32768u) != 0u && sPgiVolEdge > 0.0f) { wF *= saturate(a / (0.25f * sPgiVolEdge)); }
    E2 *= gShadowParams.pgiParams0.x;
    I2 *= gShadowParams.pgiParams0.x;
    if (wF < 0.999f) {
        const float3 old = ((pgiFl & 32768u) != 0u) ? f3(0.0f) : gFrameData.ambCol.rgb * skyAmbFactorAOpOld(R, ao, worldPosRel);
        E2 = lerp(old, E2, wF);
        I2 = lerp(old, I2, wF);
    }
    spec = pgiHiSpec(R, rough, E2, I2, worldPosRel + gFrameData.lodEye.xyz);
    return E;
}



float3 skyAmbFactorAOpW(float3 N, float ao, float3 worldPosRel, float3 bw, float hiRough)
{

    if (gShadowParams.pgiParams0.x > 0.0f) {
        return skyAmbientAOpW(N, ao, worldPosRel, bw, hiRough) / max(gFrameData.ambCol.rgb, f3(1.0e-4f));
    }

    if (ao < 0.0f) { ao = skyAOTermEye(N, worldPosRel); }
    return skyAmbFactorAOpOld(N, ao, worldPosRel);
}
float3 skyAmbFactorAOp(float3 N, float ao, float3 worldPosRel)
{
    return skyAmbFactorAOpW(N, ao, worldPosRel, f3(1.0f), -1.0f);
}

float3 skyAmbFactor(float3 N, float3 worldPosRel)
{
    return skyAmbFactorAOp(N, skyAOTerm(N, worldPosRel), worldPosRel);
}

float3 skyAmbient(float3 N, float3 worldPosRel)
{
    return skyAmbientAOpW(N, skyAOTerm(N, worldPosRel), worldPosRel, f3(1.0f), -1.0f);
}




float skyAOTermPxOrArms(float3 N, float3 worldPosRel, float2 svPos)
{

    if (gFrameData.alphaShadowParams.z > 0.5f) { return -1.0f; }

    return skyAOTermPx(N, worldPosRel, svPos);
}
float3 skyAmbFactorPx(float3 N, float3 worldPosRel, float2 svPos)
{
    return skyAmbFactorAOp(N, skyAOTermPxOrArms(N, worldPosRel, svPos), worldPosRel);
}
float3 skyAmbientPx(float3 N, float3 worldPosRel, float2 svPos)
{
    return skyAmbientAOpW(N, skyAOTermPxOrArms(N, worldPosRel, svPos), worldPosRel, f3(1.0f), -1.0f);
}





float3 skyAmbSpecPx(float3 R, float rough, float3 worldPosRel, float2 svPos)
{

    const float3 bw = pgiSpecBands(rough, saturate(gShadowParams.pgiSpec.x));
    return skyAmbFactorAOpW(R, skyAOTermPxOrArms(R, worldPosRel, svPos), worldPosRel, bw, rough);
#line 2923 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
}




float3 skyAmbSpecPxAO(float3 R, float rough, float3 worldPosRel, float ao)
{

    const float3 bw = pgiSpecBands(rough, saturate(gShadowParams.pgiSpec.x));
    return skyAmbFactorAOpW(R, ao, worldPosRel, bw, rough);
#line 2936 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
}

float3 skyAmbientSpecPx(float3 R, float rough, float3 worldPosRel, float2 svPos)
{

    const float3 bw = pgiSpecBands(rough, saturate(gShadowParams.pgiSpec.x));
    return skyAmbientAOpW(R, skyAOTermPxOrArms(R, worldPosRel, svPos), worldPosRel, bw, rough);
#line 2946 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
}
#line 41 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/weather.h.fsl"
#line 13 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/weather.h.fsl"
float weatherCover(float3 worldPosRel)
{
    float4 m = gShadowParams.skyAOMap;
    float2 uv = (worldPosRel.xy + gFrameData.lodEye.xy - m.xy) * m.z;
    if (any(uv < float2(0.0f, 0.0f)) || any(uv > float2(1.0f, 1.0f))) { return 0.0f; }
    float h = SampleLvlTex2D(gSkyHeight, gSamplerPointClamp, uv, 0.0f).r;
    float z = worldPosRel.z + gFrameData.lodEye.z;

    return saturate((h - z - 48.0f) / 64.0f);
}


float weatherWetness(float3 N, float3 worldPosRel)
{
    float w = gShadowParams.weatherState.x;
    if (w <= 0.0f) { return 0.0f; }
    return w * (1.0f - weatherCover(worldPosRel)) * saturate(0.35f + 0.65f * N.z);
}



void weatherApply(inout float3 albedo, float3 N, float3 worldPosRel, float snowScale)
{
    float4 w = gShadowParams.weatherState;
    if (w.x <= 0.0f && w.y <= 0.0f) { return; }
    float open = 1.0f - weatherCover(worldPosRel);
    float wetE = w.x * open * saturate(0.35f + 0.65f * N.z);
    float snowE = w.y * open * saturate((N.z - 0.35f) * 2.5f) * snowScale;
    albedo *= (1.0f - w.z * wetE);
    albedo = lerp(albedo, float3(w.w, w.w, w.w * 1.04f), snowE);
}





float weatherHash(float2 p)
{
    p = frac(p * float2(127.1f, 311.7f));
    p += dot(p, p + 34.23f);
    return frac(p.x * p.y);
}
float weatherVnoise(float2 p)
{
    const float2 i = floor(p);
    const float2 f = frac(p);
    const float2 u = f * f * (3.0f - 2.0f * f);
    return lerp(lerp(weatherHash(i), weatherHash(i + float2(1.0f, 0.0f)), u.x),
                lerp(weatherHash(i + float2(0.0f, 1.0f)), weatherHash(i + float2(1.0f, 1.0f)), u.x), u.y);
}
float weatherPuddle(float3 N, float3 worldPosRel)
{
    const float lvl = gShadowParams.weatherState2.x;
    if (lvl <= 0.0f) { return 0.0f; }

    const float kScale = 1.0f / 420.0f;
    const float2 eyeT = frac(gFrameData.lodEye.xy * (kScale / 64.0f)) * 64.0f;
    const float2 p = worldPosRel.xy * kScale + eyeT;
    const float n = 0.65f * weatherVnoise(p) + 0.35f * weatherVnoise(p * 2.3f + 17.1f);

    const float thr = 1.0f - lvl * gShadowParams.weatherState2.y * 1.6f;
    const float edge = 0.035f;
    float pud = smoothstep(thr - edge, thr + edge, n);
    pud *= smoothstep(0.94f, 0.985f, N.z) * (1.0f - weatherCover(worldPosRel));
    return pud;
}



float weatherRoughness(float rough, float3 N, float3 worldPosRel)
{
    float wetE = weatherWetness(N, worldPosRel);
    return lerp(rough, min(rough, 0.12f), wetE * 0.85f);
}
#line 42 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/tonemap.h.fsl"
#line 32 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/tonemap.h.fsl"
float3 tonemap(float3 c)
{
    c = clamp(c, 0.0f, 2.2f);
    c = (((0.0548303f * c - 0.189786f) * c - 0.154732f) * c + 1.12969f) * c;
    return c;
}
#line 64 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/tonemap.h.fsl"
float3 inverseTonemap(float3 d)
{
    float3 s = sqrt(max(1.0f - clamp(d, 0.0f, 1.0f), 0.0f));
    return (1.0f - s) * (1.7636304f + s * (-0.4027722f + s * 0.4084603f));
}
#line 43 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/linearize.h.fsl"
#line 39 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/linearize.h.fsl"
float3 srgbToLinear(float3 c)
{
    c = max(c, float3(0.0f, 0.0f, 0.0f));
    float3 lo = c * (1.0f / 12.92f);
    float3 hi = pow(c * (1.0f / 1.055f) + (0.055f / 1.055f), 2.4f);
    return lerp(lo, hi, step(float3(0.04045f, 0.04045f, 0.04045f), c));
}

float srgbToLinear1(float c)
{
    c = max(c, 0.0f);
    float lo = c * (1.0f / 12.92f);
    float hi = pow(c * (1.0f / 1.055f) + (0.055f / 1.055f), 2.4f);
    return (c >= 0.04045f) ? hi : lo;
}



float3 linearToSrgb(float3 c)
{
    c = max(c, float3(0.0f, 0.0f, 0.0f));
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(c, 1.0f / 2.4f) - 0.055f;
    return lerp(lo, hi, step(float3(0.0031308f, 0.0031308f, 0.0031308f), c));
}
#line 82 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/linearize.h.fsl"
float3 mod2xLinear(float3 tLinear)
{
    return srgbToLinear(2.0f * linearToSrgb(tLinear));
}
#line 44 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/aomultibounce.h.fsl"
#line 41 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/aomultibounce.h.fsl"
float3 gtaoMultiBounce(float visibility, float3 albedoIn)
{
    float3 A = saturate(albedoIn);
    float3 a = 2.0404f * A - 0.3324f;
    float3 b = -4.7951f * A + 0.6417f;
    float3 c = 2.7552f * A + 0.6903f;
    float x = saturate(visibility);
    return max(float3(x, x, x), ((x * a + b) * x + c) * x);
}
#line 94 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/aomultibounce.h.fsl"
float aoMbLuma(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

float3 aoAmbientTerm(float visibility, float3 albedo, uint aoFlags)
{
    float x = saturate(visibility);
    if ((aoFlags &  32u ) == 0u)
    {
        return float3(x, x, x);
    }

    float3 mb = gtaoMultiBounce(x, albedo);



    float gain = gShadowParams.aoBounce.x;
    mb = saturate(x + (mb - x) * gain);





    float chroma = gShadowParams.aoBounce.y;
    float l = aoMbLuma(mb);
    return saturate(l + (mb - l) * chroma);
}
#line 131 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/aomultibounce.h.fsl"
float3 aoAmbientTermProxy(float visibility, uint aoFlags)
{
    return aoAmbientTerm(visibility, float3( 0.5f ,  0.5f ,  0.5f ),
                         aoFlags);
}
#line 45 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/aospecocc.h.fsl"
#line 19 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/aospecocc.h.fsl"
float aoSpecOccConeCos(float cosV, float3 B, float3 R, float rough)
{
    const float cosS = clamp(exp2(-3.32193f * rough * rough), 0.0f, 0.9999f);
    const float rv = acos(cosV), rs = acos(cosS);
    const float d = acos(clamp(dot(B, R), -1.0f, 1.0f));
    const float mn = min(rv, rs), mx = max(rv, rs);
    float area;
    if (d <= mx - mn) { area = 1.0f - cos(mn); }
    else if (d >= rv + rs) { area = 0.0f; }
    else {
        const float x = 1.0f - saturate((d - (mx - mn)) / max(rv + rs - (mx - mn), 1.0e-4f));
        area = (1.0f - cos(mn)) * smoothstep(0.0f, 1.0f, x);
    }
    return saturate(area / max(1.0f - cosS, 1.0e-4f));
}

float aoSpecOccCone(float vis, float3 B, float3 R, float rough)
{
    return aoSpecOccConeCos(sqrt(saturate(1.0f - vis)), B, R, rough);
}



float aoSpecOcc(float4 aoSample, float3 N, float3 R, float rough)
{
    const float3 bn = N * aoSample.a + aoSample.rgb;
    const float l2 = dot(bn, bn);
    float3 B = (l2 > 1.0e-8f) ? bn * rsqrt(l2) : N;
    if (dot(B, N) <= 0.0f) { B = N; }
    return aoSpecOccCone(aoSample.a, B, R, rough);
}
#line 46 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/specvis.h.fsl"
#line 51 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/specvis.h.fsl"
uint specVisView(uint aoFlags) { return (aoFlags >>  9u ) & 3u; }

float specVisGlossy(float rough)
{
    float rLo = gShadowParams.aoBounce.z;
    float rHi = gShadowParams.aoBounce.w;
    if (rHi <= rLo) { rLo = 0.35f; rHi = 0.75f; }
    return 1.0f - smoothstep(rLo, rHi, rough);
}







float3 specVisClampHit(float3 hit, float3 probe)
{
    const float3 kY = float3(0.2126f, 0.7152f, 0.0722f);
    const float lh = dot(hit, kY);
    const float cap =  4.0f  * max(dot(probe, kY), 1e-4f);
    return (lh > cap) ? hit * (cap / lh) : hit;
}



float3 specVisClampSum(float4 lv, float3 lp)
{
    const float f = max(lv.a, 1e-3f);
    return f * specVisClampHit(lv.rgb / f, lp);
}
#line 98 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/specvis.h.fsl"
float4 specVisHitCone(int2 px, float rough, float3 P, float3 R, float pixW)
{
    const float4 h = LoadTex2D(gSpecVis, NO_SAMPLER, px, 0);
    const float tE = LoadTex2D(gLocalDir, NO_SAMPLER, px, 0).w;
    const float2 hu = LoadTex2D(gSpecVisUv, NO_SAMPLER, px, 0).xy;
    if (tE <= 0.0f || h.a <= 0.0f || (hu.x <= 0.0f && hu.y <= 0.0f)) { return h; }
    const float t = tE * tE *  4096.0f ;
    const float d = max(length(gFrameData.eyePos.xyz - P), 1.0f);
    const float dh = max(length(gFrameData.eyePos.xyz - (P + normalize(R) * t)), 1.0f);
    const float fp = 2.56f * rough * rough * t * d / max(dh * pixW, 1.0e-4f);
    const float lod = clamp(log2(max(fp, 1.0f)), 0.0f,  6.0f );


    const float2 ua = hu * gShadowParams.screenAlloc.zw / max(gFrameData.debugParams.yz, f2(1.0e-6f));
    return float4(SampleLvlTex2D(gSpecVisColorPyr, gSamplerTrilinearClamp, ua, lod).rgb, h.a);
}



float3 specVisApply(float3 envProbe, float4 hit, float rough, float3 envScale)
{
    const float w = saturate(hit.a) * specVisGlossy(rough);
    return lerp(envProbe, specVisClampHit(hit.rgb * envScale, envProbe), w);
}
#line 137 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/specvis.h.fsl"
float3 specVisRough(float3 env, float4 lv, float3 lp, float3 dir, float3 N, float3 R, float rough, float3 envScale)
{
    const float f = clamp(lv.a, 1e-3f, 0.999f);
    const float cosB = 1.0f - saturate(f / (2.0f * max(dot(N, dir), 0.25f)));
    const float s = aoSpecOccConeCos(cosB, dir, R, rough) * (1.0f - specVisGlossy(rough));
    return max(env + (s / f) * (lv.rgb - f * lp) * envScale, f3(0.0f));
}






bool specVisLocal(int2 px, out(float4) lv, out(float3) dir, out(float) rough)
{
    lv = LoadTex2D(gLocalVis, NO_SAMPLER, px, 0);
    dir = float3(0.0f, 0.0f, 1.0f);
    rough = 1.0f;
    if (lv.a <= 1e-3f) { return false; }
    const float3 m = LoadTex2D(gLocalDir, NO_SAMPLER, px, 0).xyz;
    const float Rb = length(m);
    if (Rb <= 1e-3f) { return false; }
    dir = m / Rb;
    rough = lerp(0.5f, 1.0f, saturate(3.0f * (1.0f - Rb)));
    return true;
}
#line 47 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/scenecolor.h.fsl"
#line 112 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/scenecolor.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/scenemax.h.fsl"
#line 25 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/scenemax.h.fsl"
float3 clampSceneTerm(float3 c)
{
    return min(c, float3( 32768.0f ,  32768.0f ,  32768.0f ));
}
#line 113 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/scenecolor.h.fsl"


float3 tonemapInPass(float3 c)
{
    return (gShadowParams.toneParams.x > 0.5f) ? c : tonemap(c);
}







float3 liftInPass(float3 c)
{
    if (gShadowParams.toneParams.x <= 0.5f) { return c; }







    if (gShadowParams.toneParams.w > 0.5f) { return c; }






    if (gShadowParams.toneParams.y > 0.5f) {
        return srgbToLinear(inverseTonemap(linearToSrgb(c)));
    }
    return inverseTonemap(c);
}






bool sceneIsLinear()
{
    return gShadowParams.toneParams.y > 0.5f;
}





float3 decodeAuthored(float3 c)
{
    return (gShadowParams.toneParams.y > 0.5f) ? srgbToLinear(c) : c;
}




float decodeAuthored1(float c)
{
    return (gShadowParams.toneParams.y > 0.5f) ? srgbToLinear1(c) : c;
}




float3 mod2xStage(float3 t)
{
    return (gShadowParams.toneParams.y > 0.5f) ? mod2xLinear(t) : (t * 2.0f);
}
#line 292 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/scenecolor.h.fsl"
float3 expandExposedEmissivePK(float3 emis, float3 albedoRgb, float cov, float p, float unit, float k)
{
    if (!(p > 0.0f) && k == 1.0f) { return emis; }





    float3 a = max(albedoRgb, float3(0.0f, 0.0f, 0.0f));
    float w = saturate(max(max(a.r, a.g), a.b) * max(cov, 0.0f));
    float lumaE = dot(max(emis, float3(0.0f, 0.0f, 0.0f)), float3(0.2126f, 0.7152f, 0.0722f));
    float fMin = unit / max(lumaE, unit);
    float f = fMin + (1.0f - fMin) * max(k, 0.0f) * ((p > 0.0f) ? pow(w, p) : 1.0f);
    return emis * f;
}

float3 expandExposedEmissiveP(float3 emis, float3 albedoRgb, float cov, float p, float unit)
{
    return expandExposedEmissivePK(emis, albedoRgb, cov, p, unit, 1.0f);
}



float3 expandExposedEmissive(float3 emis, float3 albedoRgb, float cov)
{
    return expandExposedEmissivePK(emis, albedoRgb, cov, gShadowParams.skyAO2.w, gShadowParams.sunny16.y, gShadowParams.sunny16.z);
}






float3 expandExposedEmissiveDelta(float3 emis, float3 albedoRgb, float cov)
{
    return expandExposedEmissive(emis, albedoRgb, cov) - emis;
}
#line 48 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/gobosample.h.fsl"
#line 18 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/gobosample.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/gobo.h.fsl"
#line 16 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/gobo.h.fsl"
float2 goboOctEncode(float3 d)
{
    d /= max(abs(d.x) + abs(d.y) + abs(d.z), 1e-8f);
    float2 p = d.xy;
    if (d.z < 0.0f) {
        float2 s = float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
        p = (1.0f - abs(p.yx)) * s;
    }
    return p * 0.5f + 0.5f;
}


float3 goboOctDecode(float2 uv)
{
    float2 p = uv * 2.0f - 1.0f;
    float3 d = float3(p.x, p.y, 1.0f - abs(p.x) - abs(p.y));
    float t = saturate(-d.z);
    d.x += (d.x >= 0.0f) ? -t : t;
    d.y += (d.y >= 0.0f) ? -t : t;
    return normalize(d);
}




void goboFaceBasis(uint f, out float3 F, out float3 R, out float3 U)
{
    if (f == 0u) { F = float3( 1, 0, 0); R = float3( 0, 1, 0); U = float3(0, 0, 1); }
    else if (f == 1u) { F = float3(-1, 0, 0); R = float3( 0,-1, 0); U = float3(0, 0, 1); }
    else if (f == 2u) { F = float3( 0, 1, 0); R = float3(-1, 0, 0); U = float3(0, 0, 1); }
    else if (f == 3u) { F = float3( 0,-1, 0); R = float3( 1, 0, 0); U = float3(0, 0, 1); }
    else if (f == 4u) { F = float3( 0, 0, 1); R = float3( 1, 0, 0); U = float3(0, 1, 0); }
    else { F = float3( 0, 0,-1); R = float3( 1, 0, 0); U = float3(0,-1, 0); }
}


uint goboCubeFace(float3 d, out float2 uv)
{
    float3 a = abs(d);
    uint f;
    if (a.x >= a.y && a.x >= a.z) { f = (d.x >= 0.0f) ? 0u : 1u; }
    else if (a.y >= a.z) { f = (d.y >= 0.0f) ? 2u : 3u; }
    else { f = (d.z >= 0.0f) ? 4u : 5u; }
    float3 F, R, U;
    goboFaceBasis(f, F, R, U);
    float w = dot(d, F);
    uv = float2(dot(d, R) / w * 0.5f + 0.5f, 0.5f - dot(d, U) / w * 0.5f);
    return f;
}



float3 goboQuatRotateInv(float4 q, float3 v)
{
    float3 u = -q.xyz;
    float3 t = 2.0f * cross(u, v);
    return v + q.w * t + cross(u, t);
}




float4 goboQuatUnpack(uint p)
{
    uint big = p >> 30;
    float3 s = float3((float)((p >> 20) & 1023u), (float)((p >> 10) & 1023u), (float)(p & 1023u))
               * (1.41421356f / 1023.0f) - 0.70710678f;
    float m = sqrt(saturate(1.0f - dot(s, s)));
    if (big == 0u) { return float4(m, s.x, s.y, s.z); }
    if (big == 1u) { return float4(s.x, m, s.y, s.z); }
    if (big == 2u) { return float4(s.x, s.y, m, s.z); }
    return float4(s.x, s.y, s.z, m);
}
#line 19 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/gobosample.h.fsl"






float fixtureGoboVis(float3 toL, float layerP1, float quatBits)
{
    if (layerP1 < 0.5f) { return 1.0f; }
    float4 q = goboQuatUnpack(asuint(quatBits));
    float2 uv = goboOctEncode(goboQuatRotateInv(q, -toL));
    float occ =  gGoboArray.SampleLevel(gSamplerBilinearClamp, float3(uv, layerP1 - 1.0f), 0.0f) .r;
    return 1.0f - occ;
}






float fixtureGoboNear(float4 g, uint i, float3 toL)
{
    float2 e = ((i & 1u) != 0u) ? g.zw : g.xy;
    return fixtureGoboVis(toL, (e.x < 0.0f) ? (-e.x - 1.0f) : e.x, e.y);
}





float nearHandoverT(float3 worldPosRel, float band)
{
    float hand = gFrameData.lodParams.x;
    if (band <= 0.0f || hand <= band) { return 0.0f; }
    return smoothstep(hand - band, hand, length(worldPosRel));
}









float goboSlotFade(float sv, float4 g, uint i, float3 toL, float3 worldPosRel, float band)
{
    float t = nearHandoverT(worldPosRel, band);
    if (t <= 0.0f) { return sv; }
    return lerp(sv, fixtureGoboNear(g, i, toL), t);
}
#line 49 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fpshadow.h.fsl"
#line 22 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fpshadow.h.fsl"
float fpShadowLitAt(int2 tp, int2 tmin, int2 tmax, float thresh, uint dynSlot, int2 dynOff)
{
    tp = clamp(tp, tmin, tmax);
    float stored = LoadTex2D(gShadowAtlas, NO_SAMPLER, tp, 0).r;
    if (dynSlot != 0u) { stored = max(stored, LoadTex2D(gShadowAtlas, NO_SAMPLER, tp + dynOff, 0).r); }
    return (stored > thresh) ? 0.0f : 1.0f;
}



float fpShadowBilinear(float2 ap, int2 tmin, int2 tmax, float thresh, uint dynSlot, int2 dynOff)
{
    float2 p = ap - 0.5f;
    int2 b = int2(floor(p));
    float2 f = p - float2(b);
    float s00 = fpShadowLitAt(b + int2(0, 0), tmin, tmax, thresh, dynSlot, dynOff);
    float s10 = fpShadowLitAt(b + int2(1, 0), tmin, tmax, thresh, dynSlot, dynOff);
    float s01 = fpShadowLitAt(b + int2(0, 1), tmin, tmax, thresh, dynSlot, dynOff);
    float s11 = fpShadowLitAt(b + int2(1, 1), tmin, tmax, thresh, dynSlot, dynOff);
    return lerp(lerp(s00, s10, f.x), lerp(s01, s11, f.x), f.y);
}






float fpShadowVisibility(float3 P, float3 N, uint slot)
{
    float4 posRad =  (((slot) < 32u) ? gShadowParams.slotPosRad[(slot) & 31u] : gShadowParams.slotPosRadHi[(slot) & 31u]) ;
    float4 tile =  (((slot) < 32u) ? gShadowParams.slotTile[(slot) & 31u] : gShadowParams.slotTileHi[(slot) & 31u]) ;
    float rangeK = gShadowParams.maskParams.x;
    float nearZ = gShadowParams.maskParams.y;
    float range = rangeK * posRad.w;
    float farZ = 2.0f * posRad.w;

    float3 ad0 = abs(P - posRad.xyz);
    float ma0 = max(ad0.x, max(ad0.y, ad0.z));
    if (ma0 <= nearZ || ma0 >= range) { return 1.0f; }

    uint dynSlot =  (((((slot) < 32u) ? ( uint2(gShadowParams.slotBits.y, gShadowParams.slotBitsHi.y) ).x : ( uint2(gShadowParams.slotBits.y, gShadowParams.slotBitsHi.y) ).y) >> ((slot) & 31u)) & 1u) ;
    float uvScale =  (((slot) < 32u) ? gShadowParams.slotFlick[(slot) & 31u] : gShadowParams.slotFlickHi[(slot) & 31u]) .z;
    uvScale = (uvScale > 0.01f) ? uvScale : 1.0f;



    float3 Ldir = posRad.xyz - P;
    float ndotl = dot(N, Ldir * rsqrt(max(dot(Ldir, Ldir), 1e-8f)));
    float sinT = sqrt(saturate(1.0f - ndotl * ndotl));
    float texelW = 2.0f * ma0 / max(tile.z * uvScale, 1.0f);
    float3 Poff = P + N * (gShadowParams.biasParams.y * sinT * texelW);

    float3 d = Poff - posRad.xyz;
    float3 ad = abs(d);

    uint face; float ma; float u; float v;
    if (ad.x >= ad.y && ad.x >= ad.z) { ma = ad.x; face = d.x > 0.0f ? 0u : 1u;
                                        u = d.x > 0.0f ? -d.z : d.z; v = -d.y; }
    else if (ad.y >= ad.z) { ma = ad.y; face = d.y > 0.0f ? 2u : 3u;
                                        u = d.x; v = d.y > 0.0f ? d.z : -d.z; }
    else { ma = ad.z; face = d.z > 0.0f ? 4u : 5u;
                                        u = d.z > 0.0f ? d.x : -d.x; v = -d.y; }
    if (ma <= nearZ || ma >= range) { return 1.0f; }

    float refZ = nearZ * (farZ - ma) / (ma * (farZ - nearZ));
    float thresh = refZ * (1.0f + gShadowParams.maskParams.z)
                 + gShadowParams.biasParams.x + 1e-6f;


    if (gShadowParams.biasParams.z > 0.0f) {
        float maG = max(ma - gShadowParams.biasParams.z * texelW, nearZ * 1.001f);
        thresh = nearZ * (farZ - maG) / (maG * (farZ - nearZ));
    }

    float2 faceOrg = float2(tile.x + float(face % 3u) * tile.z,
                            tile.y + float(face / 3u) * tile.z);
    int2 tmin = int2(faceOrg);
    int2 tmax = tmin + int2((int)tile.z - 1, (int)tile.z - 1);
    float2 fuv = float2(u, v) / ma * (0.5f * uvScale) + 0.5f;
    float2 ap = faceOrg + fuv * tile.z;

    float vis = fpShadowBilinear(ap, tmin, tmax, thresh, dynSlot,  int2((((slot) & 1u) != 0u) ? ((((slot) < 32u) ? gShadowParams.slotDynOff[((slot) & 31u) >> 1u] : gShadowParams.slotDynOffHi[((slot) & 31u) >> 1u])) .zw : ((((slot) < 32u) ? gShadowParams.slotDynOff[((slot) & 31u) >> 1u] : gShadowParams.slotDynOffHi[((slot) & 31u) >> 1u])) .xy) );
    vis = lerp(1.0f, vis, saturate(tile.w));
    return vis;
}





float capSlotVisibility(float3 P, float3 N, float3 lightPos)
{
    uint2 bits =  uint2(gShadowParams.slotBits.x, gShadowParams.slotBitsHi.x) ;
    while ( (((bits).x | (bits).y) != 0u) ) {
        uint s;
        { if ((bits).x != 0u) { s = firstbitlow((bits).x); (bits).x &= (bits).x - 1u; } else { s = 32u + firstbitlow((bits).y); (bits).y &= (bits).y - 1u; } } ;
        const float3 dl =  (((s) < 32u) ? gShadowParams.slotPosRad[(s) & 31u] : gShadowParams.slotPosRadHi[(s) & 31u]) .xyz - lightPos;
        if (dot(dl, dl) < 4.0f) { return fpShadowVisibility(P, N, s); }
    }
    return 1.0f;
}
#line 50 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
#line 54 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
#line 40 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/phase.h.fsl"
#line 17 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/phase.h.fsl"
float hgNorm(float cosT, float g)
{
    float g2 = g * g;
    float d = 1.0f + g2 - 2.0f * g * cosT;
    return (1.0f - g2) / max(d * sqrt(max(d, 1.0e-4f)), 1.0e-4f);
}
#line 39 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/phase.h.fsl"
float phaseDualLobe(float cosT, float iso,
                    float gFwd, float gainFwd, float gBack, float gainBack, float softCeil)
{
    float lobes = gainFwd * hgNorm(cosT, gFwd) + gainBack * hgNorm(cosT, gBack);
    if (softCeil > 0.0f) { lobes = lobes / (1.0f + lobes / softCeil); }
    return iso + lobes;
}
#line 41 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterplane.h.fsl"
#line 42 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"




float waterFogPlaneRelZ()
{
    return gShadowParams.waterFogPlane.x - gFrameData.lodEye.z;
}
#line 71 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/caustic.h.fsl"
#line 72 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
#line 87 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
float causticFarFade(float d, float far) { return 1.0f - smoothstep(0.1f * far, far, d); }

float causticPx(float3 worldPosRel)
{
    const float d = length(worldPosRel);
    return d * gShadowParams.waterCaustic3.w * sqrt(d / max(abs(worldPosRel.z), 0.05f * d + 1.0e-3f));
}


float causticLod(float px, float uvPerWorld) { return 3.0f * log2(max(1.7f * px * uvPerWorld * (float) 512 , 1.0f)); }

float causticFetch(float2 uv, float s0, float s1, float sf, float lod)
{
    float a0 =  gCausticField.SampleLevel(gSamplerBilinearWrap, float3(uv, s0), lod) ;
    float a1 =  gCausticField.SampleLevel(gSamplerBilinearWrap, float3(uv, s1), lod) ;
    return lerp(a0, a1, sf);
}






float causticDynFetch(float2 uv, float slice, float lod)
{
    return  gCausticField.SampleLevel(gSamplerBilinearClamp, float3(uv, slice), lod) ;
}






float causticDynEdge(float2 uv)
{
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) { return 0.0f; }
    float2 e = min(uv, 1.0f - uv);
    return saturate(min(e.x, e.y) * 8.0f);
}
#line 139 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
float waterFogDepthBelow(float3 worldPosRel)
{
    return max(waterFogPlaneRelZ() - worldPosRel.z, 0.0f);
}


float waterFogEyeDepth()
{
    return max(waterFogPlaneRelZ(), 0.0f);
}
#line 188 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
float waterPathLength(float3 worldPosRel, float waterRelZ, bool camUnder)
{
    float d = length(worldPosRel);
    float posToSurf = waterRelZ - worldPosRel.z;

    if (camUnder) {
        if (posToSurf >= 0.0f) { return d; }









        float camToSurf = max(waterRelZ, 0.0f);
        float share = (worldPosRel.z > 0.0f) ? (camToSurf / worldPosRel.z) : 1.0f;
        return d * saturate(share);
    }

    if (posToSurf <= 0.0f) { return 0.0f; }
    return d * (posToSurf / max(-worldPosRel.z, posToSurf));
}
#line 228 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
float2 waterFogSample(float3 worldPosRel)
{
    if (!waterFogActive()) { return float2(0.0f, 0.0f); }

    float d = length(worldPosRel);
    float len = waterPathLength(worldPosRel, waterFogPlaneRelZ(),
                                gShadowParams.waterFogPlane.z > 0.5f);
    float frac = (d > 1.0e-4f) ? saturate(len / d) : 0.0f;
    return float2(1.0f - exp(-gShadowParams.waterFogCol.w * len), frac);
}



float waterFogFactor(float3 worldPosRel)
{
    return waterFogSample(worldPosRel).x;
}
#line 277 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
float2 waterFogSampleSubmerged(float3 worldPosRel)
{
    if (!waterFogActive()) { return float2(0.0f, 0.0f); }
    float d = length(worldPosRel);
    return float2(1.0f - exp(-gShadowParams.waterFogCol.w * d), 1.0f);
}
#line 309 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
float3 waterFogColor(float3 worldPosRel)
{
    float3 c = gShadowParams.waterFogCol.rgb;

    float s = gShadowParams.waterFogLight.w;
    if (s <= 0.0f) { return c; }

    float depthRep = 0.5f * (waterFogEyeDepth() + waterFogDepthBelow(worldPosRel));
    float3 t = exp(-gShadowParams.waterFogLight.rgb * depthRep *  1.2039f );
    return c * lerp(float3(1.0f, 1.0f, 1.0f), t, s);
}
#line 364 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
bool submergedColumn(float3 worldPosRel, out float depth, out float3 k, out float strength)
{
    depth = 0.0f;
    k = float3(0.0f, 0.0f, 0.0f);
    strength = gShadowParams.waterFogLight.w;
    if (!waterFogActive() || strength <= 0.0f) { return false; }

    depth = waterFogDepthBelow(worldPosRel);
    if (depth <= 0.0f) { return false; }


    k = lerp(gShadowParams.waterFogLight.rgb, gShadowParams.waterFogKd.rgb,
             gShadowParams.waterFogExt.w);
    return true;
}





float3 submergedAmbT(float depth, float3 k, float strength)
{
    float entry = lerp(1.0f,  0.934f , saturate(depth /  32.0f ));
    return lerp(float3(1.0f, 1.0f, 1.0f), exp(-k * depth *  1.2039f ) * entry, strength);
}




float3 waterAmbTransmit(float3 worldPosRel)
{
    float depth, strength; float3 k;
    if (!submergedColumn(worldPosRel, depth, k, strength)) { return float3(1.0f, 1.0f, 1.0f); }
    return submergedAmbT(depth, k, strength);
}
#line 420 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
float3 waterImmersedF0(float3 f0, float3 worldPosRel)
{



    if (!waterFogActive()) { return f0; }
    float w = saturate(waterFogDepthBelow(worldPosRel) /  32.0f );
    if (w <= 0.0f) { return f0; }
    float3 s = min(sqrt(saturate(f0)), f3(0.999f));
    float3 n = (f3(1.0f) + s) / (f3(1.0f) - s);
    float3 r = (n - f3( 1.333f )) / (n + f3( 1.333f ));
    return lerp(f0, r * r, w);

}

void waterLightTransmit(float3 worldPosRel, out float3 tSun, out float3 tAmb)
{
    tSun = float3(1.0f, 1.0f, 1.0f);
    tAmb = tSun;


    float depth, strength; float3 k;
    if (!submergedColumn(worldPosRel, depth, k, strength)) { return; }
#line 460 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
    float cosAir = abs(gFrameData.sunDir.z);
    float cosWater = sqrt(max(1.0f - (1.0f - cosAir * cosAir) / ( 1.333f  *  1.333f ), 0.0f));
    float pathSun = depth / max(cosWater,  0.6612f );

    tSun = lerp(tSun, exp(-k * pathSun), strength);
    tAmb = submergedAmbT(depth, k, strength);
#line 506 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
    float causStr = gShadowParams.waterCaustic.x;
    float dFar = gShadowParams.waterCaustic2.y * max(gFrameData.lodParams.w, 4096.0f);
    float dfade = (dFar > 0.0f)
                        ? causticFarFade(length(worldPosRel), dFar)
                        : 1.0f;
#line 530 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
    float cd0 = gShadowParams.waterCaustic3.x;



    float cdecay = (cd0 > 0.0f) ? exp(-pow(max(depth, 0.0f) / cd0, 1.27f)) : 1.0f;
    if (causStr * dfade * cdecay > 0.0f) {



        float2 worldXY = gFrameData.lodEye.xy + worldPosRel.xy;
#line 564 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
        float tanW = sqrt(max(1.0f - cosWater * cosWater, 0.0f)) / max(cosWater,  0.6612f );
        float2 sunXY = gFrameData.sunDir.xy;
        float sunL = length(sunXY);
        float2 bearing = (sunL > 1e-4f) ? (sunXY / sunL) : float2(1.0f, 0.0f);
        float2 shift = (sunL > 1e-4f) ? bearing * (-depth * tanW) : float2(0.0f, 0.0f);

        const float px = causticPx(worldPosRel);
        float2 uv = (worldXY + shift) * gShadowParams.waterCaustic.y;






        float3 caustic = float3(1.0f, 1.0f, 1.0f);








        float sIdx = gShadowParams.waterCaustic.z * log2(max(depth, 1.0f))
                    + gShadowParams.waterCaustic.w;
#line 602 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
        float fade = saturate(sIdx + 1.0f)
                    * (1.0f - saturate(sIdx - (float)( 5  - 1)));
#line 616 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
        if (fade > 0.0f && gShadowParams.waterCaustic3.y > 0.0f) {
            float s0 = clamp(floor(sIdx), 0.0f, (float)( 5  - 1));
            float s1 = min(s0 + 1.0f, (float)( 5  - 1));
            float sf = saturate(sIdx - s0);
#line 672 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
            const float lod = causticLod(px, gShadowParams.waterCaustic.y);
            float2 duv = bearing * (gShadowParams.waterCaustic2.x * depth);
            float want = length(duv);
            float3 dev;
            if (want > 1.0e-9f) {



                const float probe = exp2(min(lod, 5.0f));
                float2 pv = (duv / want) * (probe / (float) 512 );
                float g0 = causticFetch(uv, s0, s1, sf, lod);
                float gp = causticFetch(uv + pv, s0, s1, sf, lod);
                float gm = causticFetch(uv - pv, s0, s1, sf, lod);


                float sw = 0.5f * (gp - gm) * (want * (float) 512  / probe);



                float maxSw = 0.9f * (1.0f + g0);
                sw = clamp(sw, -maxSw, maxSw);
                dev.g = g0;
                dev.b = g0 + sw;
                dev.r = g0 - 0.4409f * sw;
            } else {


                dev = causticFetch(uv, s0, s1, sf, lod).xxx;
            }



            caustic = 1.0f + dev * fade;
        }
#line 721 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
        float2 dynPos = worldPosRel.xy + shift;



        float ripStr = gShadowParams.waterCausticDyn.x;
        if (ripStr > 0.0f) {
            float2 ruv = (dynPos - gShadowParams.waterCausticRip.xy)
                       * (gShadowParams.waterCausticRip.z / max(gShadowParams.waterCausticRip.w, 1.0f));
            float redge = causticDynEdge(ruv);
            if (redge > 0.0f) {
                float rIdx = gShadowParams.waterCausticDyn.z * log2(max(depth, 1.0f))
                           + gShadowParams.waterCausticDyn.w;
#line 748 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
                float rMax = gShadowParams.waterCaustic2.w;
                float rf = saturate(rIdx + 1.0f)
                         * (1.0f - smoothstep(rMax, 1.5f * rMax, depth));
                if (rf > 0.0f) {
                    float r0 = clamp(floor(rIdx), 0.0f, (float)( 2  - 1));
                    float r1 = min(r0 + 1.0f, (float)( 2  - 1));
                    const float rl = causticLod(px, gShadowParams.waterCausticRip.z / max(gShadowParams.waterCausticRip.w, 1.0f));
                    float rd = lerp(causticDynFetch(ruv, (float) 5  + r0, rl),
                                    causticDynFetch(ruv, (float) 5  + r1, rl),
                                    saturate(rIdx - r0));










                    caustic *= max(1.0f + rd * (rf * redge * ripStr), 0.0f);
                }
            }
        }
#line 788 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
        float wakeStr = gShadowParams.waterCausticDyn.y;
        if (wakeStr > 0.0f) {
            float2 wuv = (dynPos - gShadowParams.waterCausticWake.xy)
                       * (gShadowParams.waterCausticWake.z / max(gShadowParams.waterCausticWake.w, 1.0f));
            float wedge = causticDynEdge(wuv);
            if (wedge > 0.0f) {
                float wd = causticDynFetch(wuv, (float) 7 , causticLod(px, gShadowParams.waterCausticWake.z / max(gShadowParams.waterCausticWake.w, 1.0f)));
                float wMax = gShadowParams.waterCaustic2.z;
                float wscale = min(depth, wMax) * (1.0f /  256.0f )
                             * (1.0f - smoothstep(wMax, 1.5f * wMax, depth));




                wscale = lerp(wscale, 1.0f, saturate(gShadowParams.waterCaustic3.z));






                caustic *= max(1.0f + wd * (wedge * wakeStr * wscale), 0.0f);
            }
        }






        tSun *= lerp(float3(1.0f, 1.0f, 1.0f), caustic, saturate(causStr) * dfade * cdecay);
    }

}
#line 875 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
bool causticProjectorActive(float3 worldPosRel)
{
    if (!waterFogActive()) { return false; }





    if (waterFogDepthBelow(worldPosRel) > 0.0f) {
        return gShadowParams.waterCausticProj.x > 0.0f
            || gShadowParams.waterCausticProj.z > 0.0f;
    }
    return gShadowParams.waterCausticProj.y > 0.0f;
}
#line 954 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
float causticProjector(float3 worldPosRel, float3 lightPosRel)
{
    float w = waterFogPlaneRelZ();
    bool fragBelow = waterFogDepthBelow(worldPosRel) > 0.0f;
    bool lightBelow = lightPosRel.z < w;




    if (!fragBelow && !lightBelow) { return 1.0f; }




    float lampOff = abs(lightPosRel.z - w);
    if (lampOff <= 1.0e-4f) { return 1.0f; }

    float strength = fragBelow ? (lightBelow ? gShadowParams.waterCausticProj.x
                                             : gShadowParams.waterCausticProj.z)
                               : gShadowParams.waterCausticProj.y;
    if (strength <= 0.0f) { return 1.0f; }




    float virtZ;
    if (lightBelow) {
        virtZ = fragBelow ? (w + lampOff)
                          : (w - lampOff /  1.333f );
    } else {
        virtZ = w + lampOff *  1.333f ;
    }
    float3 virtPos = float3(lightPosRel.xy, virtZ);





    float3 toFrag = worldPosRel - virtPos;
    float t = (w - virtPos.z) / (worldPosRel.z - virtPos.z);
    float2 surfXY = virtPos.xy + t * toFrag.xy;




    float segLen = length(toFrag);
    float pathL = (1.0f - t) * segLen;
    if (pathL <= 0.0f) { return 1.0f; }
#line 1019 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
    float tir = 1.0f;
    if (fragBelow && lightBelow) {
        float cosInc = abs(toFrag.z) / max(segLen, 1.0e-4f);
        tir = 1.0f - smoothstep( 0.6612f  * 0.85f,  0.6612f , cosInc);
        if (tir <= 0.0f) { return 1.0f; }
    }
#line 1037 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
    float devPerSlope = fragBelow ? (lightBelow ? 2.0f :  (1.0f - 1.0f / 1.333f ) ) :  ( 1.333f - 1.0f) ;
    float dEff = (devPerSlope /  (1.0f - 1.0f / 1.333f ) ) * pathL;
    float sIdx = gShadowParams.waterCaustic.z * log2(max(dEff, 1.0f))
                + gShadowParams.waterCaustic.w;
    float fade = saturate(sIdx + 1.0f)
                * (1.0f - saturate(sIdx - (float)( 5  - 1)));
#line 1055 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
    float cdecay = 1.0f;
    if (fragBelow) {
        float cd0 = gShadowParams.waterCaustic3.x;



        cdecay = (cd0 > 0.0f) ? exp(-pow(max(pathL, 0.0f) / cd0, 1.27f)) : 1.0f;
    }





    float pdFar = gShadowParams.waterCaustic2.y * max(gFrameData.lodParams.w, 4096.0f);
    float pdfade = (pdFar > 0.0f) ? causticFarFade(length(worldPosRel), pdFar) : 1.0f;



    const float maxMag = gShadowParams.waterCausticProj.w;
    float mfade = (maxMag > 0.0f) ? 1.0f - smoothstep(0.4f * maxMag, maxMag, 1.0f / max(t, 1.0e-4f)) : 1.0f;

    const float dryFar = gShadowParams.waterCut.z;
    if (!fragBelow && dryFar > 0.0f) { mfade *= causticFarFade(length(worldPosRel), dryFar); }
    float k = saturate(strength) * tir * cdecay * pdfade * mfade;
    if (k <= 0.0f) { return 1.0f; }




    float caustic = 1.0f;
    const float px = causticPx(worldPosRel);





    if (fade > 0.0f && gShadowParams.waterCaustic3.y > 0.0f) {
        float2 uv = (gFrameData.lodEye.xy + surfXY) * gShadowParams.waterCaustic.y;
        float s0 = clamp(floor(sIdx), 0.0f, (float)( 5  - 1));
        float s1 = min(s0 + 1.0f, (float)( 5  - 1));
        float sf = saturate(sIdx - s0);





        caustic = 1.0f + causticFetch(uv, s0, s1, sf, causticLod(px, gShadowParams.waterCaustic.y)) * fade;
    }







    float ripStr = gShadowParams.waterCausticDyn.x;
    if (ripStr > 0.0f) {
        float2 ruv = (surfXY - gShadowParams.waterCausticRip.xy)
                   * (gShadowParams.waterCausticRip.z / max(gShadowParams.waterCausticRip.w, 1.0f));
        float redge = causticDynEdge(ruv);
        if (redge > 0.0f) {
            float rIdx = gShadowParams.waterCausticDyn.z * log2(max(dEff, 1.0f))
                       + gShadowParams.waterCausticDyn.w;
            float rMax = gShadowParams.waterCaustic2.w;
            float rf = saturate(rIdx + 1.0f)
                     * (1.0f - smoothstep(rMax, 1.5f * rMax, dEff));
            if (rf > 0.0f) {
                float r0 = clamp(floor(rIdx), 0.0f, (float)( 2  - 1));
                float r1 = min(r0 + 1.0f, (float)( 2  - 1));
                const float rl = causticLod(px, gShadowParams.waterCausticRip.z / max(gShadowParams.waterCausticRip.w, 1.0f));
                float rd = lerp(causticDynFetch(ruv, (float) 5  + r0, rl),
                                causticDynFetch(ruv, (float) 5  + r1, rl),
                                saturate(rIdx - r0));



                caustic *= max(1.0f + rd * (rf * redge * ripStr), 0.0f);
            }
        }
    }

    float wakeStr = gShadowParams.waterCausticDyn.y;
    if (wakeStr > 0.0f) {
        float2 wuv = (surfXY - gShadowParams.waterCausticWake.xy)
                   * (gShadowParams.waterCausticWake.z / max(gShadowParams.waterCausticWake.w, 1.0f));
        float wedge = causticDynEdge(wuv);
        if (wedge > 0.0f) {
            float wd = causticDynFetch(wuv, (float) 7 , causticLod(px, gShadowParams.waterCausticWake.z / max(gShadowParams.waterCausticWake.w, 1.0f)));
            float wMax = gShadowParams.waterCaustic2.z;
            float wscale = min(dEff, wMax) * (1.0f /  256.0f )
                         * (1.0f - smoothstep(wMax, 1.5f * wMax, dEff));
            wscale = lerp(wscale, 1.0f, saturate(gShadowParams.waterCaustic3.z));
            caustic *= max(1.0f + wd * (wedge * wakeStr * wscale), 0.0f);
        }
    }





    return lerp(1.0f, caustic, k);
}
#line 1227 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
float3 waterInscatterSeg(float3 sigT, float3 kLight, float3 tauView, float L,
                         float dNear, float dFar, float mEff, float slant, bool openEnded)
{
    float3 e0 = exp(-kLight * (slant * dNear));


    float3 r = sigT + kLight * (slant * mEff);

    if (openEnded) {





        return e0 / max(r, max(0.05f * sigT, float3(1.0e-9f, 1.0e-9f, 1.0e-9f)));
    }

    float3 e1 = exp(-kLight * (slant * dFar) - tauView);




    float3 sgn = lerp(float3(-1.0f, -1.0f, -1.0f), float3(1.0f, 1.0f, 1.0f), step(0.0f, r));
    float3 den = sgn * max(abs(r), float3(1.0e-30f, 1.0e-30f, 1.0e-30f));
    float3 lim = (0.5f * L) * (e0 + e1);
    return lerp((e0 - e1) / den, lim, step(abs(r * L), float3(1.0e-4f, 1.0e-4f, 1.0e-4f)));
}




float waterPhase(float cosT)
{
    return phaseDualLobe(cosT,
                         gShadowParams.waterFogPhase2.x,
                         gShadowParams.waterFogPhase.x, gShadowParams.waterFogPhase.y,
                         gShadowParams.waterFogPhase.z, gShadowParams.waterFogPhase.w,
                         gShadowParams.waterFogPhase2.y);
}
#line 1282 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
void waterColumn(float3 worldPosRel, float L, bool openEnded, out float3 inscat, out float3 trans)
{
    float3 sigT = gShadowParams.waterFogExt.rgb;
    float3 sigS = gShadowParams.waterFogScatter.rgb;



    float3 kLgt = gShadowParams.waterFogKd.rgb;

    float d = max(length(worldPosRel), 1.0e-4f);




    float mEff = -worldPosRel.z / d;
    float dNear = waterFogEyeDepth();
    float dFar = max(dNear + mEff * L, 0.0f);
#line 1326 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
    float mEffSeg = (L > 0.0f) ? ((dFar - dNear) / L) : mEff;

    float3 tauView = sigT * L;
    trans = openEnded ? float3(0.0f, 0.0f, 0.0f) : exp(-tauView);
#line 1404 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
    float3 sigA = max(sigT - sigS, float3(0.0f, 0.0f, 0.0f));
    float wIso = saturate(gShadowParams.waterFogPhase2.z);
    float3 sigSi = sigS * (1.0f - gShadowParams.waterFogPhase2.w);





    float3 sigSm = lerp(sigS, sigSi, wIso);
    float3 sigTm = lerp(sigT, sigA + sigSi, wIso);
    float3 tauViewM = sigTm * L;





    float cosAir = abs(gFrameData.sunDir.z);
    float cosWater = sqrt(max(1.0f - (1.0f - cosAir * cosAir) / ( 1.333f  *  1.333f ), 0.0f));
    float cosW = max(cosWater,  0.6612f );
    float slantSun = 1.0f / cosW;
#line 1485 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
    float cosEntry = (gShadowParams.waterFogSun.y >= 0.0f) ? gShadowParams.waterFogSun.y : cosAir;
    float cosWEnt = max(sqrt(max(1.0f - (1.0f - cosEntry * cosEntry) / ( 1.333f  *  1.333f ), 0.0f)),
                         0.6612f );
    float rs = (cosEntry -  1.333f  * cosWEnt) / (cosEntry +  1.333f  * cosWEnt);
    float rp = ( 1.333f  * cosEntry - cosWEnt) / ( 1.333f  * cosEntry + cosWEnt);
    float sunEnter = (cosEntry / cosWEnt) * (1.0f - 0.5f * (rs * rs + rp * rp));
    sunEnter = lerp(1.0f, sunEnter, saturate(gShadowParams.waterFogSun.x));

    float3 iSun = waterInscatterSeg(sigTm, kLgt, tauViewM, L, dNear, dFar, mEffSeg, slantSun, openEnded);
    float3 iAmb = waterInscatterSeg(sigTm, kLgt, tauViewM, L, dNear, dFar, mEffSeg,  1.2039f , openEnded);

    float ph = waterPhase(dot(worldPosRel / d, -gFrameData.sunDir.xyz));
#line 1531 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
    ph = lerp(ph, 1.0f, wIso);
#line 1567 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
    inscat = sigSm * ( 0.25f  * gFrameData.sunCol.rgb * ph * iSun * sunEnter
                    +  (0.5f * (1.0f - 0.6612f ) * 1.333f * 1.333f )  * gFrameData.ambCol.rgb * iAmb)
           * gShadowParams.waterFogScatter.w;
}








float3 waterFogBlend(float3 legacy, float3 behind, float3 worldPosRel, float2 wf)
{
    float volS = gShadowParams.waterFogExt.w;
    if (volS <= 0.0f) { return legacy; }


    float L = length(worldPosRel) * wf.y;
    if (L <= 0.0f) { return legacy; }

    float3 inscat, trans;
    waterColumn(worldPosRel, L, false, inscat, trans);
    return lerp(legacy, behind * trans + inscat, volS);
}


float3 waterFogComposite(float3 behind, float3 worldPosRel, float2 wf)
{
    return waterFogBlend(lerp(behind, waterFogColor(worldPosRel), wf.x), behind, worldPosRel, wf);
}
#line 1611 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
float3 waterFogVeil(float3 worldPosRel)
{
    float3 legacy = waterFogColor(worldPosRel);
    float volS = gShadowParams.waterFogExt.w;
    if (volS <= 0.0f) { return legacy; }

    float3 inscat, trans;
    waterColumn(worldPosRel, 0.0f, true, inscat, trans);
    return lerp(legacy, inscat, volS);
}



float waterFogVolStrength()
{
    return gShadowParams.waterFogExt.w;
}
#line 55 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
#line 78 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterplane.h.fsl"
#line 79 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterfog.h.fsl"
#line 80 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
#line 122 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
float mwFogNearHaze(float dist)
{




    float k = max(gFrameData.froxelZ.w, 0.0f);
    return (k > 0.0f) ? exp(-k * max(dist, 0.0f)) : 1.0f;
}

float mwFogRamp(float dist)
{
    float fogStart = gFrameData.fogParams.x;
    float fogEnd = gFrameData.fogParams.y;
    float S = gShadowParams.toneParams.z;






    float span = max(fogEnd - fogStart, 1.0f);
    float t = saturate((dist - fogStart) / span);

    if (S > 0.0f)
    {
#line 171 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
        float x = S * t * t;
        float e = exp(-S);
        return saturate(mwFogNearHaze(dist) * (exp(-x) - e) / (1.0f - e));
    }


    return saturate(mwFogNearHaze(dist) * (1.0f - t));
}
#line 203 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
float mwFogFactor(float dist)
{
    if (waterCameraSubmerged()) { return 1.0f; }
    return mwFogRamp(dist);
}
#line 225 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
float mwFogFactorAt(float3 worldPos)
{
    return mwFogFactor(length(worldPos - gFrameData.eyePos.xyz));
}
#line 288 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
float mwFogAirShare(float fog, float waterShare, float dist)
{

    if (waterShare <= 0.0f) { return fog; }

    float oTot = 1.0f - mwFogRamp(dist);
    if (oTot <= 0.0f) { return 1.0f; }

    float oAir = 1.0f - mwFogRamp(dist * (1.0f - waterShare));
    return 1.0f - (1.0f - fog) * saturate(oAir / oTot);
}



float mwFogAirShareAt(float fog, float3 worldPosRel)
{
    return mwFogAirShare(fog, waterFogSample(worldPosRel).y, length(worldPosRel));
}
#line 56 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosphere.h.fsl"
#line 85 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosphere.h.fsl"
float atmosCloudProfile(AtmosphereParams P, float h)
{


    float x = (h - P.profGeom.z) / max(P.profGeom.w, 1.0f);
    float ax = min(abs(x), 1.0f);





    float ts = saturate((1.0f - ax) / (1.0f -  0.60f ));
    float flat = ts * ts * (3.0f - 2.0f * ts);
    float bell = 0.5f + 0.5f * cos( 3.14159265358979323846f  * ax);
    return lerp(flat, bell, saturate(P.cloud.w));
}




void atmosCloudAt(AtmosphereParams P, float h, out(float3) sca, out(float3) ext)
{
    float dC = atmosCloudProfile(P, h);
    sca = f3(P.cloud.x * dC);
    ext = f3(P.cloud.y * dC);
}
#line 124 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosphere.h.fsl"
float atmosDeckMs(AtmosphereParams P, float xNorm)
{
    float4 A = P.deckMsA;
    float4 B = P.deckMsB;
    float u = saturate(xNorm) * 7.0f;
    float r = A.x;
    r += (A.y - A.x) * saturate(u - 0.0f);
    r += (A.z - A.y) * saturate(u - 1.0f);
    r += (A.w - A.z) * saturate(u - 2.0f);
    r += (B.x - A.w) * saturate(u - 3.0f);
    r += (B.y - B.x) * saturate(u - 4.0f);
    r += (B.z - B.y) * saturate(u - 5.0f);
    r += (B.w - B.z) * saturate(u - 6.0f);
    return r;
}





float atmosDeckDepth01(AtmosphereParams P, float h)
{
    return saturate((P.profGeom.z + P.profGeom.w - h) / max(2.0f * P.profGeom.w, 1.0f));
}
#line 165 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosphere.h.fsl"
float atmosAirDensityUssa(float h)
{
    float k = max(h, 0.0f) * 0.001f;
    float ln;
    if (k < 5.0f) { ln = - k / 9.8172f; }
    else if (k < 11.0f) { ln = -0.50931f - (k - 5.0f) / 8.5172f; }
    else if (k < 20.0f) { ln = -1.21377f - (k - 11.0f) / 6.3416f; }
    else if (k < 32.0f) { ln = -2.63296f - (k - 20.0f) / 6.3304f; }
    else if (k < 47.0f) { ln = -4.52859f - (k - 32.0f) / 6.7381f; }
    else if (k < 71.0f) { ln = -6.75475f - (k - 47.0f) / 7.7381f; }
    else { ln = -9.85628f - (k - 71.0f) / 5.8110f; }
    return exp(ln);
}

void atmosMediumAt(AtmosphereParams P, float h,
                   out(float3) scaR, out(float3) scaM, out(float3) scaC,
                   out(float3) extAir, out(float3) extCloud)
{
    float dR = (P.rayleigh.w < 0.0f) ? atmosAirDensityUssa(h)
                                     : exp(-max(h, 0.0f) / max(P.rayleigh.w, 1.0f));
    float dM = exp(-max(h, 0.0f) / max(P.mieSca.w, 1.0f));


    float dO = max(0.0f, 1.0f - abs(h - P.profGeom.x) / max(P.profGeom.y, 1.0f));

    scaR = P.rayleigh.xyz * dR;
    scaM = P.mieSca.xyz * dM;



    extAir = scaR + P.mieExt.xyz * dM + P.ozone.xyz * dO;
    atmosCloudAt(P, h, scaC, extCloud);
}


float atmosPhaseRayleigh(float cosT)
{
    return (3.0f / (16.0f *  3.14159265358979323846f )) * (1.0f + cosT * cosT);
}



float atmosPhaseMie(float cosT, float g)
{
    float g2 = g * g;
    float den = 1.0f + g2 - 2.0f * g * cosT;
    den = max(den, 1.0e-6f);
    return ((1.0f - g2) / (4.0f *  3.14159265358979323846f )) / (den * sqrt(den));
}


float atmosPhaseCornetteShanks(float cosT, float g)
{
    float g2 = g * g;
    float den = 1.0f + g2 - 2.0f * g * cosT;
    den = max(den, 1.0e-6f);
    return (3.0f / (8.0f *  3.14159265358979323846f )) * (1.0f - g2) * (1.0f + cosT * cosT)
         / ((2.0f + g2) * den * sqrt(den));
}







float3 atmosAirglow(AtmosphereParams P)
{
    return P.nightP.x * lerp(f3(1.0f), float3(0.735f, 1.019f, 1.600f), P.glowClear.w);
}
float3 atmosNightHaze(AtmosphereParams P, float mu)
{
    return atmosAirglow(P) + P.glowClear.xyz * (1.2f / (saturate(mu) + 0.2f));
}
float3 atmosNightClear(AtmosphereParams P, float mu, float3 T)
{
    float m = saturate(mu);
    float shell = 1.0f / sqrt(1.0f - 0.9722f * (1.0f - m * m));
    return atmosAirglow(P) * (shell * T + f3(1.0f) - T)
         + P.glowClear.xyz * (1.2f / (m + 0.2f));
}
#line 260 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosphere.h.fsl"
float atmosPhaseAerosol(AtmosphereParams P, float cosT)
{
    if (P.nightP.w < 0.5f)
        return atmosPhaseMie(cosT, P.mieExt.w);
    return P.nightP.z * atmosPhaseMie(cosT, P.ozone.w)
         + (1.0f - P.nightP.z) * atmosPhaseCornetteShanks(cosT, P.nightP.y);
}





float atmosRaySphere(float3 ro, float3 rd, float rad)
{
    float b = dot(ro, rd);
    float c = dot(ro, ro) - rad * rad;
    float disc = b * b - c;
    if (disc < 0.0f) { return -1.0f; }
    float s = sqrt(disc);
    float t0 = -b - s;
    float t1 = -b + s;
    if (t1 < 0.0f) { return -1.0f; }
    return (t0 < 0.0f) ? t1 : t0;
}


float atmosHorizonCos(float r, float Rg)
{
    float s = Rg / max(r, 1.0f);
    return -sqrt(max(0.0f, 1.0f - s * s));
}
#line 320 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosphere.h.fsl"
bool atmosDeckSpan(AtmosphereParams P, float3 ro, float3 rd, float tMax,
                   out(float) tIn, out(float) tOut)
{
    tIn = 0.0f;
    tOut = -1.0f;
    float hw = P.profGeom.w;
    if (P.cloud.y <= 0.0f || hw <= 0.0f || tMax <= 0.0f) { return false; }

    float rHi = P.planet.x + P.profGeom.z + hw;
    float rLo = P.planet.x + P.profGeom.z - hw;
    float b = dot(ro, rd);
    float cH = dot(ro, ro) - rHi * rHi;
    float dH = b * b - cH;


    if (dH <= 0.0f) { return false; }
    float sH = sqrt(dH);
    float t0 = max(0.0f, -b - sH);
    float t1 = min(tMax, -b + sH);






    float cL = dot(ro, ro) - rLo * rLo;
    if (cL < 0.0f)
    {
        float sL = sqrt(max(0.0f, b * b - cL));
        t0 = max(t0, -b + sL);
    }
    if (t1 <= t0) { return false; }
    tIn = t0;
    tOut = t1;
    return true;
}




int atmosMarchPlan(AtmosphereParams P, float3 ro, float3 rd, float tMax,
                   int baseSteps, int deckSteps, int mode,
                   out(float4) planT, out(float3) planN)
{
    planT = f4(0.0f);
    planN = float3(float(baseSteps), 0.0f, 0.0f);

    float tIn, tOut;
    if (deckSteps <= 0 || !atmosDeckSpan(P, ro, rd, tMax, tIn, tOut))
    {
        return baseSteps;
    }




    float uIn = saturate(tIn / tMax);
    float uOut = saturate(tOut / tMax);
    if (mode ==  1 )
    {
        uIn = sqrt(uIn);
        uOut = sqrt(uOut);
    }

    int n0 = 0;
    int n2 = 0;
    if (baseSteps > 0)
    {




        float outside = max(uIn + (1.0f - uOut), 1.0e-6f);
        n0 = (uIn > 1.0e-5f) ? max(1, int(float(baseSteps) * uIn / outside + 0.5f)) : 0;
        n2 = (uOut < 1.0f - 1.0e-5f) ? max(1, baseSteps - n0) : 0;
    }

    planT = float4(tIn, tOut, uIn, uOut);
    planN = float3(float(n0), float(deckSteps), float(n2));
    return n0 + deckSteps + n2;
}



void atmosMarchStep(float4 planT, float3 planN, int s, float tMax, int mode,
                    out(float) t0, out(float) t1)
{
    int n0 = int(planN.x);
    int nD = int(planN.y);
    float u0, u1;

    if (nD <= 0)
    {



        u0 = float(s) / float(max(n0, 1));
        u1 = float(s + 1) / float(max(n0, 1));
    }
    else if (s < n0)
    {
        u0 = planT.z * (float(s) / float(n0));
        u1 = planT.z * (float(s + 1) / float(n0));
    }
    else if (s < n0 + nD)
    {



        int k = s - n0;
        t0 = planT.x + (planT.y - planT.x) * (float(k) / float(nD));
        t1 = planT.x + (planT.y - planT.x) * (float(k + 1) / float(nD));
        return;
    }
    else
    {
        int n2 = max(int(planN.z), 1);
        int k = s - n0 - nD;
        u0 = planT.w + (1.0f - planT.w) * (float(k) / float(n2));
        u1 = planT.w + (1.0f - planT.w) * (float(k + 1) / float(n2));
    }

    t0 = (mode ==  1 ) ? (u0 * u0 * tMax) : (u0 * tMax);
    t1 = (mode ==  1 ) ? (u1 * u1 * tMax) : (u1 * tMax);
}





float atmosUnitFromUv(float u, float n) { return (u - 0.5f / n) / max(1.0f - 1.0f / n, 1.0e-6f); }
float atmosUvFromUnit(float x, float n) { return 0.5f / n + x * (1.0f - 1.0f / n); }





float2 atmosTransmittanceUv(AtmosphereParams P, float r, float mu)
{
    float Rg = P.planet.x;
    float Rt = P.planet.y;
    float H = sqrt(max(0.0f, Rt * Rt - Rg * Rg));
    float rho = sqrt(max(0.0f, r * r - Rg * Rg));
    float d = max(0.0f, -r * mu + sqrt(max(0.0f, r * r * (mu * mu - 1.0f) + Rt * Rt)));
    float dMin = Rt - r;
    float dMax = rho + H;
    float xMu = (dMax - dMin > 1.0e-3f) ? saturate((d - dMin) / (dMax - dMin)) : 0.0f;
    float xR = saturate(rho / max(H, 1.0e-3f));
    return float2(atmosUvFromUnit(xMu, P.lutDims.z), atmosUvFromUnit(xR, P.lutDims.w));
}

void atmosTransmittanceParams(AtmosphereParams P, float2 uv, out(float) r, out(float) mu)
{
    float Rg = P.planet.x;
    float Rt = P.planet.y;
    float xMu = atmosUnitFromUv(uv.x, P.lutDims.z);
    float xR = atmosUnitFromUv(uv.y, P.lutDims.w);
    float H = sqrt(max(0.0f, Rt * Rt - Rg * Rg));
    float rho = H * saturate(xR);
    r = sqrt(rho * rho + Rg * Rg);
    float dMin = Rt - r;
    float dMax = rho + H;
    float d = dMin + saturate(xMu) * (dMax - dMin);
    mu = (d < 1.0e-3f) ? 1.0f : clamp((H * H - rho * rho - d * d) / (2.0f * r * d), -1.0f, 1.0f);
}





float2 atmosMultiScatterUv(AtmosphereParams P, float r, float muSun)
{
    float xS = saturate(muSun * 0.5f + 0.5f);
    float xR = saturate((r - P.planet.x) / max(P.planet.y - P.planet.x, 1.0f));
    return float2(atmosUvFromUnit(xS, P.lutDims2.x), atmosUvFromUnit(xR, P.lutDims2.y));
}

void atmosMultiScatterParams(AtmosphereParams P, float2 uv, out(float) r, out(float) muSun)
{
    float xS = atmosUnitFromUv(uv.x, P.lutDims2.x);
    float xR = atmosUnitFromUv(uv.y, P.lutDims2.y);
    muSun = clamp(saturate(xS) * 2.0f - 1.0f, -1.0f, 1.0f);
#line 526 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosphere.h.fsl"
    float rGround = P.planet.x +  10.0f ;
    r = max(rGround, P.planet.x + saturate(xR) * (P.planet.y - P.planet.x));
}
#line 541 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/atmosphere.h.fsl"
void atmosSkyViewParams(AtmosphereParams P, float2 uv, float r,
                        out(float) viewZenithCos, out(float) lightViewCos)
{
    float u = atmosUnitFromUv(uv.x, P.lutDims.x);
    float v = atmosUnitFromUv(uv.y, P.lutDims.y);
    u = saturate(u);
    v = saturate(v);

    float Rg = P.planet.x;
    float cosBeta = sqrt(max(0.0f, r * r - Rg * Rg)) / max(r, 1.0f);
    float beta = acos(clamp(cosBeta, -1.0f, 1.0f));
    float zenithHorizonAngle =  3.14159265358979323846f  - beta;

    if (v < 0.5f)
    {
        float c = 1.0f - 2.0f * v;
        c = 1.0f - c * c;
        viewZenithCos = cos(zenithHorizonAngle * c);
    }
    else
    {
        float c = v * 2.0f - 1.0f;
        c = c * c;
        viewZenithCos = cos(zenithHorizonAngle + beta * c);
    }
    float c2 = u * u;
    lightViewCos = -(c2 * 2.0f - 1.0f);
}

float2 atmosSkyViewUv(AtmosphereParams P, float r, float viewZenithCos, float lightViewCos)
{
    float Rg = P.planet.x;
    float cosBeta = sqrt(max(0.0f, r * r - Rg * Rg)) / max(r, 1.0f);
    float beta = acos(clamp(cosBeta, -1.0f, 1.0f));
    float zenithHorizonAngle =  3.14159265358979323846f  - beta;
    float viewZenithAngle = acos(clamp(viewZenithCos, -1.0f, 1.0f));

    float v;
    if (viewZenithAngle < zenithHorizonAngle)
    {
        float c = (zenithHorizonAngle > 1.0e-4f) ? (viewZenithAngle / zenithHorizonAngle) : 0.0f;
        c = sqrt(max(0.0f, 1.0f - c));
        v = (1.0f - c) * 0.5f;
    }
    else
    {
        float c = (beta > 1.0e-4f) ? ((viewZenithAngle - zenithHorizonAngle) / beta) : 0.0f;
        v = sqrt(saturate(c)) * 0.5f + 0.5f;
    }
    float u = sqrt(saturate(-lightViewCos * 0.5f + 0.5f));
    return float2(atmosUvFromUnit(saturate(u), P.lutDims.x),
                  atmosUvFromUnit(saturate(v), P.lutDims.y));
}




float2 atmosSkyViewUvFromDir(AtmosphereParams P, float r, float3 dir)
{
    float3 toSun = P.sunDir.xyz;


    float3 sunH = toSun - float3(0.0f, 0.0f, 1.0f) * toSun.z;
    float sunHLen = length(sunH);
    float3 dirH = dir - float3(0.0f, 0.0f, 1.0f) * dir.z;
    float dirHLen = length(dirH);
    float lightViewCos = 1.0f;
    if (sunHLen > 1.0e-4f && dirHLen > 1.0e-4f)
    {
        lightViewCos = clamp(dot(sunH / sunHLen, dirH / dirHLen), -1.0f, 1.0f);
    }
    return atmosSkyViewUv(P, r, clamp(dir.z, -1.0f, 1.0f), lightViewCos);
}
#line 57 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyradiance.h.fsl"
#line 52 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyradiance.h.fsl"
float3 atmosSkyRadianceNative(float3 dir, float r)
{
    float2 uv = atmosSkyViewUvFromDir(gAtmosParams, r, dir);
    float vRow = 0.5f - 0.5f / max(gAtmosParams.lutDims.y, 2.0f);
    if (uv.y > vRow)
    {
        uv.y = vRow;
        float muRow, unusedLvc;
        atmosSkyViewParams(gAtmosParams, float2(0.5f, vRow), r, muRow, unusedLvc);
        float3 toSun = gAtmosParams.sunDir.xyz;
        float3 d = dir * rsqrt(max(dot(dir, dir), 1.0e-12f));
        float den = sqrt(max(0.0f, 1.0f - muRow * muRow))
                     * sqrt(max(0.0f, 1.0f - toSun.z * toSun.z));
        float lvc = (den > 1.0e-6f)
                     ? clamp((dot(d, toSun) - muRow * toSun.z) / den, -1.0f, 1.0f) : 1.0f;
        uv.x = atmosSkyViewUv(gAtmosParams, r, muRow, lvc).x;
    }
    float3 Lgap = SampleLvlTex2D(gAtmosSkyViewClear, gSamplerBilinearClamp, uv, 0).rgb;
    float3 Lmix = SampleLvlTex2D(gAtmosSkyView, gSamplerBilinearClamp, uv, 0).rgb;
    return max(lerp(Lgap, Lmix, saturate(gAtmosParams.deckMix.z)), f3(0.0f));
}








float3 atmosHorizonDirSameAngle(float3 d)
{
    float3 s = gAtmosParams.sunDir.xyz;
    float sH = sqrt(max(0.0f, 1.0f - s.z * s.z));
    float3 dH = float3(d.x, d.y, 0.0f);
    float dHl = length(dH);
    if (!(sH > 1.0e-4f))
        return (dHl > 1.0e-6f) ? (dH / dHl) : float3(1.0f, 0.0f, 0.0f);
    float3 sh = float3(s.x, s.y, 0.0f) / sH;
    float3 side = float3(-sh.y, sh.x, 0.0f);
    float cphi = clamp(dot(d, s) / sH, -1.0f, 1.0f);
    float sphi = sqrt(max(0.0f, 1.0f - cphi * cphi)) * ((dot(dH, side) < 0.0f) ? -1.0f : 1.0f);
    return sh * cphi + side * sphi;
}
#line 112 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyradiance.h.fsl"
float3 atmosSunFloorDir(float3 d, float thetaF)
{
    if (!(thetaF > 0.0f)) { return d; }
    float3 s = gAtmosParams.sunDir.xyz;
    float sH = sqrt(max(0.0f, 1.0f - s.z * s.z));
    float dHl = sqrt(max(0.0f, 1.0f - d.z * d.z));
    float den = sH * dHl;
    if (!(den > 1.0e-4f)) { return d; }
    float th = acos(clamp(dot(d, s), -1.0f, 1.0f));
    float thF = min(sqrt(th * th + thetaF * thetaF), 3.14159265f);
    float cphi = clamp((cos(thF) - d.z * s.z) / den, -1.0f, 1.0f);
    float sphi = sqrt(max(0.0f, 1.0f - cphi * cphi));
    float3 sh = float3(s.x, s.y, 0.0f) / sH;
    float3 side = float3(-sh.y, sh.x, 0.0f);
    if (dot(float3(d.x, d.y, 0.0f), side) < 0.0f) { sphi = -sphi; }
    return float3((sh * cphi + side * sphi).xy * dHl, d.z);
}
#line 143 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyradiance.h.fsl"
float3 atmosSunBeamAt(float r)
{
    float mu = gAtmosParams.sunDir.w;
    float muH = atmosHorizonCos(r, gAtmosParams.planet.x);
    if (!(mu > muH)) { return f3(0.0f); }
    float4 tr = SampleLvlTex2D(gAtmosTransmittance, gSamplerBilinearClamp,
                               atmosTransmittanceUv(gAtmosParams, r, mu), 0);
    float cosF = (mu - muH) / max(1.0f - muH, 1.0e-6f);
    return tr.rgb * lerp(1.0f, tr.a, saturate(gAtmosParams.deckMix.x)) * gAtmosParams.solar.xyz * cosF;
}







float3 atmosHorizonLimit(float3 dir, float3 L)
{
    float s = dir.z * rsqrt(max(dot(dir, dir), 1.0e-12f));
    float A = gShadowParams.skyHaze2.w * (1.0f - smoothstep(0.10f, 0.34f, s));
    if (!(A > 1.0e-9f)) { return L; }
    float y = dot(L, float3(0.2126f, 0.7152f, 0.0722f));
    float q = min(max(y, 0.0f) / A, 16.0f);
    float q2 = q * q;
    return L + f3(A * (sqrt(sqrt(1.0f + q2 * q2)) - q));
}
#line 189 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyradiance.h.fsl"
float3 atmosCloudAerial(float3 dir, float3 Lc)
{
    float k = saturate(gSkyView.radiance.y);
    if (!(k > 0.0f)) { return Lc; }
    float3 d = dir * rsqrt(max(dot(dir, dir), 1.0e-12f));
    float r = gSkyView.sunDirW.w;
    float Rg = gAtmosParams.planet.x;
    float rc = max(gSkyView.elemRadiance.w, r + max(gSkyView.radiance.z, 1.0f));
    float mu = max(d.z, atmosHorizonCos(r, Rg) + 1.0e-4f);
    float dist = -r * mu + sqrt(max(0.0f, r * r * mu * mu + (rc - r) * (rc + r)));
    float muc = clamp((r * mu + dist) / rc, -1.0f, 1.0f);
    float3 T0 = SampleLvlTex2D(gAtmosTransmittance, gSamplerBilinearClamp,
                               atmosTransmittanceUv(gAtmosParams, r, mu), 0).rgb;
    float3 Tc = SampleLvlTex2D(gAtmosTransmittance, gSamplerBilinearClamp,
                               atmosTransmittanceUv(gAtmosParams, rc, muc), 0).rgb;
    float3 Tv = saturate(T0 / max(Tc, f3(1.0e-6f)));
    float3 Ls = atmosHorizonLimit(d, atmosSkyRadianceNative(d, r) * gSkyView.radiance.w);
    float3 Lin = min(Ls * (f3(1.0f) - Tv) / max(f3(1.0f) - T0, f3(1.0e-4f)), Ls);
    return lerp(Lc, Lc * Tv + Lin, k);
}
#line 235 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyradiance.h.fsl"
float atmosHazeTAt(float3 dir, float r)
{
    float4 h0 = gShadowParams.skyHaze0;
    float3 d = dir * rsqrt(max(dot(dir, dir), 1.0e-12f));
    float s = max(d.z, 0.0f);
    float M = max(h0.z, 1.0f);
    float h = max(r - gAtmosParams.planet.x, 0.0f);
    float am = rsqrt(s * s + 1.0f / (M * M));
    return exp(-h0.x * exp(-h / max(h0.y, 1.0f)) * am);
}

float3 atmosHazeRadianceAt(float3 dir, float r, float scale)
{
    float4 h2 = gShadowParams.skyHaze2;
    float3 anchor = f3(h2.x);
    if (h2.y > 0.0f) {
        anchor += h2.y * atmosSunBeamAt(h2.z);
    }
    const float3 kY = float3(0.2126f, 0.7152f, 0.0722f);
    float lvl = dot(anchor, kY) * gShadowParams.skyHaze0.w;
    float3 d = dir * rsqrt(max(dot(dir, dir), 1.0e-12f));
    float3 hz = atmosSkyRadianceNative(atmosHorizonDirSameAngle(d), r);
    float hl = dot(hz, kY);




    lvl = min(lvl, hl * scale);
    if (!(hl > 1.0e-20f)) { return f3(0.0f); }

    float4 h1 = gShadowParams.skyHaze1;
    float3 hue = lerp(hz / hl, h1.xyz, saturate(h1.w));
    return hue * lvl;
}


float3 atmosHazeOverAt(float3 dir, float3 L, float r, float scale)
{
    if (!(gShadowParams.skyHaze0.x > 0.0f)) { return L; }
    float T = atmosHazeTAt(dir, r);
    return L * T + atmosHazeRadianceAt(dir, r, scale) * (1.0f - T);
}


float3 atmosSkyHazedAt(float3 dir, float3 L, float r, float scale)
{
    return atmosHazeOverAt(dir, atmosHorizonLimit(dir, L), r, scale);
}


float atmosHazeOn() { return gShadowParams.skyHaze0.x; }
float atmosHazeT(float3 dir) { return atmosHazeTAt(dir, gSkyView.sunDirW.w); }
float3 atmosSkyHazed(float3 dir, float3 L) { return atmosSkyHazedAt(dir, L, gSkyView.sunDirW.w, gSkyView.radiance.w); }

float3 atmosHazeOver(float3 dir, float3 L) { return atmosHazeOverAt(dir, L, gSkyView.sunDirW.w, gSkyView.radiance.w); }
#line 58 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/aerial.h.fsl"
#line 24 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/aerial.h.fsl"
bool apFogActive()
{
    return gShadowParams.apFog0.x > 0.5f && gFrameData.skyZenith.x > 0.0f;
}



float2 apAtlasUv(float2 uv, float k, float row0)
{
    const float W = gShadowParams.apFog1.x;
    const float H = gShadowParams.apFog1.y;
    const float N = gShadowParams.apFog1.z;
    const float x = k * W + clamp(uv.x * W, 0.5f, W - 0.5f);
    const float y = row0 + clamp(uv.y * H, 0.5f, H - 0.5f);
    return float2(x / (W * N), y / (2.0f * H));
}






void apSampleAir(float3 worldPosRel, float airLen, out(float3) T, out(float3) L)
{
    const float4 clip = mul(gFrameData.viewProj, float4(worldPosRel, 1.0f));
    const float2 ndc = clip.xy / max(clip.w, 1.0e-6f);
    const float2 uv = saturate(float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f));

    const float D = gShadowParams.apFog0.y;
    const float N = gShadowParams.apFog1.z;
    const float H = gShadowParams.apFog1.y;
    const float w = sqrt(saturate(airLen / max(D, 1.0f))) * N - 1.0f;
    const float k0 = floor(w);
    const float f = w - k0;
    const float k1 = min(k0 + 1.0f, N - 1.0f);

    float3 L0 = f3(0.0f), T0 = f3(1.0f);
    if (k0 >= 0.0f)
    {
        L0 = SampleLvlTex2D(gAtmosAerial, gSamplerBilinearClamp, apAtlasUv(uv, k0, 0.0f), 0).rgb;
        T0 = SampleLvlTex2D(gAtmosAerial, gSamplerBilinearClamp, apAtlasUv(uv, k0, H), 0).rgb;
    }
    const float3 L1 = SampleLvlTex2D(gAtmosAerial, gSamplerBilinearClamp, apAtlasUv(uv, k1, 0.0f), 0).rgb;
    const float3 T1 = SampleLvlTex2D(gAtmosAerial, gSamplerBilinearClamp, apAtlasUv(uv, k1, H), 0).rgb;
    T = lerp(T0, T1, f);
    L = lerp(L0, L1, f) * gFrameData.skyZenith.x;
}



float3 apSampleFar(float3 worldPosRel)
{
    const float4 clip = mul(gFrameData.viewProj, float4(worldPosRel, 1.0f));
    const float2 ndc = clip.xy / max(clip.w, 1.0e-6f);
    const float2 uv = saturate(float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f));
    const float N = gShadowParams.apFog1.z;
    return SampleLvlTex2D(gAtmosAerial, gSamplerBilinearClamp, apAtlasUv(uv, N - 1.0f, 0.0f), 0).rgb
         * gFrameData.skyZenith.x;
}







float apDomeFade(float3 worldPosRel)
{
    const float R = gShadowParams.apFog0.w;
    if (!(R > 0.0f)) { return 0.0f; }
    const float3 ray = worldPosRel - float3(0.0f, 0.0f, gFrameData.skyZenith.y);
    return smoothstep(R * gShadowParams.apFog1.w, R, length(ray));
}


float apSeaDomeFade(float3 worldPosRel)
{
    const float R = gShadowParams.apFog0.w;
    if (!(R > 0.0f)) { return 0.0f; }
    const float3 ray = worldPosRel - float3(0.0f, 0.0f, gFrameData.skyZenith.y);
    return smoothstep(R * gShadowParams.apFog2.x, R, length(ray));
}

void apDome(float3 worldPosRel, inout(float3) T, inout(float3) L)
{
    const float w = apDomeFade(worldPosRel);
    if (w > 0.0f)
    {


        L = lerp(L, apSampleFar(worldPosRel), w);
        T = T * (1.0f - w);
    }
}




void apSample(float3 worldPosRel, float airLen, out(float3) T, out(float3) L)
{
    apSampleAir(worldPosRel, airLen, T, L);
    apDome(worldPosRel, T, L);
}




float apTransmittanceMean(float3 worldPosRel, float airLen)
{
    float3 T, L;
    apSample(worldPosRel, airLen, T, L);
    return dot(T, f3(1.0f / 3.0f));
}
#line 59 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
#line 87 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float4 fogSkySample(float2 pixelXy)
{
    return SampleLvlTex2D(gSkyColor, gSamplerBilinearClamp, pixelXy * gFrameData.fogParams.zw, 0);
}
#line 133 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float3 fogHazeTarget(float3 worldPosRel, float fogAir)
{
    float scale = gFrameData.skyZenith.x;
    if (!(scale > 0.0f)) { return gFrameData.fogColNear.rgb; }
    float3 ray = worldPosRel - float3(0.0f, 0.0f, gFrameData.skyZenith.y);
    float3 dir = ray * rsqrt(max(dot(ray, ray), 1.0e-12f));
    float knee = clamp(gFrameData.froxelZ.z, 1.0e-3f, 0.999f);
    float nearW = 1.0f - saturate((1.0f - fogAir) / knee);




    if (dir.z < 0.0f) { dir = atmosHorizonDirSameAngle(dir); }


    float floorDeg = floor(gFrameData.skyZenith.z);
    float sinLift = gFrameData.skyZenith.z - floorDeg;
    dir.z = max(dir.z, sinLift * nearW);







    if (floorDeg > 0.0f)
    {
        float mu = clamp(dir.z, -1.0f, 1.0f);
        float2 hz = dir.xy * rsqrt(max(dot(dir.xy, dir.xy), 1.0e-12f));
        float3 dU = float3(hz * sqrt(max(0.0f, 1.0f - mu * mu)), mu);
        dir = atmosSunFloorDir(dU, radians(floorDeg));
    }



    float3 L = atmosSkyRadianceNative(dir, gAtmosParams.planet.w) * scale;
    return atmosSkyHazedAt(dir, L, gAtmosParams.planet.w, scale);
}
#line 186 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float3 fogSkyTarget(float4 s, float skyShare, float3 haze)
{
    float3 mw = gFrameData.fogColNear.rgb;
    float w = gFrameData.fogColNear.w;
    float3 sky = s.rgb + haze * (1.0f - s.a);
    return lerp(mw, sky, w * skyShare) + (haze - mw) * (w * (1.0f - skyShare));
}
#line 236 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float fogSkyShare(float fogAir)
{


    float knee = clamp(gFrameData.froxelZ.z, 0.0f, 0.999f);
    return smoothstep(knee, 1.0f, 1.0f - fogAir);
}





float3 fogSkyColor(float2 pixelXy)
{
    return fogSkyTarget(fogSkySample(pixelXy), 1.0f, gFrameData.fogColNear.rgb);
}





float3 fogSkyColorAt(float2 pixelXy, float fogAir, float3 worldPosRel)
{
    return fogSkyTarget(fogSkySample(pixelXy), fogSkyShare(fogAir), fogHazeTarget(worldPosRel, fogAir));
}
#line 285 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float fogExtinction(float fogAir, float skyBehind)
{
    float ramp = pow(1.0f - fogAir, gFrameData.timeParams.w);
    return 1.0f - gFrameData.skyParams.w * ramp * skyBehind;
}
#line 327 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float3 apSkyMatchSky(float3 dir)
{
    const float scale = gFrameData.skyZenith.x;
    const float r = gAtmosParams.planet.w;
    if (dir.z < 0.0f) { dir = atmosHorizonDirSameAngle(dir); }
    return atmosSkyHazedAt(dir, atmosSkyRadianceNative(dir, r) * scale, r, scale);
}

float3 apSkyMatchWith(float3 worldPosRel, float3 L, float3 Lsky)
{
    const float3 Lfar = apSampleFar(worldPosRel);
    return Lsky * saturate(L / max(Lfar, f3(1.0e-6f)));
}
#line 358 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float2 airTabSunHz()
{
    const float2 s = gAtmosParams.sunDir.xy;
    const float l = dot(s, s);
    return (l > 1.0e-8f) ? s * rsqrt(l) : float2(1.0f, 0.0f);
}

float3 airTabDir(float2 c)
{
    const float2 sh = airTabSunHz();
    const float lvc = 1.0f - 2.0f * c.x * c.x;
    const float z = c.y * c.y;
    const float2 hz = lvc * sh + sqrt(max(0.0f, 1.0f - lvc * lvc)) * float2(-sh.y, sh.x);
    return float3(hz * sqrt(max(0.0f, 1.0f - z * z)), z);
}


float2 airTabUv(float3 dir)
{
    const float3 s = gAtmosParams.sunDir.xyz;
    const float sH2 = dot(s.xy, s.xy);
    float z = 0.0f, lvc = 1.0f;
    if (dir.z < 0.0f) {
        if (sH2 > 1.0e-8f) { lvc = clamp(dot(dir, s) * rsqrt(sH2), -1.0f, 1.0f); }
    } else {
        z = dir.z;
        const float dH2 = dot(dir.xy, dir.xy);
        if (sH2 > 1.0e-8f && dH2 > 1.0e-8f) { lvc = clamp(dot(dir.xy, s.xy) * rsqrt(sH2 * dH2), -1.0f, 1.0f); }
    }
    const float2 c = float2(sqrt(saturate(0.5f - 0.5f * lvc)), sqrt(saturate(z)));
    return (c * float2( 256.0f  - 1.0f,  128.0f  - 1.0f) + 0.5f) / float2( 256.0f ,  128.0f );
}

float3 apSkyMatchSkyAt(float3 dir)
{
    const float4 t = SampleLvlTex2D(gAirSkyTab, gSamplerBilinearClamp, airTabUv(dir), 0);
    if (t.a == gFrameData.skyZenith.x) { return t.rgb; }
    return apSkyMatchSky(dir);
}

float3 apSkyMatch(float3 worldPosRel, float3 L)
{
    const float3 ray = worldPosRel - float3(0.0f, 0.0f, gFrameData.skyZenith.y);
    const float3 dir = ray * rsqrt(max(dot(ray, ray), 1.0e-12f));
    const float3 Lsky = apSkyMatchSkyAt(dir);
    const float3 Lfar = apSampleFar(worldPosRel);




    return Lsky * saturate(L / max(Lfar, f3(1.0e-6f)));
}
#line 434 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float apSeaHorizonDist()
{
    const float hW = -waterFogPlaneRelZ();
    if (!(hW > 0.0f)) { return 0.0f; }
    const float kUnitM = 0.9144f / 64.0f;
    return sqrt(2.0f * 6371000.0f * hW * kUnitM) / kUnitM;
}


float apSeaAirLen(float3 worldPosRel)
{
    const float d = length(worldPosRel);
    const float dH = apSeaHorizonDist();
    return (dH > 0.0f) ? min(d, dH) : d;
}
#line 462 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float seaSlopeAlpha()
{
    const float a = gShadowParams.apFog2.y;
    return (a > 0.0f) ? a : 0.2f;
}
float3 seaSkyAtElev(float2 hz, float e)
{
    const float scale = gFrameData.skyZenith.x;
    const float r = gAtmosParams.planet.w;
    const float3 d = float3(hz * cos(e), sin(e));
    return atmosSkyHazedAt(d, atmosSkyRadianceNative(d, r) * scale, r, scale);
}

float3 seaFacetReflect(float3 dir, out float Feff)
{
    const float azN = rsqrt(max(dir.x * dir.x + dir.y * dir.y, 1.0e-12f));
    const float2 hz = float2(dir.x, dir.y) * azN;
    float3 w, cosL, elev;
    seaFacetNodes(asin(saturate(-dir.z)), atan(seaSlopeAlpha() * 0.70710678f), w, cosL, elev);
    const float eta = 1.0f /  1.333f ;
    const float3 F = float3(fresnelDielectric(saturate(cosL.x), eta),
                            fresnelDielectric(saturate(cosL.y), eta),
                            fresnelDielectric(saturate(cosL.z), eta));
    const float3 wF = w * F;
    const float sw = max(w.x + w.y + w.z, 1.0e-6f);
    const float swF = max(wF.x + wF.y + wF.z, 1.0e-6f);
    Feff = swF / sw;
    return (wF.x * seaSkyAtElev(hz, elev.x) + wF.y * seaSkyAtElev(hz, elev.y)
          + wF.z * seaSkyAtElev(hz, elev.z)) / swF;
}




float3 seaDeepColumn(float3 dir)
{
    float3 ins, tr;
    waterColumn(dir, 0.0f, true, ins, tr);
    return ins;
}
#line 516 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float2 seaTabSunHz()
{
    const float2 s = gAtmosParams.sunDir.xy;
    const float l = dot(s, s);
    return (l > 1.0e-12f) ? s * rsqrt(l) : float2(1.0f, 0.0f);
}

float3 seaTabDir(float2 c)
{
    const float2 sHz = seaTabSunHz();
    const float phi = c.x * 3.14159265f;
    const float dep = c.y * c.y * 1.57079633f;
    const float2 hz = cos(phi) * sHz + sin(phi) * float2(-sHz.y, sHz.x);
    return float3(hz * cos(dep), -sin(dep));
}

float2 seaTabUv(float3 dir)
{
    const float2 hz = dir.xy * rsqrt(max(dot(dir.xy, dir.xy), 1.0e-12f));
    const float phi = acos(clamp(dot(hz, seaTabSunHz()), -1.0f, 1.0f));
    const float dep = asin(saturate(-dir.z));
    const float2 c = float2(phi * 0.31830989f, sqrt(dep * 0.63661977f));
    return (c * ( 256.0f  - 1.0f) + 0.5f) /  256.0f ;
}
#line 569 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float4 seaFacetMirrorTap(float2 uv, float2 uvC, float lodMin, float reflSize)
{
    const float sep = length((uv - uvC) * reflSize);
    const float lod = max(lodMin, log2(max(0.5f * sep, 1.0f)));
    const float lodC = min(lod,  3.0f );
    const float reach = max(0.5f * sep, exp2(lodC)) / max(reflSize, 1.0f);






    const float2 lim = min(uv, f2(1.0f) - uv);
    const float keep = saturate(lim.y / max(reach, 1.0e-4f)) * exp2(lodC - lod);
    if (!(keep > 0.0f)) { return f4(0.0f); }
    return SampleLvlTex2D(gReflectMips, gSamplerTrilinearClamp, saturate(uv), lodC) * keep;
}
#line 608 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float3 seaSkyMeltReflect(float3 dir, out float Feff)
{
    const float scale = gShadowParams.apFog2.z;
    const float fade = saturate(gShadowParams.apFog2.w);
    float FeffClear;
    const float3 clear = seaFacetReflect(dir, FeffClear);
    Feff = FeffClear;
    if (!(scale > 0.0f) || !(fade > 0.0f) || gFrameData.gReflWaterClip.z != 0.0f) { return clear; }
    const float azN = rsqrt(max(dir.x * dir.x + dir.y * dir.y, 1.0e-12f));
    const float2 hz = float2(dir.x, dir.y) * azN;
    const float g = asin(saturate(-dir.z));
    const float sigma = min(atan(seaSlopeAlpha() * 0.70710678f), 0.9069f) * scale;
    const float eta = 1.0f /  1.333f ;
    const float2 rs = gShadowParams.screenParams.xy;
    float2 uv[ 8 ];
    float wF[ 8 ];
    float sw = 0.0f, swF = 0.0f;
    [unroll] for (int k = 0; k <  8 ; ++k) {
        const float u = -2.0f + 4.0f * ((float)k + 0.5f) / (float) 8 ;
        const float t = sigma * u;
        const float cosL = sin(g + t);
        const float wv = exp(-0.5f * u * u) * max(cosL, 0.0f);
        const float e = abs(g + 2.0f * t);


        const float4 c = mul(gFrameData.viewProj, float4(float3(hz * cos(e), -sin(e)), 0.0f));
        const float2 n = c.xy / max(c.w, 1.0e-6f);
        uv[k] = (c.w > 0.0f) ? float2(n.x * 0.5f + 0.5f, 0.5f - n.y * 0.5f) : f2(-4.0f);
        wF[k] = wv * fresnelDielectric(saturate(cosL), eta);
        sw += wv;
        swF += wF[k];
    }
    swF = max(swF, 1.0e-6f);
    float3 acc = f3(0.0f);
    float miss = 0.0f;
    [unroll] for (int k = 0; k <  8 ; ++k) {

        const float py = uv[k].y * rs.y;
        const float keep = saturate(min(py, rs.y - py) * (1.0f / 16.0f));
        float4 m = f4(0.0f);
        if (keep > 0.0f) { m = SampleLvlTex2D(gSkyStreak, gSamplerBilinearClamp, saturate(uv[k]), 0.0f) * keep; }
        acc += wF[k] * m.rgb;
        miss += wF[k] * (1.0f - m.a);
    }
    Feff = lerp(FeffClear, swF / max(sw, 1.0e-6f), fade);
    return lerp(clear, (acc + miss * clear) / swF, fade);
}
float3 apDomeTarget(float3 worldPosRel)
{
    const float scale = gFrameData.skyZenith.x;
    const float r = gAtmosParams.planet.w;
    const float3 ray = worldPosRel - float3(0.0f, 0.0f, gFrameData.skyZenith.y);
    const float3 dir = ray * rsqrt(max(dot(ray, ray), 1.0e-12f));
    const float hW = -waterFogPlaneRelZ();
    if (dir.z >= 0.0f || gFrameData.skyZenith.y != 0.0f || !(hW > 0.0f) || !waterFogActive())
    {
        return apSkyMatchSkyAt(dir);
    }
    const float3 hit = dir * (hW / max(-dir.z, 1.0e-6f));
    float Fr;







    const float3 Lrefl = seaSkyMeltReflect(dir, Fr);
    const float3 sea = Lrefl * Fr + seaDeepColumn(dir) * (1.0f - Fr);
    float3 T, L;
    apSampleAir(hit, apSeaAirLen(hit), T, L);
    return sea * T + apSkyMatch(hit, L);
}
#line 695 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
bool apSeabedMelts()
{
    return gShadowParams.apFog3.x > 0.5f && gFrameData.skyZenith.y == 0.0f && waterFogActive()
        && waterFogPlaneRelZ() < 0.0f;
}
#line 712 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
float3 apApplyFog(float3 lit, float3 worldPosRel)
{
    float2 wf = waterFogSample(worldPosRel);
    float3 behind = waterFogComposite(lit, worldPosRel, wf);
    if (waterCameraSubmerged()) { return behind; }
    float3 T, L;
    apSampleAir(worldPosRel, length(worldPosRel) * (1.0f - wf.y), T, L);
    float3 c = behind * T + apSkyMatch(worldPosRel, L);





    float w = 0.0f;
    if (wf.y > 0.0f)
    {
        if (apSeabedMelts())
        {
            const float pz = waterFogPlaneRelZ();
            w = apSeaDomeFade(worldPosRel * saturate(pz / min(worldPosRel.z, pz)));
        }
    }
    else { w = apDomeFade(worldPosRel); }
    if (w > 0.0f) { c = lerp(c, apDomeTarget(worldPosRel), w); }
    return c;
}






float3 applyFog(float3 lit, float3 worldPosRel, float2 pixelXy)
{




    if (apFogActive()) { return apApplyFog(lit, worldPosRel); }



    float fog = mwFogFactorAt(worldPosRel);




    float2 wf = waterFogSample(worldPosRel);









    fog = saturate(fog);






    if (fog >= 1.0f && wf.x == 0.0f && wf.y == 0.0f && !waterCameraSubmerged()) { return lit; }

    float4 s = fogSkySample(pixelXy);
#line 849 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
    float fogAir = mwFogAirShare(fog, wf.y, length(worldPosRel));
#line 875 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
    if (waterCameraSubmerged()) { fogAir = 1.0f; }
#line 909 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
    float upness = worldPosRel.z * rsqrt(max(dot(worldPosRel, worldPosRel), 1.0e-12f));
    float skyBehind = max(s.a, saturate(upness *  38.0f ));
#line 966 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skydome.h.fsl"
    float3 behind = waterFogComposite(lit, worldPosRel, wf);





    behind *= fogExtinction(fogAir, skyBehind);










    if (pgiFogFieldOn()) {
        const float dist = length(worldPosRel);
        const float tMid = 0.5f + 0.5f * saturate(gFrameData.fogParams.x / max(dist, 1.0f));
        const float4 ff = pgiFogField(worldPosRel * tMid + gFrameData.lodEye.xyz);
        return lerp(lerp(behind, ff.rgb, ff.a), behind, fogAir);
    }

    return lerp(fogSkyTarget(s, fogSkyShare(fogAir), fogHazeTarget(worldPosRel, fogAir)), behind, fogAir);

}
#line 51 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
#line 74 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
STRUCT(VSOutput)
{
    DATA(float4, Position, SV_Position);
    DATA(float3, WorldPos, TEXCOORD0);
    DATA(float3, Normal, TEXCOORD1);
    DATA(CENTROID(float), Fog, TEXCOORD2);
    DATA(float2, Lattice, TEXCOORD3);
    DATA(FLAT(uint4), Cell, TEXCOORD4);
#line 82
};


float3 loadVertexColor(uint slot, int x, int y)
{
    uint c = gTerrainColor[slot *  4225u  + (uint)(y *  65  + x)];
    return float3(float(c & 0xFFu), float((c >> 8u) & 0xFFu), float((c >> 16u) & 0xFFu))
         * (1.0f / 255.0f);
}

uint terrainCellAt(int lx, int ly, uint spanX, uint spanY)
{
    if (lx < 0 || ly < 0 || lx >= (int)spanX || ly >= (int)spanY) { return 0u; }
    return gTerrainCellGrid[(uint)ly * spanX + (uint)lx];
}
#line 108 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
uint landSquareIndex(int lx, int ly, uint spanX, uint spanY, int tx, int ty)
{
    if (tx < 0) { --lx; tx += 16; } else if (tx > 15) { ++lx; tx -= 16; }
    if (ty < 0) { --ly; ty += 16; } else if (ty > 15) { ++ly; ty -= 16; }
    uint cell = terrainCellAt(lx, ly, spanX, spanY);
    if (cell == 0u) { return  0xFFFFFFFFu ; }
    return (cell - 1u) *  256u  + (uint)(ty * 16 + tx);
}



uint landTexSlot(uint idx) { return (idx ==  0xFFFFFFFFu ) ? 0u : gTerrainTex[idx]; }


uint landParamSlot(uint idx) { return (idx ==  0xFFFFFFFFu ) ? 0u : gTerrainParamTex[idx]; }
#line 148 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
float3 sampleLand(uint slot, float2 uv, float2 gdx, float2 gdy, bool useGrad)
{
    uint bucket = slot >> 16u;
    uint layer = slot & 0xFFFFu;
    if (useGrad) {
        return  gTerrainArrays[bucket].SampleGrad(gSamplerAnisotropic, float3(uv, float(layer)), gdx, gdy) .
#line 154 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
rgb;
    }
    return SampleTex2DArray(gTerrainArrays[bucket], gSamplerAnisotropic,
                            float3(uv, float(layer))).rgb;
}
#line 170 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
float4 sampleLandParam(uint slot, float2 uv, float2 gdx, float2 gdy, bool useGrad)
{
    uint bucket = slot >> 16u;
    uint layer = slot & 0xFFFFu;
    if (useGrad) {
        return  gTerrainParamArrays[bucket].SampleGrad(gSamplerAnisotropic, float3(uv, float(layer)), gdx, gdy) ;
#line 177 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    }
    return SampleTex2DArray(gTerrainParamArrays[bucket], gSamplerAnisotropic,
                            float3(uv, float(layer)));
}
#line 211 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
float2 landParamDims(uint bucket)
{
    uint w, h, e;
    gTerrainParamArrays[bucket].GetDimensions(w, h, e) ;
    return max(float2(float(w), float(h)), float2(1.0f, 1.0f));
}





float landHeightLvl(uint slot, float2 uv, float lvl)
{
    uint bucket = slot >> 16u;
    uint layer = slot & 0xFFFFu;
    return  gTerrainParamArrays[bucket].SampleLevel(gSamplerBilinearWrap, float3(uv, float(layer)), lvl) .
#line 227 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
a;
}
#line 245 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
float2 landGradCdblur(uint slot, float2 uv, float2 duvdx, float2 duvdy, float radius)
{
    const float2 size0 = landParamDims(slot >> 16u);
    const float r = max(radius, 0.25f);
    const float fp = max(length(duvdx * size0), length(duvdy * size0));
    const float lvl = max(0.0f, floor(log2(max(fp, 1e-8f))));
    const float blvl = max(lvl, log2(max(2.0f * r, 1.0f)));
    const float2 sizeB = max(floor(size0 * exp2(-blvl)), float2(1.0f, 1.0f));
    const float2 ob = 1.0f / sizeB;
    const float hL = landHeightLvl(slot, uv - float2(ob.x, 0.0f), blvl);
    const float hR = landHeightLvl(slot, uv + float2(ob.x, 0.0f), blvl);
    const float hD = landHeightLvl(slot, uv - float2(0.0f, ob.y), blvl);
    const float hU = landHeightLvl(slot, uv + float2(0.0f, ob.y), blvl);


    return float2(hR - hL, hU - hD) * (sizeB * 0.5f);
}
#line 277 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
float landHeightAO(uint slot, float2 uv, float2 duvdx, float2 duvdy, float aoLvl, float depth)
{
    const float2 size0 = landParamDims(slot >> 16u);
    const float fp = max(length(duvdx * size0), length(duvdy * size0));
    const float lvl = max(0.0f, floor(log2(max(fp, 1e-8f))));
    const float alvl = max(lvl, aoLvl);
    const float hS = landHeightLvl(slot, uv, lvl);
    const float hA = landHeightLvl(slot, uv, alvl);
    return pbrHeightAO(hS, hA, size0, alvl, depth);
}






float landHeightAOx(uint slot, float2 uv, float2 duvdx, float2 duvdy, float aoLvl, float depth)
{
#line 307 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    return landHeightAO(slot, uv, duvdx, duvdy, aoLvl, depth);

}
#line 338 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
float terrainMacroTint(float worldZ, float dzdp, float slopeCos, float4 k)
{
    if (k.x <= 0.0f) { return 1.0f; }
    const float pA = max(k.y, 1.0f);
    const float pB = max(k.z, 1.0f);
    const float lA = 1.0f - smoothstep(0.15f, 0.5f, dzdp / pA);
    const float lB = 1.0f - smoothstep(0.15f, 0.5f, dzdp / pB);

    const float band = 0.5f * (lA * sin(worldZ * (6.28318531f / pA))
                             + lB * sin(worldZ * (6.28318531f / pB) + 2.39996323f));

    const float slope = k.w * (1.0f - saturate(slopeCos));
    return max(0.0f, 1.0f + k.x * (band + slope));
}
#line 368 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
float macroHash(float2 i)
{
    return frac(sin(dot(i, float2(127.1f, 311.7f))) * 43758.5453f);
}
float macroNoise(float2 p)
{
    const float2 i = floor(p);
    const float2 f = p - i;
    const float2 u = f * f * (3.0f - 2.0f * f);
    const float a = macroHash(i);
    const float b = macroHash(i + float2(1.0f, 0.0f));
    const float c = macroHash(i + float2(0.0f, 1.0f));
    const float d = macroHash(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y) * 2.0f - 1.0f;
}


float terrainMacroNoise(float2 worldXY, float dxy, float amp, float period)
{
    if (amp <= 0.0f) { return 0.0f; }
    const float pA = max(period, 1.0f);
    const float pB = pA / 3.7f;
    const float lA = 1.0f - smoothstep(0.15f, 0.5f, dxy / pA);
    const float lB = 1.0f - smoothstep(0.15f, 0.5f, dxy / pB);
    return amp * (0.65f * lA * macroNoise(worldXY / pA)
                + 0.35f * lB * macroNoise(worldXY / pB));
}
#line 413 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
float terrainMacroTex(uint slot, float2 uv, float2 duvdx, float2 duvdy, float amp, float tile, float lvlBelow)
{
    if (amp <= 0.0f) { return 0.0f; }
    const uint bucket = slot >> 16u;
    const uint layer = slot & 0xFFFFu;
    uint w, h, e;
    gTerrainArrays[bucket].GetDimensions(w, h, e) ;
    const float2 dims = max(float2(float(w), float(h)), float2(1.0f, 1.0f));
    const float top = log2(max(max(dims.x, dims.y), 1.0f));
    const float tl = max(tile, 1.0f);

    const float fp = max(length(duvdx / tl * dims), length(duvdy / tl * dims));
    const float need = max(0.0f, log2(max(fp, 1e-8f)));
    const float lvl = clamp(max(top - max(lvlBelow, 0.0f), need), 0.0f, top);
    const float3 c =  gTerrainArrays[bucket].SampleLevel(gSamplerBilinearWrap, float3(uv / tl, float(layer)), lvl) .
#line 428 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
rgb;
    const float3 m =  gTerrainArrays[bucket].SampleLevel(gSamplerBilinearWrap, float3(uv / tl, float(layer)), top) .
#line 430 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
rgb;
    const float3 kLum = float3(0.2126f, 0.7152f, 0.0722f);
    return amp * (dot(c, kLum) / max(dot(m, kLum), 1e-4f) - 1.0f);
}
#line 520 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
[RootSignature( "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)," "DescriptorTable(" "SRV(t0, numDescriptors = unbounded, space = " "3" ", offset = 0)," "CBV(b0, numDescriptors = unbounded, space = " "3" ", offset = 0)," "UAV(u0, numDescriptors = unbounded, space = " "3" ", offset = 0))," "DescriptorTable(" "SRV(t0, numDescriptors = unbounded, space = " "2" ", offset = 0)," "CBV(b0, numDescriptors = unbounded, space = " "2" ", offset = 0)," "UAV(u0, numDescriptors = unbounded, space = " "2" ", offset = 0))," "DescriptorTable(" "SRV(t0, numDescriptors = unbounded, space = " "1" ", offset = 0)," "CBV(b0, numDescriptors = unbounded, space = " "1" ", offset = 0)," "UAV(u0, numDescriptors = unbounded, space = " "1" ", offset = 0))," "DescriptorTable(" "SRV(t0, numDescriptors = unbounded, space = " "0" ", offset = 0, flags = DESCRIPTORS_VOLATILE)," "CBV(b0, numDescriptors = unbounded, space = " "0" ", offset = 0)," "UAV(u0, numDescriptors = unbounded, space = " "0" ", offset = 0))," "DescriptorTable(" "SAMPLER(s0, numDescriptors = unbounded, space = " "0" ", offset = 0))," "StaticSampler(s0, space = 100," "filter = FILTER_MIN_MAG_MIP_POINT," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)," "StaticSampler(s1, space = 100," "filter = FILTER_MIN_MAG_MIP_POINT," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s2, space = 100," "filter = FILTER_MIN_MAG_LINEAR_MIP_POINT," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)," "StaticSampler(s3, space = 100," "filter = FILTER_MIN_MAG_LINEAR_MIP_POINT," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s4, space = 100," "filter = FILTER_MIN_MAG_MIP_LINEAR," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)," "StaticSampler(s5, space = 100," "filter = FILTER_MIN_MAG_MIP_LINEAR," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s6, space = 100," "filter = FILTER_MIN_MAG_MIP_POINT," "addressU = TEXTURE_ADDRESS_MIRROR, addressV = TEXTURE_ADDRESS_MIRROR, addressW = TEXTURE_ADDRESS_MIRROR)," "StaticSampler(s7, space = 100," "filter = FILTER_MIN_MAG_MIP_POINT, borderColor = STATIC_BORDER_COLOR_TRANSPARENT_BLACK," "addressU = TEXTURE_ADDRESS_BORDER, addressV = TEXTURE_ADDRESS_BORDER, addressW = TEXTURE_ADDRESS_BORDER)," "StaticSampler(s8, space = 100," "filter = FILTER_MIN_MAG_MIP_LINEAR," "addressU = TEXTURE_ADDRESS_MIRROR, addressV = TEXTURE_ADDRESS_MIRROR, addressW = TEXTURE_ADDRESS_MIRROR)," "StaticSampler(s9, space = 100," "filter = FILTER_MIN_MAG_MIP_LINEAR, borderColor = STATIC_BORDER_COLOR_TRANSPARENT_BLACK," "addressU = TEXTURE_ADDRESS_BORDER, addressV = TEXTURE_ADDRESS_BORDER, addressW = TEXTURE_ADDRESS_BORDER)," "StaticSampler(s10, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 8," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s11, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 8," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)," "StaticSampler(s12, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 8," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s13, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 8," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s14, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 2," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s15, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 2," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)," "StaticSampler(s16, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 2," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s17, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 2," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_WRAP)" )]



float4 PS_MAIN( VSOutput In ): SV_TARGET

{
    //INIT_MAIN;
#line 544 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    const uint tCut = (uint)(gShadowParams.pbrTerrain.w + 0.5f);
#line 549 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    const int lx = (int)In.Cell.y;
    const int ly = (int)In.Cell.z;
    const uint spanX = In.Cell.w & 0xFFFFu;
    const uint spanY = In.Cell.w >> 16u;



    float2 lat = clamp(In.Lattice, float2(0.0f, 0.0f), float2(float( 64 ), float( 64 )));
    int x0 = (int)floor(lat.x), y0 = (int)floor(lat.y);
    int x1 = min(x0 + 1,  64 ), y1 = min(y0 + 1,  64 );
    float fx = lat.x - float(x0), fy = lat.y - float(y0);
#line 591 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    const bool tcFull = false;
#line 618 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    const float2 sqc = (lat - float2(3.5f, 0.5f)) * 0.25f;
    const float2 sqf = floor(sqc);
    const int2 sq0 = int2((int)sqf.x, (int)sqf.y);
    const float rampW = max(gShadowParams.pbrTerrain.z, 1e-3f);
    const float2 sf = saturate((sqc - sqf - 0.5f) / rampW + 0.5f);







    const int2 sqA = int2((sf.x >= 1.0f) ? sq0.x + 1 : sq0.x, (sf.y >= 1.0f) ? sq0.y + 1 : sq0.y);
    const int2 sqB = int2((sf.x <= 0.0f) ? sq0.x : sq0.x + 1, (sf.y <= 0.0f) ? sq0.y : sq0.y + 1);




    uint i00 =  0xFFFFFFFFu , i10 =  0xFFFFFFFFu , i01 =  0xFFFFFFFFu , i11 =  0xFFFFFFFFu ;
    uint id00 = 0u, id10 = 0u, id01 = 0u, id11 = 0u;
    if (!tcFull)
    {
        i00 = landSquareIndex(lx, ly, spanX, spanY, sqA.x, sqA.y);
        i10 = landSquareIndex(lx, ly, spanX, spanY, sqB.x, sqA.y);
        i01 = landSquareIndex(lx, ly, spanX, spanY, sqA.x, sqB.y);
        i11 = landSquareIndex(lx, ly, spanX, spanY, sqB.x, sqB.y);

        id00 = landTexSlot(i00);
        id10 = landTexSlot(i10);
        id01 = landTexSlot(i01);
        id11 = landTexSlot(i11);
    }


    float2 uv = lat * 0.25f;
#line 669 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    const float2 duvdx = ddx(uv);
    const float2 duvdy = ddy(uv);










    const float3 pbrDPdx = ddx(In.WorldPos);
    const float3 pbrDPdy = ddy(In.WorldPos);




    float3 normal = normalize(In.Normal);








    const uint lodBucket = landTexSlot(i00) >> 16u;
    const float hwLod =  gTerrainArrays[lodBucket].CalculateLevelOfDetail(gSamplerAnisotropic, uv) ;
    float2 lodDims;
    { uint w, h, e;  gTerrainArrays[lodBucket].GetDimensions(w, h, e) ;
      lodDims = max(float2(float(w), float(h)), float2(1.0f, 1.0f)); }
    const float2 lodDx = duvdx * lodDims;
    const float2 lodDy = duvdy * lodDims;
    const float isoLod = max(0.0f, log2(max(max(length(lodDx), length(lodDy)), 1e-8f)));










    const float lodWorld = log2(max(max(length(duvdx), length(duvdy)) * 512.0f, 1e-6f));




    float w00 = (1.0f - sf.x) * (1.0f - sf.y);
    float w10 = sf.x * (1.0f - sf.y);
    float w01 = (1.0f - sf.x) * sf.y;
    float w11 = sf.x * sf.y;









    const uint distinctIds = 1u
        + ((id10 != id00) ? 1u : 0u)
        + ((id01 != id00 && id01 != id10) ? 1u : 0u)
        + ((id11 != id00 && id11 != id10 && id11 != id01) ? 1u : 0u);

    const bool oneSquare = (id00 == id10 && id00 == id01 && id00 == id11);




    const bool gradArm = (gShadowParams.terrainTex.x != 0.0f);
    const float gradK = exp2(max(gShadowParams.terrainTex.y, 0.0f));
    const float2 gdx = duvdx * gradK;
    const float2 gdy = duvdy * gradK;
#line 760 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    const uint capDbgT = (uint)(gFrameData.debugParams.x + 0.5f);
    const bool capT = (capDbgT ==  64u  ||  ((capDbgT) == 65u || (capDbgT) == 66u || (capDbgT) == 67u ) );
#line 768 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    const bool pbrTerrainOn = (gShadowParams.pbrTerrain.x != 0.0f) && !capT;

    uint ps00 = 0u, ps10 = 0u, ps01 = 0u, ps11 = 0u;
    if (pbrTerrainOn && !tcFull) {
        ps00 = landParamSlot(i00); ps10 = landParamSlot(i10);
        ps01 = landParamSlot(i01); ps11 = landParamSlot(i11);
    }



    float2 uvS = uv;
    float paraSh = 1.0f;
    bool paraLive = false;
    bool paraShOn = false;
    float2 paraL = float2(0.0f, 0.0f);
    float paraCalc = 0.0f;
    if (pbrTerrainOn && !tcFull)
    {



        const bool paraArm = (gShadowParams.parallax.y != 0.0f);




        const uint paraSteps = (uint)gShadowParams.parallax2.x;

        paraLive = paraArm && (paraSteps > 0u);
        paraShOn = paraArm && (gShadowParams.parallax2.y != 0.0f);






        float3 T = float3(1.0f, 0.0f, 0.0f), B = float3(0.0f, 1.0f, 0.0f);
        if (paraArm)
        {
            pbrTangentFrame(normal, pbrDPdx, pbrDPdy, duvdx, duvdy, T, B);
            if (paraLive)
            {









                uint pslot = 0u;
                float pwin = -1.0f;
                if (ps00 != 0u && w00 > pwin) { pslot = ps00; pwin = w00; }
                if (ps10 != 0u && w10 > pwin) { pslot = ps10; pwin = w10; }
                if (ps01 != 0u && w01 > pwin) { pslot = ps01; pwin = w01; }
                if (ps11 != 0u && w11 > pwin) { pslot = ps11; pwin = w11; }




                if (pslot != 0u)
                {
                    const float3 vDir = normalize(gFrameData.eyePos.xyz - In.WorldPos);
                    const float3 Vts = parallaxViewTS(vDir, T, B, normal);
                    uvS = parallaxOffsetUVLand(pslot, uv, Vts, duvdx, duvdy,
                                               gShadowParams.parallax.z, gShadowParams.parallax.w,
                                               paraSteps);
                }
            }
        }
#line 856 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
        if ((gShadowParams.parallax3.x != 0.0f) && !oneSquare)
        {
            const float4 hl = parallaxLandHeights(uint4(ps00, ps10, ps01, ps11), uvS, duvdx, duvdy);



            const float4 wN = parallaxHeightBlend4(hl, float4(w00, w10, w01, w11),
                                                   gShadowParams.parallax3.y,
                                                   gShadowParams.parallax3.z,
                                                   gShadowParams.parallax3.x >= 1.5f);
            w00 = wN.x; w10 = wN.y; w01 = wN.z; w11 = wN.w;
        }
        if (paraShOn)
        {





            float mw = 0.0f;
            if (ps00 != 0u) { mw += w00; }
            if (ps10 != 0u) { mw += w10; }
            if (ps01 != 0u) { mw += w01; }
            if (ps11 != 0u) { mw += w11; }
            if (mw > 0.0f)
            {
                const float3 Lts = parallaxViewTS(-gFrameData.sunDir.xyz, T, B, normal);
                paraL = Lts.xy;




                paraCalc = (gShadowParams.parallax2.y < 1.5f) ? 0.0f
                         : (gShadowParams.parallax2.y < 2.5f) ? 1.0f
                         : parallaxSlopeShadowWeight(Lts.xy, duvdx, duvdy, gShadowParams.parallax2.w);
                if (paraCalc < 1.0f)
                paraSh = parallaxSoftShadowLand(uint4(ps00, ps10, ps01, ps11),
                                                float4(w00, w10, w01, w11), 1.0f / mw,
                                                oneSquare, uvS, Lts.xy, duvdx, duvdy,
                                                gShadowParams.parallax2.z,
                                                gShadowParams.parallax2.w);

            }
        }
    }









    const bool gradArmEff = gradArm || paraLive;


    float3 albedo;
    if (tcFull) {
        albedo = float3(0.0f, 0.0f, 0.0f);
    } else if ((tCut & 8u) != 0u) {

        const float2 dims = max(lodDims, float2(1.0f, 1.0f));
        const float lvl = max(0.0f, log2(max(max(length(gdx * dims), length(gdy * dims)), 1e-8f)));
        if (oneSquare || (tCut & 32u) != 0u) {
            albedo =  gTerrainArrays[id00 >> 16u].SampleLevel(gSamplerBilinearWrap, float3(uvS, float(id00 & 0xFFFFu)), lvl) .
#line 922 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
rgb;
        } else {
            albedo =  gTerrainArrays[id00 >> 16u].SampleLevel(gSamplerBilinearWrap, float3(uvS, float(id00 & 0xFFFFu)), lvl) .
#line 925 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
rgb * w00;
            albedo +=  gTerrainArrays[id10 >> 16u].SampleLevel(gSamplerBilinearWrap, float3(uvS, float(id10 & 0xFFFFu)), lvl) .
#line 927 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
rgb * w10;
            albedo +=  gTerrainArrays[id01 >> 16u].SampleLevel(gSamplerBilinearWrap, float3(uvS, float(id01 & 0xFFFFu)), lvl) .
#line 929 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
rgb * w01;
            albedo +=  gTerrainArrays[id11 >> 16u].SampleLevel(gSamplerBilinearWrap, float3(uvS, float(id11 & 0xFFFFu)), lvl) .
#line 931 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
rgb * w11;
        }
    } else if (oneSquare || (tCut & 32u) != 0u) {
        albedo = sampleLand(id00, uvS, gdx, gdy, gradArmEff);
    } else {
        albedo = sampleLand(id00, uvS, gdx, gdy, gradArmEff) * w00;
        albedo += sampleLand(id10, uvS, gdx, gdy, gradArmEff) * w10;
        albedo += sampleLand(id01, uvS, gdx, gdy, gradArmEff) * w01;
        albedo += sampleLand(id11, uvS, gdx, gdy, gradArmEff) * w11;
    }

    if (!tcFull) albedo = physAlbedo(albedo);
#line 959 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    if ((tCut & 64u) == 0u && !tcFull)
    {
        const uint cslot = In.Cell.x;
        float3 c00 = loadVertexColor(cslot, x0, y0);
        float3 c10 = loadVertexColor(cslot, x1, y0);
        float3 c01 = loadVertexColor(cslot, x0, y1);
        float3 c11 = loadVertexColor(cslot, x1, y1);
        albedo *= lerp(lerp(c00, c10, fx), lerp(c01, c11, fx), fy);
    }

    if (capT) {

        if (dot(cross(pbrDPdx, pbrDPdy), normal) *  (-1.0f)  > 0.0f) { RETURN(float4(4.0f, 0.0f, 4.0f, 1.0f)); }
        if ( ((capDbgT) == 65u || (capDbgT) == 66u || (capDbgT) == 67u )  && pgiCapEmisPxD(capDbgT, In.Position.xy)) { RETURN(float4(0.0f, 0.0f, 0.0f, 1.0f)); }
        return (float4(albedo, 1.0f));
    }
#line 988 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    if ((tCut & 4u) == 0u && !tcFull)

    {

        float macro = terrainMacroTint(In.WorldPos.z + gFrameData.lodEye.z,
                                       max(abs(pbrDPdx.z), abs(pbrDPdy.z)),
                                       normal.z, gShadowParams.terrainMacro) - 1.0f;



        macro += terrainMacroNoise(In.WorldPos.xy + gFrameData.lodEye.xy,
                                   max(length(pbrDPdx.xy), length(pbrDPdy.xy)),
                                   gShadowParams.terrainMacro2.x, gShadowParams.terrainMacro2.y);




        if (gShadowParams.terrainMacro2.z > 0.0f)
        {
            uint ms = id00; float mw = w00;
            if (w10 > mw) { ms = id10; mw = w10; }
            if (w01 > mw) { ms = id01; mw = w01; }
            if (w11 > mw) { ms = id11; mw = w11; }
            const float dom = saturate(mw * 2.0f - 1.0f);
            if (dom > 0.0f)
            {
                macro += dom * terrainMacroTex(ms, uvS, duvdx, duvdy,
                                               gShadowParams.terrainMacro2.z,
                                               gShadowParams.terrainMacro2.w,
                                               gShadowParams.terrainMacro3.x);
            }
        }


        albedo *= max(0.0f, 1.0f + macro);
    }
#line 1057 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    const float2 pbrDUVdx = duvdx;
    const float2 pbrDUVdy = duvdy;

    float3 nShade = normal;
    float3 pbrKd = float3(1.0f, 1.0f, 1.0f);
    float3 pbrSpecA = float3(0.0f, 0.0f, 0.0f);
    float3 pbrSpecB = float3(0.0f, 0.0f, 0.0f);
    float4 pbrMat = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float pbrCover = 0.0f;
    float pbrRough = 1.0f, pbrAlpha2 = 1.0f, pbrNoV = 1.0f;



    float pbrSigma = 0.0f;
    float2 pbrEonAB = float2(1.0f, 0.0f);
    float3 pbrDiffMs = float3(0.0f, 0.0f, 0.0f);
    float3 pbrV = float3(0.0f, 0.0f, 1.0f);



    float pbrHeightVis = 1.0f;



    const bool pbrHAO = (gShadowParams.pbrTerrainAO.x != 0.0f);

    const float pbrHAOStr = gShadowParams.pbrTerrainAO.y;
    const float pbrHAOLvl = gShadowParams.pbrTerrainAO.z;
#line 1099 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    const float pbrGradR = gShadowParams.pbrParams.w;

    bool pbrLive = false;
    float2 tDh = float2(0.0f, 0.0f);
    if (pbrTerrainOn)
    {



        pbrLive = ((ps00 | ps10 | ps01 | ps11) != 0u);
        if (pbrLive)
        {
#line 1128 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
            float4 mat = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float matW = 0.0f;
            float2 dh = float2(0.0f, 0.0f);


            if (oneSquare) {
                if (ps00 != 0u) { mat = sampleLandParam(ps00, uvS, gdx, gdy, gradArmEff); matW = 1.0f; }
                if (ps00 != 0u) { dh = landGradCdblur(ps00, uvS, pbrDUVdx, pbrDUVdy, pbrGradR); }
            } else {
                if (ps00 != 0u) { mat += sampleLandParam(ps00, uvS, gdx, gdy, gradArmEff) * w00; matW += w00; }
                if (ps10 != 0u) { mat += sampleLandParam(ps10, uvS, gdx, gdy, gradArmEff) * w10; matW += w10; }
                if (ps01 != 0u) { mat += sampleLandParam(ps01, uvS, gdx, gdy, gradArmEff) * w01; matW += w01; }
                if (ps11 != 0u) { mat += sampleLandParam(ps11, uvS, gdx, gdy, gradArmEff) * w11; matW += w11; }
                if (ps00 != 0u) { dh += landGradCdblur(ps00, uvS, pbrDUVdx, pbrDUVdy, pbrGradR) * w00; }
                if (ps10 != 0u) { dh += landGradCdblur(ps10, uvS, pbrDUVdx, pbrDUVdy, pbrGradR) * w10; }
                if (ps01 != 0u) { dh += landGradCdblur(ps01, uvS, pbrDUVdx, pbrDUVdy, pbrGradR) * w01; }
                if (ps11 != 0u) { dh += landGradCdblur(ps11, uvS, pbrDUVdx, pbrDUVdy, pbrGradR) * w11; }
            }



            if (pbrHAO)
            {
                float vis = 0.0f;
                if (oneSquare) {
                    if (ps00 != 0u) { vis = landHeightAOx(ps00, uvS, pbrDUVdx, pbrDUVdy, pbrHAOLvl, gShadowParams.pbrTerrain.y); }
                } else {
                    if (ps00 != 0u) { vis += landHeightAOx(ps00, uvS, pbrDUVdx, pbrDUVdy, pbrHAOLvl, gShadowParams.pbrTerrain.y) * w00; }
                    if (ps10 != 0u) { vis += landHeightAOx(ps10, uvS, pbrDUVdx, pbrDUVdy, pbrHAOLvl, gShadowParams.pbrTerrain.y) * w10; }
                    if (ps01 != 0u) { vis += landHeightAOx(ps01, uvS, pbrDUVdx, pbrDUVdy, pbrHAOLvl, gShadowParams.pbrTerrain.y) * w01; }
                    if (ps11 != 0u) { vis += landHeightAOx(ps11, uvS, pbrDUVdx, pbrDUVdy, pbrHAOLvl, gShadowParams.pbrTerrain.y) * w11; }
                }


                pbrHeightVis = lerp(1.0f, vis / max(matW, 1e-4f), saturate(pbrHAOStr) * saturate(matW));
            }
            pbrCover = saturate(matW);
            pbrMat = mat / max(matW, 1e-4f);
            tDh = dh;
        }
    }
#line 1196 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    weatherApply(albedo, normal, In.WorldPos, 1.0f);


    const float wPuddle = weatherPuddle(normal, In.WorldPos);
    albedo *= (1.0f - 0.35f * wPuddle);



    float sunVis = ((tCut & 256u) != 0u) ? 1.0f : sunShadowVisibility(In.WorldPos, normal);




    if (paraShOn)
    {
        if (paraCalc > 0.0f)
        {
            paraSh = lerp(paraSh, parallaxSlopeShadow(tDh * (parallaxSlopeGain(paraL, pbrDUVdx, pbrDUVdy, gShadowParams.parallax2.w) / max(pbrCover, 1e-3f)), paraL,
                                                      gShadowParams.parallax2.z, gShadowParams.parallax2.w), paraCalc);
        }
        sunVis *= paraSh;
    }
    if (pbrLive)
    {
        {



            nShade = pbrPerturb((uint)gShadowParams.pbrParams.y, normal, pbrDPdx, pbrDPdy,
                                   pbrDUVdx, pbrDUVdy, tDh, gShadowParams.pbrTerrain.y);
            pbrRough = weatherRoughness(pbrRoughness(pbrMat), normal, In.WorldPos);
            pbrRough = lerp(pbrRough, 0.03f, wPuddle);
            nShade = normalize(lerp(nShade, normal, wPuddle));
            const float r2 = pbrRough * pbrRough;
            pbrAlpha2 = r2 * r2;
            pbrV = normalize(gFrameData.eyePos.xyz - In.WorldPos);
            pbrNoV = saturate(dot(nShade, pbrV)) + 1e-5f;





            pbrSigma = saturate(gShadowParams.pbrShade.x * pbrRough) * pbrCover;
            pbrEonAB = eonAB(pbrSigma);
            pbrKd = float3(1.0f, 1.0f, 1.0f) - pbrMetalness(pbrMat) * pbrCover;
        }
    }






    if (gShadowParams.pbrShade.z > 0.0f)
    {
        const float3 dNx = ddx(nShade), dNy = ddy(nShade);
        if (pbrLive)
        {
            pbrAlpha2 = pbrSpecAAAlpha2(pbrAlpha2, dNx, dNy,
                                        gShadowParams.pbrShade.z, gShadowParams.pbrShade2.y);
            pbrRough = sqrt(sqrt(pbrAlpha2));
        }
    }

    if (pbrLive && gShadowParams.pbrStatics.w > 0.0f)
    {
        pbrRough = gShadowParams.pbrStatics.w;
        pbrAlpha2 = pbrRough * pbrRough * pbrRough * pbrRough;
    }
#line 1299 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    bool inReflect = (gFrameData.gReflWaterClip.z != 0.0f);
    uint aoFlags = (uint)(gFrameData.debugParams.w + 0.5f);






    uint dbgMode = (uint)(gFrameData.debugParams.x + 0.5f);
    bool aoUsed = ((aoFlags & 3u) != 0u) || dbgMode == 3u || dbgMode == 4u;
    int2 srcPx = int2(In.Position.xy);
    if (!inReflect && (aoUsed ||  ((( uint2(gShadowParams.slotBits.x, gShadowParams.slotBitsHi.x) ).x | ( uint2(gShadowParams.slotBits.x, gShadowParams.slotBitsHi.x) ).y) != 0u) )) {
        srcPx = shadowMaskPixel(In.Position);
    }
    float4 aoSample = inReflect ? float4(0.0f, 0.0f, 0.0f, 1.0f)
                                 : LoadTex2D(gAO, NO_SAMPLER, srcPx, 0);









    const float skyAOpx = skyAOTermPxOrArms(normal, In.WorldPos, In.Position.xy);





    float3 envPair;
    float3 amb = skyAmbientPair(normal, reflect(-pbrV, nShade), pbrRough, pbrLive, skyAOpx, In.WorldPos, envPair);
    {
        const float3 toLod = gFrameData.lodSunAmb.rgb / max(gFrameData.ambCol.rgb, f3(1.0e-4f));
        amb = ((tCut & 1u) != 0u) ? gFrameData.lodSunAmb.rgb : amb * toLod;
        envPair *= toLod;
    }
#line 1356 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    float4 svLv = f4(0.0f);
    float3 svLp = f3(0.0f);
    float3 svDir = f3(0.0f);
    bool svLvHit = false;






    const bool svNear = (aoFlags & ( 256u  |  4096u )) == ( 256u  |  4096u ) && !inReflect;
    const bool svOn = (aoFlags &  256u ) != 0u && !inReflect;
#line 1372 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    if (svOn)
    {
        float svRough;
        if (specVisLocal(srcPx, svLv, svDir, svRough))
        {
            svLvHit = true;
            svLp = gFrameData.lodSunAmb.rgb * skyAmbSpecPx(svDir, svRough, In.WorldPos, In.Position.xy);
            svLv.rgb = specVisClampSum(svLv, svLp);
            amb = max(amb + svLv.rgb - svLv.a * (((aoFlags &  262144u ) != 0u) ? min(svLp, amb) : svLp), f3(0.0f));
        }
    }
    if ((aoFlags & 1u) != 0u && !svNear) { amb *= aoAmbientTerm(aoSample.a, albedo, aoFlags); }







    amb *= pbrHeightVis;



    float3 tSunW = float3(1.0f, 1.0f, 1.0f), tAmbW = float3(1.0f, 1.0f, 1.0f);
    if ((tCut & 128u) == 0u) { waterLightTransmit(In.WorldPos, tSunW, tAmbW); }
    const float3 svViewAmb = amb * tAmbW;






    bool causProj = ((tCut & 128u) == 0u) && causticProjectorActive(In.WorldPos);





    float sunNdl = saturate(dot(-gFrameData.sunDir.xyz, nShade));



    if (pbrLive) { sunNdl *= saturate(8.0f * dot(normal, -gFrameData.sunDir.xyz) + 1.0f); }



    float3 sunDiff = gFrameData.sunCol.rgb * sunNdl * sunVis;





    if (pbrSigma > 0.0f)
    {
        const float nlb = saturate(dot(-gFrameData.sunDir.xyz, nShade));
        pbrDiffMs += (sunDiff * tSunW) * eonMsWeight(nlb);
        sunDiff *= eonSingle(pbrEonAB, nlb, pbrNoV, dot(-gFrameData.sunDir.xyz, pbrV), nlb);
    }
    float3 result = albedo
                  * (sunDiff
                        * tSunW
                     + amb * tAmbW);
#line 1451 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    float3 litTerm = sunDiff * tSunW + amb * tAmbW;
    if (pbrLive)
    {
        const float2 st = pbrSpecTerms(nShade, -gFrameData.sunDir.xyz, pbrV, sunNdl, pbrNoV, pbrAlpha2);
        const float3 w = gFrameData.sunCol.rgb * (sunNdl * sunVis) * tSunW;
        pbrSpecA += clampSceneTerm(w * st.x);
        pbrSpecB += clampSceneTerm(w * st.y);
    }
#line 1481 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    float3 pointDiffuse = float3(0.0f, 0.0f, 0.0f);






    int2 maskPx = srcPx;
    if ((tCut & 2u) != 0u)
    {

    }



    else if (length(In.WorldPos) < gFrameData.lodParams.x)

    {


        uint nL = (uint)gLightsNear.lightParams.x;
        float reachK = gLightsNear.lightParams.y;
        int tilesX = (int)gLightsNear.froxelDimsNear.x;



        bool clustered = (tilesX > 0) && !inReflect;
        const bool mirGrid = inReflect && abs(gFrameData.gReflWaterClip.z) > 0.5f && gLightsNear.froxelZNear.z > 0.0f;
        if (mirGrid) { tilesX = (int)gLightsNear.froxelZNear.z; clustered = true; }
        uint base = 0u;
        if (clustered)
        {
            int tilesY = mirGrid ? tilesX : (int)gLightsNear.froxelDimsNear.y;
            int NZ = (int)gLightsNear.froxelDimsNear.z;
            float tile = mirGrid ? gLightsNear.froxelZNear.w : gLightsNear.froxelDimsNear.w;
            int tx = clamp((int)(In.Position.x / tile), 0, tilesX - 1);
            int ty = clamp((int)(In.Position.y / tile), 0, tilesY - 1);
            float dd = length(In.WorldPos);
            int zs = clamp((int)((log(max(dd, 1.0f)) - gLightsNear.froxelZNear.x) * gLightsNear.froxelZNear.y * (float)NZ), 0, NZ - 1);
            base = (((uint)ty * (uint)tilesX + (uint)tx) * (uint)NZ + (uint)zs) *  ( 512 / 32u) ;
        }
        for (uint wi = 0u; wi < min( ( 512 / 32u) , (nL + 31u) >> 5u); ++wi)
        {
            uint bits;
            if (clustered) {
                bits = gFroxelMaskNear[base + wi];
            } else {
                uint lo = wi * 32u;
                uint cnt = (lo >= nL) ? 0u : min(32u, nL - lo);
                bits = (cnt >= 32u) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
            }
            while (bits != 0u)
            {
                uint i = wi * 32u + firstbitlow(bits);
                bits = bits & (bits - 1u);
                if (i >= nL) { continue; }
                float4 posR = gLightsNear.lights[i * 3u + 0u];
                float3 lcol = gLightsNear.lights[i * 3u + 1u].rgb;
                float4 fo = gLightsNear.lights[i * 3u + 2u];
                float reach = posR.w * reachK;
                float3 toL = posR.xyz - In.WorldPos;
                float d2 = dot(toL, toL);
                if (d2 >= reach * reach) { continue; }
                float invD = rsqrt(max(d2, 1e-8f));
                float d = d2 * invD;
                float att = 1.0f / max(fo.z * d2 + fo.y * d + fo.x, 1e-4f);
                att *= 1.0f - smoothstep( 0.75f  * reach, reach, d);






                uint slotP1 = (uint)fo.w;


                const bool capSlot = gFrameData.alphaShadowParams.y > 0.5f;
                const bool useSlot = slotP1 != 0u && (!inReflect || capSlot) && gLightsNear.lightParams.z < 0.5f;
                if (!useSlot) { att *= fixtureGoboNear(gLightsNear.goboNear[i >> 1u], i, toL); }
                if (useSlot && capSlot)
                {
                    att *= goboSlotFade(fpShadowVisibility(In.WorldPos, normalize(normal), slotP1 - 1u),
                                        gLightsNear.goboNear[i >> 1u], i, toL, In.WorldPos, gLightsNear.lightParams.w);
                }
                else if (useSlot)
                {


                    uint nib = shadowMaskNib(maskPx, slotP1 - 1u);
                    att *= goboSlotFade(float(nib) * (1.0f / 15.0f), gLightsNear.goboNear[i >> 1u], i, toL, In.WorldPos,
                                        gLightsNear.lightParams.w);
                }
                float lambert = saturate(dot(nShade, toL) * invD);
                if (pbrLive) { lambert *= saturate(8.0f * dot(normal, toL) * invD + 1.0f); }



                float3 lightAdd = lambert * att * lcol;
                if (causProj) { lightAdd *= causticProjector(In.WorldPos, posR.xyz); }



                if (pbrSigma > 0.0f)
                {
                    const float3 Ld = toL * invD;
                    const float nlb = saturate(dot(nShade, Ld));
                    pbrDiffMs += lightAdd * eonMsWeight(nlb);
                    lightAdd *= eonSingle(pbrEonAB, nlb, pbrNoV, dot(Ld, pbrV), nlb);
                }
                pointDiffuse += lightAdd;



                if (pbrLive)
                {
                    const float2 st = pbrSpecTerms(nShade, toL * invD, pbrV, lambert, pbrNoV, pbrAlpha2);
                    const float3 w = lcol * (att * lambert);
                    pbrSpecA += w * st.x;
                    pbrSpecB += w * st.y;
                }
            }
        }
    }
    else
    {


        uint nL = (uint)gLights.lightParams.x;
        float reachK = gLights.lightParams.y;
        int tilesX = (int)gFrameData.froxelDims.x;
        bool clustered = (tilesX > 0);
        uint base = 0u;
        if (clustered)
        {
            int tilesY = (int)gFrameData.froxelDims.y;
            int NZ = (int)gFrameData.froxelDims.z;
            float tile = gFrameData.froxelDims.w;
            int tx = clamp((int)(In.Position.x / tile), 0, tilesX - 1);
            int ty = clamp((int)(In.Position.y / tile), 0, tilesY - 1);
            float dd = length(In.WorldPos);
            int zs = clamp((int)((log(max(dd, 1.0f)) - gFrameData.froxelZ.x) * gFrameData.froxelZ.y * (float)NZ), 0, NZ - 1);
            base = (((uint)ty * (uint)tilesX + (uint)tx) * (uint)NZ + (uint)zs) *  ( 512 / 32u) ;
        }
        for (uint wi = 0u; wi < min( ( 512 / 32u) , (nL + 31u) >> 5u); ++wi)
        {
            uint bits;
            if (clustered) {
                bits = gFroxelMask[base + wi];
            } else {
                uint lo = wi * 32u;
                uint cnt = (lo >= nL) ? 0u : min(32u, nL - lo);
                bits = (cnt >= 32u) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
            }
            while (bits != 0u)
            {
                uint i = wi * 32u + firstbitlow(bits);
                bits = bits & (bits - 1u);
                if (i >= nL) { continue; }
                float4 posR = gLights.lights[i * 3u + 0u];
                float4 lc4 = gLights.lights[i * 3u + 1u];
                float3 lcol = lc4.rgb;
                float4 fo = gLights.lights[i * 3u + 2u];
                float reach = posR.w * reachK;
                float3 toL = posR.xyz - In.WorldPos;
                float d2 = dot(toL, toL);
                if (d2 >= reach * reach) { continue; }
                float invD = rsqrt(max(d2, 1e-8f));
                float d = d2 * invD;
                float att = 1.0f / max(fo.z * d2 + fo.y * d + fo.x, 1e-4f);
                att *= 1.0f - smoothstep( 0.75f  * reach, reach, d);

                att *= fixtureGoboVis(toL, fo.w, lc4.w);
                float lambert = saturate(dot(nShade, toL) * invD);
                if (pbrLive) { lambert *= saturate(8.0f * dot(normal, toL) * invD + 1.0f); }



                float3 lightAdd = lambert * att * lcol;
                if (causProj) { lightAdd *= causticProjector(In.WorldPos, posR.xyz); }



                if (pbrSigma > 0.0f)
                {
                    const float3 Ld = toL * invD;
                    const float nlb = saturate(dot(nShade, Ld));
                    pbrDiffMs += lightAdd * eonMsWeight(nlb);
                    lightAdd *= eonSingle(pbrEonAB, nlb, pbrNoV, dot(Ld, pbrV), nlb);
                }
                pointDiffuse += lightAdd;
                if (pbrLive)
                {
                    const float2 st = pbrSpecTerms(nShade, toL * invD, pbrV, lambert, pbrNoV, pbrAlpha2);
                    const float3 w = lcol * (att * lambert);
                    pbrSpecA += w * st.x;
                    pbrSpecB += w * st.y;
                }
            }
        }
    }
    result += albedo * pointDiffuse;
    litTerm += pointDiffuse;
    const float3 svViewDirect = litTerm - amb * tAmbW;
    float3 svViewEnv = f3(0.0f);






    if (pbrSigma > 0.0f && gShadowParams.pbrShade.y > 0.0f)
    {
        const float eAvg = eonEavg(pbrEonAB, pbrSigma);
        result += pbrDiffMs * eonMsAlbedo(albedo, eAvg)
                            * (eonMsScale(pbrEonAB, pbrSigma, pbrNoV) * gShadowParams.pbrShade.y);
    }

    float3 dbgSpec = float3(0.0f, 0.0f, 0.0f);
    if (pbrLive)
    {



        const float3 f0 = waterImmersedF0(pbrF0(pbrMat, albedo, gShadowParams.pbrShade2.x), In.WorldPos);







        const float3 pbrKdE = (gShadowParams.pbrShade2.z > 0.0f)
            ? pbrKd * lerp(float3(1.0f, 1.0f, 1.0f),
                           pbrKdEnergy(f0, pbrNoV, pbrRough, gShadowParams.pbrShade2.z), pbrCover)
            : pbrKd;
        result *= pbrKdE;
        litTerm *= pbrKdE;



        const float3 R = reflect(-pbrV, nShade);



        float3 env = envPair * tAmbW;
#line 1733 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
        if (svOn)
        {
            if (svLvHit) { env = specVisRough(env, svLv, svLp, svDir, nShade, R, pbrRough, tAmbW); }
            env = specVisApply(env, specVisHitCone(srcPx, pbrRough, In.WorldPos, R,
                                                   min(length(pbrDPdx), length(pbrDPdy))), pbrRough, tAmbW);
        }
        float envOcc = 1.0f;
        if ((aoFlags & 64u) != 0u && !svNear)
        {
            envOcc = aoSpecOcc(aoSample, nShade, R, pbrRough);
        }
        else if ((aoFlags & 1u) != 0u && !svNear) { envOcc = aoSample.a; }
        env *= envOcc;
        env *= pbrHeightVis;
        svViewEnv = env;


        const float3 specAdd = ((f0 * pbrSpecA + pbrSpecB)
                               + env * pbrEnvBRDF(f0, pbrNoV, pbrRough)) * pbrCover;
        result += specAdd;
        dbgSpec += specAdd;



        if (gShadowParams.pbrShade.w > 0.0f)
        {
            const float3 comp = pbrSpecMulti(f0, pbrEnvAB(pbrNoV, pbrRough), gShadowParams.pbrShade.w)
                              - float3(1.0f, 1.0f, 1.0f);
            const float3 msAdd = ((f0 * pbrSpecA + pbrSpecB)
                                  + env * pbrEnvBRDF(f0, pbrNoV, pbrRough)) * (pbrCover * comp);
            result += msAdd;
            dbgSpec += msAdd;
        }
    }

    result = tonemapInPass(result);
    if ((tCut & 16u) == 0u) { result = applyFog(result, In.WorldPos, In.Position.xy); }




    const uint dbg = pgiOracleAsView((uint)(gFrameData.debugParams.x + 0.5f));


    {
        const uint svView = specVisView(aoFlags);
        if (svView ==  1u ) { RETURN(float4(svViewAmb, 1.0f)); }
        if (svView ==  2u ) { RETURN(float4(svViewEnv, 1.0f)); }
        if (svView ==  3u ) { RETURN(float4(svViewDirect, 1.0f)); }
    }





    if (dbg == 3u || dbg == 4u) {





        if (dbg == 4u) { RETURN(float4(aoSample.rgb * 0.5f + 0.5f, 1.0f)); }



        return (float4(aoAmbientTerm(aoSample.a, albedo, aoFlags), 1.0f));
    }
#line 1815 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
    if (dbg == 5u) { RETURN(float4(albedo, 1.0f)); }
    if (dbg == 6u) { RETURN(float4(litTerm, 1.0f)); }
    if (dbg == 7u) { RETURN(float4(amb * tAmbW, 1.0f)); }
    if (dbg ==  71u ) { RETURN(float4(dbgSpec, 1.0f)); }
    if (dbg == 1u || dbg == 2u) {
        float dist = length(In.WorldPos - gFrameData.eyePos.xyz);
        float g = dist * (1.0f / 8192.0f);
        return (float4(g, g, g, 1.0f));
    }
    if (dbg == 19u) {
#line 1836 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
        const float3 gNone = float3(0.10f, 0.10f, 0.11f);
        const float3 gPbr = float3(0.06f, 1.00f, 0.18f);
        float3 srcCol = lerp(gNone, gPbr, saturate(pbrCover));


        const float3 vDir = normalize(gFrameData.eyePos.xyz - In.WorldPos);
        return (float4(srcCol * (0.55f + 0.45f * saturate(dot(normal, vDir))), 1.0f));
    }
    if (dbg == 21u) {




        return (float4(pbrHeightVis, pbrHeightVis, pbrHeightVis, 1.0f));
    }
    if (dbg == 29u) {
        const float skyV = skyAOTermPx(normal, In.WorldPos, In.Position.xy);
        return (float4(skyV, skyV, skyV, 1.0f));
    }
    if (dbg == 30u) {


        const int2 ti = int2(floor((In.Position.xy - 0.5f) * 0.5f));
        const float4 svs = LoadTex2D(gSkyVisScreen, NO_SAMPLER, ti, 0);
        const float myD = length(In.WorldPos);
        const float tol = myD * gShadowParams.skyVis.y + gShadowParams.skyVis.z;
        return (float4(svs.x, svs.z, (abs(svs.y - myD) <= tol) ? 1.0f : 0.0f, 1.0f));
    }
    if (dbg == 24u) {
#line 1884 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
        const float mj = max(length(lodDx), length(lodDy));
        const float mn = max(min(length(lodDx), length(lodDy)), 1e-6f);
        const float ratio = mj / mn;
        float3 cc = float3(0.20f, 0.85f, 0.25f);
        if (ratio > 24.0f) { cc = float3(1.00f, 1.00f, 1.00f); }
        else if (ratio > 12.0f) { cc = float3(1.00f, 0.12f, 0.10f); }
        else if (ratio > 6.0f) { cc = float3(0.95f, 0.55f, 0.10f); }
        else if (ratio > 3.0f) { cc = float3(0.85f, 0.90f, 0.15f); }
        return (float4(cc, 1.0f));
    }
    if (dbg == 23u) {
#line 1908 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
        const float sz = lodDims.x;
        float3 cc = float3(0.20f, 0.85f, 0.25f);
        if (sz <= 128.0f) { cc = float3(1.00f, 0.12f, 0.10f); }
        else if (sz <= 256.0f) { cc = float3(0.95f, 0.55f, 0.10f); }
        else if (sz <= 512.0f) { cc = float3(0.85f, 0.90f, 0.15f); }
        else if (sz >= 2048.0f) { cc = float3(0.25f, 0.45f, 0.95f); }

        const float3 vD = normalize(gFrameData.eyePos.xyz - In.WorldPos);
        return (float4(cc * (0.55f + 0.45f * saturate(dot(normal, vD))), 1.0f));
    }
    if (dbg == 22u) {
#line 1946 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
        const float lvl = max(lodWorld, 0.0f);
        const float fi = floor(lvl);
        const float ff = lvl - fi;
        const uint li = (uint)fi;
        float3 band = float3(0.85f, 0.15f, 0.12f);
        if (li == 1u) { band = float3(0.95f, 0.55f, 0.10f); }
        else if (li == 2u) { band = float3(0.85f, 0.90f, 0.15f); }
        else if (li == 3u) { band = float3(0.20f, 0.85f, 0.25f); }
        else if (li == 4u) { band = float3(0.15f, 0.80f, 0.80f); }
        else if (li == 5u) { band = float3(0.25f, 0.45f, 0.95f); }
        else if (li == 6u) { band = float3(0.55f, 0.30f, 0.90f); }
        else if (li >= 7u) { band = float3(0.80f, 0.80f, 0.85f); }
        float3 cc = band * (0.35f + 0.65f * ff);

        if ((isoLod - hwLod) > 1.0f) { cc = lerp(cc, float3(1.0f, 0.1f, 1.0f), 0.35f); }
        return (float4(cc, 1.0f));
    }
    if (dbg == 25u) {










        return (float4(parallaxDeltaView(uvS, uv, gShadowParams.parallax.z), 1.0f));
    }
    if (dbg == 26u) {
#line 1990 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
        float3 cc = float3(0.90f, 0.20f, 0.18f); float best = w00;
        if (w10 > best) { cc = float3(0.20f, 0.85f, 0.25f); best = w10; }
        if (w01 > best) { cc = float3(0.25f, 0.45f, 0.95f); best = w01; }
        if (w11 > best) { cc = float3(0.95f, 0.70f, 0.12f); best = w11; }


        if (oneSquare) { cc = float3(0.42f, 0.44f, 0.40f); }
        return (float4(cc * (0.35f + 0.65f * saturate(best)), 1.0f));
    }
    if (dbg == 20u) {
#line 2011 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terrain.frag.fsl"
        float3 cc = float3(0.42f, 0.44f, 0.40f);
        if (distinctIds == 2u) { cc = float3(0.20f, 0.45f, 0.95f); }
        else if (distinctIds == 3u) { cc = float3(1.00f, 0.66f, 0.10f); }
        else if (distinctIds >= 4u) { cc = float3(1.00f, 0.12f, 0.10f); }
        return (float4(cc, 1.0f));
    }

    return (float4(result, 1.0f));

}
#line 507 "FSL/shaders.list"
