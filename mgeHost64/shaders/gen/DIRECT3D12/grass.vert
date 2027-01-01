//--------------------------------------
// Generated from Forge Shading Language
//--------------------------------------

#define DIRECT3D12
#define DIRECT3D12
#define STAGE_VERT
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
#line 709 "FSL/shaders.list"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
#line 38 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
#line 20 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
#line 33 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
STRUCT(ShadowMaskParams)
{
    float4x4 invViewProj;






    float4 screenParams;
    float4 maskParams;
    float4 slotPosRad[ 32 ];
    float4 slotTile[ 32 ];





    float4 biasParams;



    uint4 slotBits;
#line 67 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 slotFlick[ 32 ];










    float4x4 sunViewProj[ 2 ];
#line 92 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 sunParams;




    float4 sunCascadeTexel;
#line 113 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 sunPcf0;







    float4 sunPcf1;







    float4 volFog0;






    float4 volFog1;




    float4 volFog2;






    float4 volFog3;
#line 171 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 volFog4;







    float4 screenAlloc;
#line 191 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 shAr;
    float4 shAg;
    float4 shAb;
#line 206 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 skyParams;










    float4 skyAOMap;
#line 239 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 sunOcc;
#line 255 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 skyAO2;
#line 304 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 toneParams;
#line 318 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterFogCol;
#line 337 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterFogPlane;
#line 354 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterFogLight;
#line 371 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterFogExt;








    float4 waterFogScatter;

    float4 waterFogPhase;









    float4 waterFogPhase2;





    float4 waterFogKd;
#line 435 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 calParams;
#line 454 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 agxCurve;
    float4 agxCurveScale;
    float4 agxLookParams;








    float4 waterFogSun;
#line 481 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterDistort;
#line 495 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCaustic;
#line 534 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCaustic2;
#line 551 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCausticRip;
    float4 waterCausticWake;
#line 572 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCausticDyn;
#line 594 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCaustic3;
#line 609 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCut;
#line 640 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 waterCausticProj;
#line 658 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams;
#line 674 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams2;
#line 687 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams3;
#line 702 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams4;
#line 718 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams5;










    float4 grassParams6;










    float4 grassParams7;
#line 755 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 grassParams8;
#line 776 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 maskProf;
#line 794 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 aoBounce;
#line 806 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrParams;
#line 834 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrTerrain;
#line 846 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrTerrainAO;
#line 863 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrStatics;
#line 876 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 terrainTex;
#line 900 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 parallax;
#line 914 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 parallax2;
#line 931 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 parallax3;
#line 948 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 terrainDisp;
#line 961 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 terrainDisp2;





    float4 terrainDisp3;
#line 990 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 terrainMacro;
#line 1002 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 terrainMacro2;








    float4 terrainMacro3;
#line 1031 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrShade;
#line 1044 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
    float4 pbrShade2;
#line 1059 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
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








    float4x4 giSunVP[3];
    float4 giSunInfo[3];
    float4 giSunMore;



    float4 ownLean;




    uint4 laneCell[ 136  / 2];
#line 1307
};
#line 1335 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/frozen.h.fsl"
#line 1336 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/shadowparams.h.fsl"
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

        Tex2DArray(float) gSunFarDepth :  register(t11,space1);





        Buffer(uint) gFroxelMask :  register(t12,space1);







        Buffer(uint) gFroxelMaskNear :  register(t13,space1);






        Buffer(float4) gUVAnim :  register(t14,space1);








        CBUFFER(ShadowMaskParams) gShadowParams :  register(b15,space1);








        Buffer(uint4) gAlphaStages :  register(t16,space1);









        Buffer(uint) gTerrainHeights :  register(t17,space1);
        Buffer(uint) gTerrainColor :  register(t18,space1);









        Buffer(uint) gTerrainTex :  register(t19,space1);
        Buffer(uint) gTerrainCellGrid :  register(t20,space1);





        Tex2DArray(float4) gTerrainArrays[ 32 ] :  register(t21,space1);










        Tex2D(float) gSkyHeight :  register(t53,space1);







        Tex2D(float) gSunOcc :  register(t54,space1);
#line 429 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gSkyColor :  register(t55,space1);
#line 442 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gReflectMips :  register(t56,space1);
#line 465 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2DArray(float) gWaterSlopeVar :  register(t57,space1);
#line 482 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float) gReflectDepth :  register(t58,space1);









        Tex2D(float4) gRippleField :  register(t59,space1);






        Tex2D(float4) gWakeField :  register(t60,space1);
#line 522 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gPortalGate :  register(t61,space1);
#line 543 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2DArray(float) gCausticField :  register(t62,space1);
#line 557 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gGrassCrush :  register(t63,space1);
#line 570 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gAtmosSkyView :  register(t64,space1);





        Tex2D(float4) gAtmosTransmittance :  register(t65,space1);






        CBUFFER(AtmosphereParams) gAtmosParams :  register(b66,space1);
#line 602 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float2) gMotionVectors :  register(t67,space1);





        Tex2D(float) gReactiveMask :  register(t68,space1);








        Tex2D(float4) gAtmosSkyViewClear :  register(t69,space1);
#line 644 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Buffer(uint) gTerrainParamTex :  register(t70,space1);
        Tex2DArray(float4) gTerrainParamArrays[ 32 ] :  register(t71,space1);
#line 674 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Buffer(uint) gStaticsParamSlot :  register(t103,space1);
        Tex2DArray(float4) gStaticsParamArrays[ 48 ] :  register(t104,space1);





        Tex2DArray(float) gGoboArray :  register(t152,space1);






        Tex2D(float4) gSkyVisScreen :  register(t153,space1);
#line 701 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Depth2D(float) gSceneDepthMS :  register(t154,space1);





        Tex2D(float4) gGiField :  register(t155,space1);



        Tex2D(float4) gWaterBodies :  register(t156,space1);

        Tex2D(float4) gWaterFlow :  register(t157,space1);




        Tex2D(float4) gSwField :  register(t158,space1);




        Tex2D(float) gSkyHeightLow :  register(t159,space1);




        Tex2DArray(float4) gPgiSH :  register(t160,space1);



        Tex2D(uint4) gPgiGBufView :  register(t161,space1);


        Tex2D(float4) gPgiPeekView :  register(t162,space1);



        Tex2DArray(float4) gPgiVol :  register(t163,space1);

        Tex2D(float4) gPgiLitView :  register(t164,space1);





        Tex2D(float2) gEnvBRDF :  register(t165,space1);





        TexCube(float4) gPgiWorldCube :  register(t166,space1);




        TexCubeArray(float4) gPgiNearCubes :  register(t167,space1);



        TexCubeArray(float4) gPgiNearLay :  register(t168,space1);
        TexCubeArray(float) gPgiNearLayD :  register(t169,space1);




        Tex2D(float4) gSkyVisEye :  register(t170,space1);





        Tex2D(float4) gAtmosAerial :  register(t171,space1);





        Tex2D(float4) gSpecVis :  register(t172,space1);



        Tex2D(float4) gLocalVis :  register(t173,space1);


        Tex2D(float4) gLocalDir :  register(t174,space1);



        Tex2D(float2) gSpecVisUv :  register(t175,space1);
        Tex2D(float4) gSpecVisColorPyr :  register(t176,space1);




        Tex2D(float2) gPgiVisAtlas :  register(t177,space1);
        Tex2DArray(uint4) gPgiVisList :  register(t178,space1);
        Buffer(float4) gPgiVisProbes :  register(t179,space1);

        Tex2DArray(float) gPgiVisR :  register(t180,space1);


        Buffer(uint) gPgiGridMap :  register(t181,space1);



        Buffer(uint) gPgiSideCell :  register(t182,space1);



        Buffer(float4) gPgiDdgiProbeV :  register(t183,space1);
        Tex2D(float4) gPgiDdgiIrrV :  register(t184,space1);
        Tex2D(float2) gPgiDdgiDistV :  register(t185,space1);



        Tex2DArray(uint) gPgiWallV :  register(t186,space1);

        Tex2DArray(uint) gPgiWallDistV :  register(t187,space1);

        Tex2DArray(float4) gPgiFlowV :  register(t188,space1);



        Tex2D(uint4) gPgiSideRes0 :  register(t189,space1);
        Tex2D(uint4) gPgiSideRes1 :  register(t190,space1);
        Tex2D(float4) gPgiSideResM :  register(t191,space1);
        Tex2D(uint4) gPgiSideRes2 :  register(t192,space1);
        Tex2D(uint4) gPgiSideRes3 :  register(t193,space1);










        Tex2D(float4) gAddGroup :  register(t194,space1);




        Tex2D(float4) gSeaSkyRefl :  register(t195,space1);
        Tex2D(float4) gSeaSkyCol :  register(t196,space1);
        Tex2D(float4) gSeaSkyAir :  register(t197,space1);








        Tex2DArray(float4) gTCacheA[3] :  register(t198,space1);
        Tex2DArray(float4) gTCacheB[3] :  register(t201,space1);
        Tex2DArray(float4) gTCacheC[3] :  register(t204,space1);
        Buffer(uint) gTCacheGrid :  register(t207,space1);




        Tex2D(float4) gSkyStreak :  register(t208,space1);



        Tex2D(float4) gAirSkyTab :  register(t209,space1);


        Tex2D(float) gRainMap :  register(t210,space1);




        CBUFFER(LightData) gLights :  register(b0,space3);










        CBUFFER(LightData) gLightsNear :  register(b1,space3);
#line 903 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        Tex2D(float4) gTextures[ 4064 ] :  register(t0,space0);



        Tex2DArray(float4) gStaticsArrays[ 128 ] :  register(t4064,space0);



        Tex2DArray(float4) gFlipArrays[ 16 ] :  register(t4192,space0);


        Buffer(uint) gReflMaskPrefix :  register(t4208,space0);



        RWBuffer(uint) gMipFeedback :  register(u4209,space0);
        CBUFFER(BatchData) gBatch :  register(b0,space2);
#line 934 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/opaque.srt.h"
        CBUFFER(SkyViewData) gSkyView :  register(b1,space2);
#line 39 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
#line 78 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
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
#line 79 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/fog.h.fsl"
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
#line 40 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terraindisp.h.fsl"
#line 18 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terraindisp.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/paramslot.h.fsl"
#line 19 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terraindisp.h.fsl"
#line 33 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terraindisp.h.fsl"
uint terrainCellAt(int lx, int ly, uint spanX, uint spanY)
{
    if (lx < 0 || ly < 0 || lx >= (int)spanX || ly >= (int)spanY) { return 0u; }
    return gTerrainCellGrid[(uint)ly * spanX + (uint)lx];
}







int squareXVS(int x) { return (int)floor((float(x) - 2.0f) * 0.25f); }
int squareYVS(int y) { return (int)ceil ((float(y) - 2.0f) * 0.25f); }
uint landSquareIndexVS(int lx, int ly, uint spanX, uint spanY, int tx, int ty)
{
    if (tx < 0) { --lx; tx += 16; } else if (tx > 15) { ++lx; tx -= 16; }
    if (ty < 0) { --ly; ty += 16; } else if (ty > 15) { ++ly; ty -= 16; }
    uint cell = terrainCellAt(lx, ly, spanX, spanY);
    if (cell == 0u) { return  0xFFFFFFFFu ; }
    return (cell - 1u) *  256u  + (uint)(ty * 16 + tx);
}
#line 82 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terraindisp.h.fsl"
float terrainDispZ(uint slot, float2 uv, float lvl, float scale, float gamma, float pivot)
{
    const uint bucket = slot >> 16u;
    const uint layer = slot &  0x7FFFu ;
    uint bw = 0u, bh = 0u, bn = 0u;
    gTerrainParamArrays[bucket].GetDimensions(bw, bh, bn);
    const float capLvl = max(log2(float(max(bw, 1u))) - 10.0f, 0.0f);
    const float h =  gTerrainParamArrays[bucket].SampleLevel(gSamplerBilinearWrap, float3(uv, float(layer)), max(lvl + capLvl, 0.0f)) .
#line 90 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terraindisp.h.fsl"
a;
    const float depth01 = saturate(1.0f - h);
    const float mag = min(1.0f, pow(depth01, 1.0f / max(gamma, 1e-4f)) / max(pivot, 1e-4f));
    return -mag * scale;
}




float terrainDispLevel(float rung)
{
    return gShadowParams.terrainDisp2.z + rung -  4.0f ;
}






float terrainPatchStepDist() { return gShadowParams.pbrTerrainAO.w; }
float terrainPatchMorph(float dist)
{
    const float D = terrainPatchStepDist();
    if (!(D > 0.0f)) { return 0.0f; }
    return saturate((dist - 0.7f * D) / (0.3f * D));
}

float terrainDispFade(float dist)
{
    const float r0 = gShadowParams.terrainDisp2.x;
    const float r1 = max(gShadowParams.terrainDisp2.y, r0 + 1.0f);
    return 1.0f - smoothstep(r0, r1, dist);
}
#line 134 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terraindisp.h.fsl"
float terrainCarveAt(int lx, int ly, uint spanX, uint spanY, float gxf, float gyf,
                     float lvl, float sc, float gm, float pv)
{



    const float2 duv = float2(gxf, gyf) * 0.25f;

    const int x0 = (int)floor(gxf), y0 = (int)floor(gyf);
    const int x1 = min(x0 + 1,  64 ), y1 = min(y0 + 1,  64 );
    const float fx = gxf - float(x0), fy = gyf - float(y0);
    const uint i00 = landSquareIndexVS(lx, ly, spanX, spanY, squareXVS(x0), squareYVS(y0));
    const uint i10 = landSquareIndexVS(lx, ly, spanX, spanY, squareXVS(x1), squareYVS(y0));
    const uint i01 = landSquareIndexVS(lx, ly, spanX, spanY, squareXVS(x0), squareYVS(y1));
    const uint i11 = landSquareIndexVS(lx, ly, spanX, spanY, squareXVS(x1), squareYVS(y1));
    const uint p00 = (i00 ==  0xFFFFFFFFu ) ? 0u : gTerrainParamTex[i00];
    const uint p10 = (i10 ==  0xFFFFFFFFu ) ? 0u : gTerrainParamTex[i10];
    const uint p01 = (i01 ==  0xFFFFFFFFu ) ? 0u : gTerrainParamTex[i01];
    const uint p11 = (i11 ==  0xFFFFFFFFu ) ? 0u : gTerrainParamTex[i11];

    float dz = 0.0f;
    if (p00 == p10 && p00 == p01 && p00 == p11) {


        if (p00 != 0u) { dz = terrainDispZ(p00, duv, lvl, sc, gm, pv); }
    } else {
        const float w00 = (1.0f - fx) * (1.0f - fy), w10 = fx * (1.0f - fy);
        const float w01 = (1.0f - fx) * fy, w11 = fx * fy;
        if (p00 != 0u) { dz += w00 * terrainDispZ(p00, duv, lvl, sc, gm, pv); }
        if (p10 != 0u) { dz += w10 * terrainDispZ(p10, duv, lvl, sc, gm, pv); }
        if (p01 != 0u) { dz += w01 * terrainDispZ(p01, duv, lvl, sc, gm, pv); }
        if (p11 != 0u) { dz += w11 * terrainDispZ(p11, duv, lvl, sc, gm, pv); }
    }
    return dz;
}
#line 181 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/terraindisp.h.fsl"
float terrainCarveWorld(float2 worldXY, float lvl, float sc, float gm, float pv)
{
    const uint spanX = (uint)gShadowParams.terrainDisp3.z;
    const uint spanY = (uint)gShadowParams.terrainDisp3.w;
    if (spanX == 0u || spanY == 0u) { return 0.0f; }

    const float invCell = 1.0f / ( 128.0f  * float( 64 ));
    const float cx = floor(worldXY.x * invCell);
    const float cy = floor(worldXY.y * invCell);
    const int lx = (int)cx - (int)gShadowParams.terrainDisp3.x;
    const int ly = (int)cy - (int)gShadowParams.terrainDisp3.y;

    const float gxf = (worldXY.x - cx * ( 128.0f  * float( 64 ))) /  128.0f ;
    const float gyf = (worldXY.y - cy * ( 128.0f  * float( 64 ))) /  128.0f ;
    if (terrainCellAt(lx, ly, spanX, spanY) == 0u) { return 0.0f; }
    return terrainCarveAt(lx, ly, spanX, spanY, gxf, gyf, lvl, sc, gm, pv);
}
#line 41 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
#line 78 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
#line 1 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/waterplane.h.fsl"
#line 79 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
#line 99 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
#line 153 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
#line 242 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float skyAOTerm(float3 N, float3 worldPosRel)
{
    return ( gShadowParams.skyParams.y  > 0.0f) ? skyAOVisibility(worldPosRel + gFrameData.lodEye.xyz)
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
#line 353 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
#line 397 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
#line 447 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
bool pgiCapEmisPx(float2 pos) { return ((((uint)pos.x) ^ ((uint)pos.y)) & 1u) != 0u; }

bool pgiCapEmisPxD(uint d, float2 pos) { return d ==  67u  || pgiCapEmisPx(pos); }




float3 pgiCapTint(uint vColSource, float3 vcol, float3 matDiffuse) { return (vColSource == 2u) ? vcol : matDiffuse; }
#line 466 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
#line 489 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float vcolAmbShare()
{
    return (float)((( ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ) >> 4u) & 15u) * 0.125f;
}
float vcolSplitLift(uint vColSource, float3 vcol, float ref, uint flags)
{
    if (vColSource != 2u || (flags & 128u) == 0u || ref <= 1.0e-3f) { return 0.0f; }
    return max(0.0f, ref - max(max(vcol.r, vcol.g), vcol.b));
}
#line 510 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
uint pgiOracleAsView(uint d) { return (d ==  68u  || d ==  70u ) ? 6u : d ==  69u  ? 7u : d; }
#line 550 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
#line 551 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
#line 560 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
#line 654 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
static float sPgiVolEdge = 1.0f;



static float3 sPgiSmoothN = float3(0.0f, 0.0f, 0.0f);


static bool sPgiSkinned = false;
#line 690 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
#line 771 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    vis = 1.0f;
    lan = f3(0.0f);
    eIrr = f3(0.0f);
    const float4 P2 = gShadowParams.pgiParams2;
    const float VX = P2.y, VZ = P2.z;






    {
        const uint fl0 =  ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ;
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



    if ((( ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ) & 512u) != 0u) { bd = nn + Vd; }


    if ((( ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ) & 1024u) != 0u) { bd = float3(nn.x, nn.y, max(nn.z, 0.0f)) + Vd; }
    float3 push = bd * ((wq - 4.0f * vk) / invVox);




    if ((( ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ) & 4096u) != 0u) {
        const float pl = length(push), cap = 0.75f * length(eyeG - worldAbs);
        if (pl > cap) { push *= cap / max(pl, 1.0e-3f); }
    }
    float3 c = (worldAbs + push) * invVox;



    if ((( ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ) & 2048u) != 0u) {
        c = clamp(c, min(worldAbs, eyeG) * invVox, max(worldAbs, eyeG) * invVox);
    }


    if ((( ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ) & 8u) != 0u) {


        const float3 nsb = (dot(sPgiSmoothN, sPgiSmoothN) > 0.25f) ? normalize(sPgiSmoothN) : nn;
        const float3 cs = worldAbs * invVox;
        const float3 g0 = cs - 0.5f + step(f3(0.0f), nsb);
        float3 fr = floor(g0) + 0.5f;



        if ((( ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ) & 524288u) != 0u) { fr += smoothstep(f3(0.75f), f3(1.0f), frac(g0)); }
        c = lerp(c, fr, smoothstep(f3(0.5f), f3(0.8f), abs(nsb)));
    }







    const uint evF =  ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ;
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
    if ((( ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ) & 256u) != 0u) {



        const float3 nw = (dot(sPgiSmoothN, sPgiSmoothN) > 0.25f) ? normalize(sPgiSmoothN) : nn;
        float3 pd = float3(m.z, m.w, lanS.w) * inv;



        if ((( ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ) & 65536u) != 0u) {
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
#line 1240 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    return float4(max(E, f3(0.0f)) * dirG, saturate(m.x) * edge);
}










float4 pgiFlowWindow(float3 N, float3 worldAbs, float3 bw, out float vis, out float3 lan, out float3 eIrr)
{
#line 1257 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
    const float fS = max( gShadowParams.pgiFine1.x , 1.0f);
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
    if ((( ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ) & 256u) != 0u) {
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
#line 1370 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    return float4(max(E, f3(0.0f)) * dirG, saturate(m.x / (pr * fS)) * edge);
}
float4 pgiVolCascades(float3 N, float3 worldAbs, out float vis, out float3 lan, float3 bw, out float3 eIrr)
{
    const float4 P2 = gShadowParams.pgiParams2;

    if (gShadowParams.pgiFine1.z > 0.0f) { return pgiFlowWindow(N, worldAbs, bw, vis, lan, eIrr); }

    const float4 C = pgiVolWindow(N, worldAbs, bw, P2.x, gShadowParams.pgiParams3.xyz, 0.0f, vis, lan, eIrr);
    if ( gShadowParams.pgiFine1.x  < 0.5f) { return C; }
    float visF; float3 lanF, eIrrF;
#line 1384 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    const float4 F = pgiVolWindow(N, worldAbs, bw, gShadowParams.pgiFine0.x, gShadowParams.pgiFine0.yzw, 9.0f, visF, lanF, eIrrF);
    const float wF = saturate(F.a);



    if (wF <= 0.0f) { return C; }

    const float wC = saturate(C.a) * (1.0f - wF);
    const float a = wC + wF;
    const float ia = 1.0f / a;
    vis = (wC * vis + wF * visF) * ia;
    lan = (wC * lan + wF * lanF) * ia;
    eIrr = (wC * eIrr + wF * eIrrF) * ia;
#line 1401 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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



    const bool sideOn =  gShadowParams.ddgiR2.y  > 0.5f;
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
#line 1670 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
#line 1855 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    return float4(max(E, f3(0.0f)), aBl);
}




float4 pgiVolIrradianceW(float3 N, float3 worldAbs, out float vis, out float3 lan, float3 bw, out float3 eIrr, bool spec)
{




    const bool sideOn =  gShadowParams.ddgiR2.y  > 0.5f && gShadowParams.ddgiR2.z > 0.5f;
    float4 V = f4(0.0f);
    float3 eS = f3(0.0f);
    if (sideOn) {
        V = pgiSideFetch(N, worldAbs, bw, eS, spec);
        if (V.a >= 0.999f && gShadowParams.pgiFine1.z > 0.0f && gShadowParams.pgiFine1.w < 0.5f + 4.0f * floor(gShadowParams.pgiFine1.w * 0.25f)
            &&  gShadowParams.giDebug.z  <= 0.0f) {
            vis = 1.0f; lan = f3(0.0f); eIrr = eS;
            const float VX = gShadowParams.pgiParams2.y, VZ = gShadowParams.pgiParams2.z;
            const float3 r = worldAbs * gShadowParams.pgiParams2.x - gShadowParams.pgiParams3.xyz;
            const float3 e = min(r, float3(VX, VX, VZ) - r);
            sPgiVolEdge = min(saturate((min(e.x, e.y) - 1.0f) /  4.0f ), saturate(e.z * 2.0f - 1.0f));
            return float4(V.rgb, 1.0f);
        }
    }
#line 1886 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    float4 C = pgiVolCascades(N, worldAbs, vis, lan, bw, eIrr);
#line 1900 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    if (V.a > 0.0f) {
        C.rgb = lerp(C.rgb, V.rgb, V.a);
        eIrr = lerp(eIrr, eS, V.a);
        C.a = max(C.a, V.a);
#line 1908 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    }
#line 1941 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    return C;
}
float4 pgiVolIrradiance(float3 N, float3 worldAbs, out float vis, out float3 lan)
{
    float3 eIrr;
    return pgiVolIrradianceW(N, worldAbs, vis, lan, f3(1.0f), eIrr, false);
}





bool pgiFogFieldOn()
{
    return  gShadowParams.pgiParams0.x  > 0.0f && (( ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ) & 4u) != 0u;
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
#line 1990 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
#line 2044 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
#line 2235 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
int pgiNearMarch(float3 d, float3 R, uint which, out(float3) dir, out(float) hitK, out(float) tHit)
{
    dir = R;
    hitK = 1.0f;
    tHit =  1.0e30f ;
    const float steps =  gShadowParams.pgiTrace.x ;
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
#line 2372 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
    const int m = 0;

    if (m <= 0 && use == c) { dir = pgiNearSphereDir(P - nP.xyz, Rn, c, hitK, tHit); }




    float4 Lc = f4(0.0f);
#line 2403 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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



float3 skyAmbFactorAOpCore(float3 N, float ao, float3 worldPosRel)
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





float3 eyeLift(float3 worldPosRel)
{



    float3 L = f3(gShadowParams.giSunMore.w);

    L += gShadowParams.waterFogCol.rgb * (gShadowParams.giSunMore.z * saturate((waterPlaneRelZ() - worldPosRel.z) /  32.0f ));

    return L;

}
float3 skyAmbFactorAOpOld(float3 N, float ao, float3 worldPosRel)
{
    return skyAmbFactorAOpCore(N, ao, worldPosRel) + eyeLift(worldPosRel) / max(gFrameData.ambCol.rgb, f3(1.0e-4f));
}
#line 2686 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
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
    if (strength > 0.0f && gShadowParams.skyVis.x > 0.0f &&  gShadowParams.skyVis.w  > 0.5f)
    {
        const float4 e = LoadTex2D(gSkyVisEye, NO_SAMPLER, int2(0, 0), 0);
        const float v = lerp(1.0f, e.x, strength);





        return lerp(skyAOVisibility(worldPosRel + gFrameData.lodEye.xyz), v, saturate(e.z * 4.0f));
    }

    return skyAOTerm(N, worldPosRel);
}
#line 2734 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float3 skyAmbientAOpW(float3 N, float ao, float3 worldPosRel, float3 bw, float hiRough)
{
    const bool fpAO = ao < 0.0f;
    if (fpAO) { ao = skyAOTermEye(N, worldPosRel); }

    if ( gShadowParams.pgiParams0.x  > 0.0f) {
        float below = 0.0f;
        float4 pg;


        float pvis = 1.0f;
        float3 plan = f3(0.0f);
        float3 eIrr = f3(0.0f);
        if ( gShadowParams.pgiParams2.w  > 0.5f) {
            pg = pgiVolIrradianceW(N, worldPosRel + gFrameData.lodEye.xyz, pvis, plan, bw, eIrr, hiRough >= 0.0f);
#line 2761 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
            const bool eyeAO =  gShadowParams.skyVis.w  > 0.5f && gShadowParams.skyVis.x > 0.0f;
            if (fpAO && !eyeAO && pg.a > 0.0f &&  gShadowParams.skyParams.y  > 0.0f) {
                const float pa = lerp(1.0f, pvis * (0.5f + 0.5f * max(normalize(N).z, 0.0f)), gShadowParams.skyParams.y);
                ao = lerp(ao, pa, saturate(pg.a));
            }









            const float rv =  gShadowParams.giDebug.z ;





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

        const uint pgiFl =  ((uint)(gShadowParams.pgiParams1.w + 0.5f)) ;


        if ((pgiFl & 1u) != 0u) {
            const float sh = ((pgiFl & 2u) != 0u && pg.a > 0.0f) ? sPgiVolEdge : saturate(pg.a);
            return float3(1.0f - sh, sh, 0.1f) * 1.5f;
        }








        float wF = (pg.a <= 0.0f) ? 0.0f : ((pgiFl & 2u) != 0u) ? sPgiVolEdge : pg.a;



        if ((pgiFl & 32768u) != 0u && sPgiVolEdge > 0.0f) { wF *= saturate(pg.a / (0.25f * sPgiVolEdge)); }
        float3 E = pg.rgb * gShadowParams.pgiParams0.x;
        float3 Ei = eIrr * gShadowParams.pgiParams0.x;





        if (wF < 0.999f) {
            const float3 old = ((pgiFl & 32768u) != 0u) ? f3(0.0f) : gFrameData.ambCol.rgb * skyAmbFactorAOpCore(N, ao, worldPosRel);
            E = lerp(old, E, wF);
            Ei = lerp(old, Ei, wF);
        }


        if (hiRough >= 0.0f &&  gShadowParams.pgiParams2.w  > 0.5f) { E = pgiHiSpec(N, hiRough, E, Ei, worldPosRel + gFrameData.lodEye.xyz); }
        return E + eyeLift(worldPosRel);
    }

    return gFrameData.ambCol.rgb * skyAmbFactorAOpOld(N, ao, worldPosRel);
}
#line 2899 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
float3 skyAmbFactorAOpW(float3 N, float ao, float3 worldPosRel, float3 bw, float hiRough)
{

    if ( gShadowParams.pgiParams0.x  > 0.0f) {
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
#line 2955 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
}




float3 skyAmbSpecPxAO(float3 R, float rough, float3 worldPosRel, float ao)
{

    const float3 bw = pgiSpecBands(rough, saturate(gShadowParams.pgiSpec.x));
    return skyAmbFactorAOpW(R, ao, worldPosRel, bw, rough);
#line 2968 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
}

float3 skyAmbientSpecPx(float3 R, float rough, float3 worldPosRel, float2 svPos)
{

    const float3 bw = pgiSpecBands(rough, saturate(gShadowParams.pgiSpec.x));
    return skyAmbientAOpW(R, skyAOTermPxOrArms(R, worldPosRel, svPos), worldPosRel, bw, rough);
#line 2978 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/skyamb.h.fsl"
}
#line 42 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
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
#line 43 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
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
#line 44 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"








STRUCT(VSInput)
{
    DATA(float4, Position, POSITION);
    DATA(float4, Normal, NORMAL);
    DATA(float4, Color, COLOR);
    DATA(float2, Uv, TEXCOORD0);

    DATA(float4, W0, TEXCOORD1);
    DATA(float4, W1, TEXCOORD2);
    DATA(float4, W2, TEXCOORD3);
    DATA(float4, W3, TEXCOORD4);
    DATA(float4, InstParams, TEXCOORD5);
#line 64
};


STRUCT(VSOutput)
{
    DATA(float4, Position, SV_Position);
    DATA(float2, Uv, TEXCOORD0);
    DATA(CENTROID(float4), Color, COLOR);
    DATA(CENTROID(float), Fog, TEXCOORD1);
    DATA(FLAT(uint), TexIndex, TEXCOORD2);
    DATA(FLAT(uint), Flags, TEXCOORD3);
    DATA(float3, WorldPos, TEXCOORD4);
    DATA(float3, WorldNormal, TEXCOORD5);
    DATA(CENTROID(float3), SunLight, TEXCOORD6);
    DATA(float, Clip, SV_ClipDistance0);
#line 79
};
#line 115 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
float3 grassAbsMod2(float3 worldPosRel)
{
    float3 w = worldPosRel - 2.0f * floor(0.5f * worldPosRel);
    float3 e = gFrameData.lodEye.xyz - 2.0f * floor(0.5f * gFrameData.lodEye.xyz);
    return w + e;
}
#line 139 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
float2 grassWindDisplacement(float3 absFrac, float h)
{
    float2 wind = gShadowParams.grassParams.xy;
    float v = length(wind);
    float t = gShadowParams.grassParams.z;
    float2 displace = 2.0f * wind + 0.1f;




    const float cg =  3.14159265f ;
    float s = absFrac.x + absFrac.y + absFrac.z + t * 0.5f;

    float2 harmonics;
    harmonics.x = abs((0.5f + 0.030f * v) * sin(-2.0f * cg * s) + 16.0f);
    harmonics.y = abs((1.0f + 0.044f * v) * sin(-3.0f * cg * s) + 8.0f);

    return saturate(0.02f * h) * harmonics * displace;
}
#line 171 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
float2 grassCurrentDisplacement(float h, float phase)
{
    float t = gShadowParams.grassParams.z;
    float a1 = (0.5f *  3.14159265f ) * t + phase;
    float a2 = (1.5f *  3.14159265f ) * t - phase * 1.7f;
    float2 drift = float2(cos(a1), sin(a1)) * 0.75f
                 + float2(cos(a2), sin(a2)) * 0.25f;
    return saturate(0.02f * h) * drift * gShadowParams.grassParams2.w;
}


float grassBNoise(float x)
{
    float i = floor(x);
    float f = frac(x);
    float s = sign(frac(x * 0.5f) - 0.5f);
    float k = frac(i * 0.1731f);
    return s * f * (f - 1.0f) * ((16.0f * k - 4.0f) * f * (f - 1.0f) - 1.0f);
}






float grassWrapLighting(float ndl)
{
    const float w =  0.6f ;
    const float n =  1.5f ;
    float wrapped = pow(saturate((ndl + w) / (1.0f + w)), n) * (n + 1.0f) / (2.0f * (1.0f + w));
    return wrapped + max(0.0f, -ndl) *  0.4f ;
}










float3 grassFoldRotate(float3 v, float2 lay, float s, float c)
{
    float3 cr = float3(lay * v.z, -dot(lay, v.xy));
    float dt = lay.x * v.y - lay.y * v.x;
    return v * c + cr * s + float3(-lay.y, lay.x, 0.0f) * (dt * (1.0f - c));
}
#line 237 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
float3 grassTint(float hue, float val)
{
    float2 amt = gShadowParams.grassParams4.xy;
    float3 axis = float3(0.85f, 0.20f, -0.55f);
    float3 t = 1.0f + (hue * 2.0f - 1.0f) * amt.y * axis;
    return max(float3(0.0f, 0.0f, 0.0f), t * (1.0f + (val * 2.0f - 1.0f) * amt.x));
}

[RootSignature( "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)," "DescriptorTable(" "SRV(t0, numDescriptors = unbounded, space = " "3" ", offset = 0)," "CBV(b0, numDescriptors = unbounded, space = " "3" ", offset = 0)," "UAV(u0, numDescriptors = unbounded, space = " "3" ", offset = 0))," "DescriptorTable(" "SRV(t0, numDescriptors = unbounded, space = " "2" ", offset = 0)," "CBV(b0, numDescriptors = unbounded, space = " "2" ", offset = 0)," "UAV(u0, numDescriptors = unbounded, space = " "2" ", offset = 0))," "DescriptorTable(" "SRV(t0, numDescriptors = unbounded, space = " "1" ", offset = 0)," "CBV(b0, numDescriptors = unbounded, space = " "1" ", offset = 0)," "UAV(u0, numDescriptors = unbounded, space = " "1" ", offset = 0))," "DescriptorTable(" "SRV(t0, numDescriptors = unbounded, space = " "0" ", offset = 0, flags = DESCRIPTORS_VOLATILE)," "CBV(b0, numDescriptors = unbounded, space = " "0" ", offset = 0)," "UAV(u0, numDescriptors = unbounded, space = " "0" ", offset = 0))," "DescriptorTable(" "SAMPLER(s0, numDescriptors = unbounded, space = " "0" ", offset = 0))," "StaticSampler(s0, space = 100," "filter = FILTER_MIN_MAG_MIP_POINT," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)," "StaticSampler(s1, space = 100," "filter = FILTER_MIN_MAG_MIP_POINT," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s2, space = 100," "filter = FILTER_MIN_MAG_LINEAR_MIP_POINT," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)," "StaticSampler(s3, space = 100," "filter = FILTER_MIN_MAG_LINEAR_MIP_POINT," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s4, space = 100," "filter = FILTER_MIN_MAG_MIP_LINEAR," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)," "StaticSampler(s5, space = 100," "filter = FILTER_MIN_MAG_MIP_LINEAR," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s6, space = 100," "filter = FILTER_MIN_MAG_MIP_POINT," "addressU = TEXTURE_ADDRESS_MIRROR, addressV = TEXTURE_ADDRESS_MIRROR, addressW = TEXTURE_ADDRESS_MIRROR)," "StaticSampler(s7, space = 100," "filter = FILTER_MIN_MAG_MIP_POINT, borderColor = STATIC_BORDER_COLOR_TRANSPARENT_BLACK," "addressU = TEXTURE_ADDRESS_BORDER, addressV = TEXTURE_ADDRESS_BORDER, addressW = TEXTURE_ADDRESS_BORDER)," "StaticSampler(s8, space = 100," "filter = FILTER_MIN_MAG_MIP_LINEAR," "addressU = TEXTURE_ADDRESS_MIRROR, addressV = TEXTURE_ADDRESS_MIRROR, addressW = TEXTURE_ADDRESS_MIRROR)," "StaticSampler(s9, space = 100," "filter = FILTER_MIN_MAG_MIP_LINEAR, borderColor = STATIC_BORDER_COLOR_TRANSPARENT_BLACK," "addressU = TEXTURE_ADDRESS_BORDER, addressV = TEXTURE_ADDRESS_BORDER, addressW = TEXTURE_ADDRESS_BORDER)," "StaticSampler(s10, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 8," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s11, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 8," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)," "StaticSampler(s12, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 8," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s13, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 8," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s14, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 2," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s15, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 2," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)," "StaticSampler(s16, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 2," "addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_WRAP, addressW = TEXTURE_ADDRESS_WRAP)," "StaticSampler(s17, space = 100," "filter = FILTER_ANISOTROPIC, maxAnisotropy = 2," "addressU = TEXTURE_ADDRESS_WRAP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_WRAP)" )]
VSOutput VS_MAIN( VSInput In )
{
    //INIT_MAIN;
    VSOutput Out;



    float4 worldPos = In.Position.x * In.W0 + In.Position.y * In.W1
                    + In.Position.z * In.W2 + In.Position.w * In.W3;
#line 269 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
    float varCode = In.W0.w;
    worldPos.w = 1.0f;
    float varHue = floor(varCode * (1.0f / 65536.0f));
    float varRest = varCode - varHue * 65536.0f;
    float varVal = floor(varRest * (1.0f / 256.0f));
    float varDens = (varRest - varVal * 256.0f) * (1.0f / 255.0f);
    varHue *= (1.0f / 255.0f);
    varVal *= (1.0f / 255.0f);
#line 291 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
    float soft = lerp(1.0f, In.Color.r, gShadowParams.grassParams3.z);
#line 304 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
    float crushC = 0.0f;
    float2 crushLay = float2(0.0f, 0.0f);
    float crushH = 0.0f;




    float crushPin = 0.0f;







    float bladeH = max(In.W2.w, 1.0e-3f);
    if (gShadowParams.grassParams7.z > 0.5f) {
        float2 cuv = (In.W3.xy - gShadowParams.grassParams6.xy) * gShadowParams.grassParams6.z;


        if (cuv.x >= 0.0f && cuv.x <= 1.0f && cuv.y >= 0.0f && cuv.y <= 1.0f) {
            float4 cf = SampleLvlTex2D(gGrassCrush, gSamplerBilinearClamp, cuv, 0);


            if (cf.w > 0.0f) {



                float crushRelZ = cf.x + gShadowParams.grassParams6.w;
                float avail = crushRelZ - In.W3.z;
#line 347 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
                crushH = max(worldPos.z - In.W3.z, 0.0f);
#line 370 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
                float cHeld = saturate(1.0f - avail / bladeH);
#line 409 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
                float u = saturate(1.0f - cf.w);
                float cRest0 = gShadowParams.grassParams8.x * cHeld;
                float ph = u * gShadowParams.grassParams8.y;
                float envd = exp(-u * gShadowParams.grassParams8.z);
                float e = envd * (cos(ph) + gShadowParams.grassParams8.w * sin(ph));
                float slow = cRest0 * (1.0f - u);


                crushPin = soft * saturate(slow + (cHeld - cRest0) * envd);




                crushC = soft * clamp(slow + (cHeld - cRest0) * e, -0.5f, 1.0f);


                float layLen = length(cf.yz);
                crushLay = (layLen > 1e-4f) ? (cf.yz / layLen) : float2(0.0f, 0.0f);
            }
        }
    }


    float3 absFrac = grassAbsMod2(worldPos.xyz);






    float waterRelZ = gShadowParams.waterFogPlane.x - gFrameData.lodEye.z;
    float submerged = step(0.5f, gShadowParams.waterFogPlane.w)
                     * (1.0f - smoothstep(-64.0f, 64.0f, In.W3.z - waterRelZ));

    float2 windDisp = grassWindDisplacement(absFrac, In.Position.z);




    float2 currentDisp = grassCurrentDisplacement(In.Position.z, In.InstParams.z * 12.566f);
#line 465 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
    worldPos.xy += soft * (1.0f - crushPin) * gShadowParams.grassParams.w
                 * lerp(windDisp, currentDisp, submerged);
#line 480 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
    float crushSin = 0.0f, crushCos = 1.0f;
    if (crushC != 0.0f) {
        float theta = crushC * (0.5f *  3.14159265f ) * gShadowParams.grassParams7.x;
        crushSin = sin(theta);
        crushCos = cos(theta);
        worldPos.xy += crushLay * crushH * crushSin;
#line 501 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
        float crushDown = max(crushC, 0.0f);
        worldPos.z -= crushH * (1.0f - crushCos)
                     + bladeH * gShadowParams.grassParams7.y * crushDown * crushDown;
    }
#line 525 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
    {
        float jitter = saturate(grassBNoise(In.InstParams.z * 977.0f));
        float sinkFrom = gShadowParams.grassParams2.x;
        float sinkTo = sinkFrom + gShadowParams.grassParams3.w;
        float d = length(worldPos.xyz) - gShadowParams.grassParams3.y * jitter;
        worldPos.z -= gShadowParams.grassParams3.x * smoothstep(sinkFrom, sinkTo, d);
    }
#line 553 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
    if (gShadowParams.terrainDisp.x != 0.0f)
    {
        const float r0 = gShadowParams.terrainDisp2.x;
        const float r1 = max(gShadowParams.terrainDisp2.y, r0 + 1.0f);


        const float fade = 1.0f - smoothstep(r0, r1, length(In.W3.xyz - gFrameData.eyePos.xyz));
        if (fade > 0.0f)
        {





            float c = terrainCarveWorld(In.W3.xy + gFrameData.lodEye.xy,
                                        terrainDispLevel(gShadowParams.terrainDisp2.w),
                                        gShadowParams.terrainDisp.y,
                                        gShadowParams.terrainDisp.z,
                                        gShadowParams.terrainDisp.w);


            const float gm = terrainPatchMorph(length(In.W3.xyz - gFrameData.eyePos.xyz));
            if (gm > 0.0f) {
                c = lerp(c, terrainCarveWorld(In.W3.xy + gFrameData.lodEye.xy,
                                              terrainDispLevel(gShadowParams.terrainDisp2.w + 1.0f),
                                              gShadowParams.terrainDisp.y,
                                              gShadowParams.terrainDisp.z,
                                              gShadowParams.terrainDisp.w), gm);
            }
            worldPos.z += fade * c;
        }
    }

    Out.WorldPos = worldPos.xyz;
    Out.Position = mul(gFrameData.viewProj, worldPos);




    float3 n = normalize(2.0f * In.Normal.xyz - 1.0f);
    float3 nWorld = n.x * In.W0.xyz + n.y * In.W1.xyz + n.z * In.W2.xyz;


    if (crushC != 0.0f) { nWorld = grassFoldRotate(nWorld, crushLay, crushSin, crushCos); }






    float facing = -sign(dot(worldPos.xyz, nWorld));
    float ndlHard = dot(nWorld, -gFrameData.sunDir.xyz);
    float lambert;
    float3 nFace;
    if (soft > 0.5f) {
        lambert = grassWrapLighting(ndlHard * facing);
        nFace = nWorld * facing;
    } else {
        lambert = ndlHard;
        nFace = nWorld;
    }
    lambert = max(0.0f, lambert);
#line 648 "C:/projects/mgexe/MGE-XE/mgeHost64/shaders/FSL/grass.vert.fsl"
    float rootAO = lerp(1.0f - saturate(gShadowParams.grassParams5.x * varDens) * (1.0f - crushPin),
                        1.0f,
                        saturate(In.Position.z * gShadowParams.grassParams5.y));




    float3 tint = grassTint(varHue, varVal);






    float3 ambient = tint * rootAO * gFrameData.lodSunAmb.rgb * waterAmbTransmit(worldPos.xyz);
    Out.SunLight = tint * gFrameData.sunCol.rgb * lambert;
    Out.WorldNormal = nFace;





    float distXY = length(worldPos.xy);
    float fade = saturate(1.0f - (distXY - gShadowParams.grassParams2.x) * gShadowParams.grassParams2.y);
    Out.Color = float4(ambient, fade);

    Out.Uv = In.Uv;
    Out.TexIndex = (uint)(In.InstParams.x + 0.5f);









    Out.Flags = (uint)(In.InstParams.y + 0.5f) | 0x2u | 0x100u;

    float dist = length(worldPos.xyz - gFrameData.eyePos.xyz);
    Out.Fog = mwFogFactor(dist);





    Out.Clip = dot(gFrameData.gReflWaterClip.xyz, worldPos.xyz) + gFrameData.gReflWaterClip.w;

    return (Out);
}
#line 710 "FSL/shaders.list"
