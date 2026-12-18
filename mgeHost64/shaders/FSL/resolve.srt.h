// mgeHost64 — custom MSAA resolve SRT.  tasks/forge-postprocess.md step 4.
//
// WHY THIS PASS EXISTS AT ALL. A hardware ResolveSubresource cannot format-convert, so the moment
// pSceneColor goes fp16 (step 6, HDR) the fixed-function resolve is *gone* — RGBA16F MSAA ->
// BGRA8_UNORM is not a legal resolve. The shader resolve is therefore not a quality bolt-on, it is
// HDR's delivery mechanism, and it is built FIRST, in LDR, with today's colours, so its cost can be
// measured against the 0.14-0.18 ms fixed-function baseline before anything about the look changes.
// It is also where fireflies get fixed, SPATIALLY — no velocity buffer, no jitter, no TAA history
// (MJP applies the same inverse-luminance weighting inside the spatial loop regardless of TAA).
//
// Ported from MJP's MSAAFilter 2.0 Resolve.hlsl; the SRT/vert shape follows The-Forge's own
// Examples_3/Visibility_Buffer/src/Shaders/FSL/Resolve.srt.h, which is the same pass upstream.
//
// gResolveSource is Tex2DMS above 1x, so this header is compiled once per SAMPLE_COUNT — the
// linearizedepth/apl idiom, and bloom.srt.h's exact sc1/scN split beside it.
//
// ⚠ THERE IS NOW A SAMPLE_COUNT == 1 VARIANT (M0, tasks/forge-upscale.md), and the note that used to
// stand here — "at 1x the scene renders straight into pRT and there is no resolve to do" — is only
// half true and the half that survives is the half about ANTIALIASING. At 1x + fp16 the scene lands
// in a single-sample scene-referred staging target, so this pass still has to run and is the ONLY
// thing that can deliver the frame: a hardware resolve cannot convert fp16 -> BGRA8. What it stops
// doing is reconstructing sub-samples it does not have — one sample at offset (0,0), so the
// Catmull-Rom neighbourhood collapses to near-identity and the pass reduces to exposure, the bloom
// composite, the curve, the sRGB encode and the dither. All of that was already sample-count-blind.
//
// ⚠ ALPHA IS LOAD-BEARING and the reference throws it away (`return float4(output, 1.0f)`).
// pRT's alpha is the PRESENT-SEAM COVERAGE MASK feeding an ONE/INVSRCALPHA composite over MW's
// frame, so the resolve has to carry real coverage through. It is saturated on the way out, because
// Catmull-Rom has negative lobes and coverage outside [0,1] breaks the composite.
//
// ⚠⚠ AND THE BUFFER IS PREMULTIPLIED, WHICH DECIDES HOW ALPHA IS FILTERED. `ONE/INVSRCALPHA` means
// `dst = src.rgb + dst*(1 - src.a)`: src.rgb is ALREADY scaled by src.a. RGB and coverage are two
// components of one premultiplied 4-vector, not two independent signals — so a linear filter must
// apply the SAME weight to all four, or the RGB:A ratio drifts and the composite reads the result
// at the wrong brightness.
//
// This was got wrong first time round, and the symptom is worth recording because it points
// straight at the cause: a **darker seam along the horizon fog band, and along anything melting
// into it**. That is where volfog and the sky write PARTIAL coverage — everywhere else alpha is a
// flat 0 or 1 and the error is identically zero, which is why it hid. Filtering RGB with the
// inverse-luminance weights while filtering alpha with the plain ones down-weights the bright sky
// samples in RGB only; alpha keeps the full average, so the pair lands darker than it should.
//
// The plausible-sounding argument for splitting them — "luminance-weighting a coverage value is
// meaningless" — is true of STRAIGHT alpha and false of premultiplied alpha. Do not re-split them.
//
// **THE RULE, stated once so it does not have to be rediscovered a third time: EVERY operation in
// this shader treats (rgb, a) as ONE premultiplied vector.** Both bugs found so far were the same
// mistake wearing different clothes, and both showed up at the horizon band because that is the
// only place in the frame where coverage is neither 0 nor 1:
//   1. WEIGHTS  — filtering rgb and a with different weight sets  -> a DARKER seam.
//   2. CLAMPING — saturate()ing a while letting rgb keep its ring -> a BRIGHTER seam.
//   3. TONEMAP  — the curve is NON-LINEAR, so tonemap(c·a) != tonemap(c)·a. Applying it to the
//                 premultiplied buffer directly re-tints every partially-covered pixel. Step 6a
//                 un-premultiplies, tonemaps, and re-premultiplies by the alpha that is ACTUALLY
//                 returned. Third instance, same band, same lesson.
// Anything that touches one component without the other will produce a fourth version of this.
#pragma once

#ifndef SAMPLE_COUNT
#define SAMPLE_COUNT 4
#endif

STRUCT(ResolveParams)
{
    // x, y = the SOURCE's WRITTEN extent in pixels, NOT the allocation size. The colour target is
    //        ALLOC-sized while the scene renders into a sub-rect
    //        ([[project_forge_alloc_vs_render_uv]]); this is the clamp bound, so the filter footprint
    //        can never reach into texels the frame never wrote. Same trap the APL instrument
    //        documents.
    //
    //        ⚠ IT IS THE **OUTPUT** RECT ON AN UPSCALED FRAME (M1 step 4b). It reads as "the render
    //        rect" and was the input rect for the whole life of this pass, but the question it
    //        actually answers is "how much of gResolveSource did somebody write", and when the
    //        upscaler ran the answer is its own output extent. The host writes whichever rect
    //        matches the resource it bound; the two are equal whenever no upscaler ran.
    // z = filter diameter in pixels (MJP's ResolveFilterDiameter; he ships 2.0, exposes up to 6.0).
    // w = integer sample radius as a float — round(z/2), MJP's MSAAFilter.cpp:290. Handed in rather
    //     than recomputed so the loop bound is one cbuffer read. LIVE (dev panel), because ~200 MSAA
    //     loads/pixel at diameter 6 is the one number in the plan with no estimate behind it and the
    //     cost curve has to be walked in a running game, not guessed across rebuilds — graphics
    //     shaders do NOT hot-reload.
    DATA(float4, dims, None);
    // x = inverse-luminance (Karis) firefly weighting on/off. The A/B for "did it actually catch
    //     anything", and in LDR it is weak by construction: the samples are already tonemapped into
    //     [0,1], so 1/(1+luma) spans only 1.0..0.5. It earns its keep at step 6 when the source is
    //     genuinely HDR — wired now so that switch is a format change and nothing else. It is also
    //     the A/B for a residual horizon-band tint that is NOT ringing: a luminance-weighted mean is
    //     pulled toward the darker samples, so a strong luminance gradient biases the result even
    //     with the premultiplied pair kept intact. Different mechanism, different fix.
    // y = the source is SCENE-REFERRED, so THIS PASS owns the tonemap (step 6a). The host's folded
    //     `g_hdrSceneColor && sampleCount > 1`, the same bit it publishes to gShadowParams.toneParams.x
    //     for the colour frags — one expression, two receivers, because this pass has a private SRT
    //     and cannot see gShadowParams. Scene-referred and fp16 are ONE switch: an un-tonemapped
    //     value exceeds 1.0 and a UNORM target would clamp it, which is worse than tonemapping in
    //     the pass. 0 = the frags already tonemapped and this pass must not touch the curve.
    // z = cubic SHARPNESS — Mitchell's C at B=0, i.e. the whole filter family on one knob:
    //     0.5 = Catmull-Rom (the shipped default, and what this pass has always done),
    //     0.4 = SMAA's filmic-reprojection value (Jimenez, SIGGRAPH 2016 course, p92),
    //     0.0 = pure cubic Hermite / smoothstep — NO negative lobes at all, i.e. no ringing and
    //           no apparent sharpening.
    //     Every value is a partition of unity (verified: |sum(w) - 1| < 1e-15 across c and f), so
    //     this trades ringing against sharpness and cannot change the image's energy.
    //     Negative lobe by value: 0.3 -> -0.044, 0.4 -> -0.059, 0.5 -> -0.074, 1.0 -> -0.148.
    //
    //     LIVE (dev panel) rather than a constant, for the reason the diameter is: a prior-art
    //     number was derived in someone else's pass at someone else's resolution, so port the
    //     mechanism and re-derive the value here ([[feedback_prior_art_constants_dont_transfer]]).
    //     ⚠ It is partly REDUNDANT with the diameter — both read as "sharper" — so move ONE at a
    //     time or neither can be attributed.
    //
    //     It matters more now than it did in LDR: negative lobes undershoot proportionally to the
    //     sample values, and the source is scene-referred (step 6a), so a bright HDR sample rings
    //     much further below zero than a [0,1] one ever could. The RGB floor at 0 then clips that
    //     undershoot asymmetrically — energy the overshoot side keeps. Lowering C is the direct
    //     lever on that, and the horizon fog band is where to look.
    // w = SCENE IS LINEAR (step 5). 1 = the source holds values proportional to radiance and this
    //     pass owns the compensating sRGB ENCODE, applied between the un-premultiply and the curve.
    //     It is the exact inverse of every decode the frame went through — hardware _SRGB views on
    //     the textures, decodeAuthored() on the cbuffer and vertex colours — which is what makes the
    //     migration checkable: any chain that is a pure product must come back unchanged.
    //     0 = the scene is still in MW's gamma domain and this pass must not encode.
    //
    //     ⚠ IT ALSO CHANGES THE FILTER, and deliberately. Both the Catmull-Rom reconstruction above
    //     and the inverse-luminance firefly weight now run on linear samples, which is where they
    //     were always supposed to run: averaging gamma values darkens an edge between two
    //     brightnesses, and `1/(1+luma)` was weighting an encoded number. Neither is a knob change,
    //     so do not re-tune the diameter or C at S1 — that is what makes them attributable at S2.
    DATA(float4, opts, None);
    // x = OUTPUT DITHER amplitude, in LSB of the 8-bit destination. 0 = off (bit-identical to before
    //     this lane existed). 1.0 is the textbook TPDF span; 0.5 is the "never touch a value that is
    //     already exactly on a code" variant — see rDitherTPDF() in resolve.frag for what that buys
    //     and costs. LIVE, because "is the grain visible" is a question about a screen.
    // y, z, w = reserved. y is the intended home for a frame counter if the dither is ever animated;
    //     it is deliberately static today (fixed-pattern noise does not shimmer on a still camera).
    DATA(float4, dither, None);
    // x = EXPOSURE E (tasks/forge-postprocess.md step 2 — the exposure servo). A scene-referred
    //     scale, so it lands inside the un-premultiplied window immediately BEFORE the encode and
    //     the curve: it multiplies linear radiance, which is the only domain a "stops of exposure"
    //     number means anything in. One multiply, one site, and every pass in the frame — sky,
    //     water, reflections, first person — inherits it by being CONTENT in the scene target
    //     rather than by carrying a lane of its own.
    //
    //     1.0 = identity. It is also identically 1.0 whenever opts.y is clear, because the LDR
    //     partner's byte-for-byte equality with the pre-6a build is load-bearing and adaptation is
    //     defined on scene-referred radiance anyway.
    //
    //     ⚠ IT BREAKS THE CLASS-2 ROUND TRIP, and that was decided rather than overlooked. Sky /
    //     statics_add / statics_blend write inverseTonemap(authored) so that tonemap() hands MW's
    //     authored value back unchanged; tonemap(E·inverseTonemap(a)) != a for any E != 1. The
    //     decision (2026-08-15) is that the sky JOINS the exposed world — a bright sky must be able
    //     to drive the meter it is most of — and the "old sky is the reference" requirement is
    //     re-read as a fixed-exposure reference SHOT rather than a runtime constraint.
    //
    //     ✅ AND THE LIFT IS GONE (step 3, below). It predicted its own death here and this is it.
    // y = THE CURVE SELECT (step 3 / S2). 0 = the legacy semi-HDR cubic in tonemap.h.fsl, 1 = AgX
    //     (agx.h.fsl). AgX is the default; the legacy curve is kept as the A/B and is BYTE-IDENTICAL
    //     when this lane is 0, which is the regression test that the swap touched nothing else.
    //
    //     ⚠ IT ALSO MOVES THE ENCODE, and that is not an option this lane leaves open. The legacy
    //     curve was FITTED against display-referred input, so opts.w's linearToSrgb runs BEFORE it;
    //     AgX eats linear scene radiance and returns linear display, so the OETF runs AFTER it. One
    //     branch owns the whole tail of PS_MAIN for that reason — a cbuffer bit is wave-uniform but
    //     not compile-time ([[project_uniform_branch_is_not_free]]), so it guards a block and never
    //     an instruction.
    //
    //     ⚠⚠ SECOND RECEIVER: gShadowParams.toneParams.w carries the SAME folded host expression to
    //     scenecolor.h.fsl's liftInPass(), which is disarmed by it. The class-2 lift is stated in
    //     terms of the LEGACY curve's inverse (inverseTonemap), so a frame running AgX with the lift
    //     still in it is not "the sky as a reference", it is broken. The two cannot be allowed to
    //     disagree, so they are one host expression — the same house rule opts.y follows, for the
    //     same reason (this pass has a private SRT and cannot see gShadowParams).
    // z, w = reserved (the servo's own state stays on the host — the shader only ever sees E).
    DATA(float4, tone, None);
    // AgX's LOOK TRANSFORM (agxLook) — an ASC CDL applied between the sigmoid and the outset matrix.
    // x = slope, y = power, z = saturation, w = offset.
    //
    // SHIPPED AT **BASE** — 1 / 1 / 1 / 0, which is an exact identity: slope 1 + power 1 + offset 0
    // make the ASC CDL an identity, and saturation 1 makes the SAT stage one. So the frame's shape
    // comes entirely from the inset/sigmoid/outset chain and the look is provably not carrying it.
    //
    // ⚠ AgX base IS flat and desaturated, by design, and that is the point of shipping it. The
    // blocker S2 exists to fix is a HUE failure, and contrast + saturation stacked on top of the
    // curve are exactly the two knobs that make a hue judgement unattributable. Blender's *Punchy*
    // (power 1.20, saturation 1.40) is two slider drags away when a look is actually being chosen.
    //
    // Fifth float4 = 80 B against a 256 B cbuffer, so still no allocation change.
    DATA(float4, look, None);
    // AgX's CONTRAST SIGMOID (step 3b) — x = slope, y = toe power, z = shoulder power, w = unused.
    //
    // These replaced a fixed 6th-order polynomial fit, and the point of making them parameters at
    // all is `y`: the fit's effective toe power is 2.90 where AgX's own is 1.0, and a toe that hard
    // is a log-log contrast slope of 1.2..1.9 through the entire shadow band — measured, not
    // guessed. MW's albedo is photographs with the shading already in them and a night exterior or
    // an interior sits at -2..-6 stops, so the crush landed on all of the content. A fixed fit
    // cannot express a toe, which is why this is a curve REPLACEMENT and not another knob on top
    // ([[feedback_model_class_not_knobs]]).
    //
    // Ship default 2.40 / 1.30 / 1.00. Setting 2.02 / 2.90 / 2.90 reproduces the retired polynomial
    // to ~1 code of 255, which makes the parametric form a provable superset — a stronger regression
    // test than an A/B toggle, because it is the SAME code path producing the old image.
    DATA(float4, curve, None);
    // x = toeScale, y = shoulderScale, z = pivotX (0.606061), w = pivotY (0.5).
    //
    // ⚠ THE SCALES ARE COMPUTED ON THE HOST, ONCE PER FRAME, AND THAT IS A SAFETY DECISION, not a
    // micro-optimisation. Their closed form raises `(slope*(lx/ly))^p - 1` to a fractional power,
    // and that base goes NEGATIVE below slope (1-pivotY)/(1-pivotX) = 1.269231 — a fractional power
    // of a negative is NaN, and a NaN survives every later multiply including one by zero coverage
    // ([[project_nan_survives_zero_multiply]]). Computing them uniform-side catches that where the
    // value is MADE, once, with a finite check and a slope clamp of [1.5, 3.0], instead of hoping
    // no pixel finds it. The shader saves two pow()s as a side effect.
    //
    // The pivot rides along rather than being a shader constant so the boundary above is DERIVED
    // from it host-side; a hard-coded 1.269 would silently stop being the boundary the day the pivot
    // moves. z is also exactly where middle grey lands in the normalised log domain (10.0/16.5), so
    // f(0.18) = w for every setting of `curve` — see agx.h.fsl on why 0.18 is not a witness here.
    //
    // Seventh float4 = 112 B against a 256 B cbuffer, so still no allocation change.
    DATA(float4, curveScale, None);
    // BLOOM (step 4). x = strength k in `lerp(straight, bloomStraight, k)`; y, z = the mip-0 RENDER
    // extent in texels (the clamp bound for the four manual bilinear Loads).
    //
    // ⚠ y AND z ARE THE **DELIVERED** RECT'S mip 0 SINCE M1 4c, not the raster rect's. The host
    // derives one `delivered*` per frame — the output rect when an upscaler ran, the raster rect
    // otherwise — and the pyramid, this clamp and `dims.xy` above all read it, which is what makes
    // the three agree by construction instead of by three matching ternaries.
    //
    // w = RESERVED, written 1.0f. RETIRED IN M1 4c (tasks/forge-upscale.md).
    //
    //     For one step it was the SOURCE SCALE for the bloom tap — OUTPUT pixel -> INPUT pixel, i.e.
    //     `inputRect / outputRect` — because 4b moved gResolveSource to the upscaler's output while
    //     leaving the bloom pyramid at the RASTER rect. That mapping was correct and it was still not
    //     the fix: `bloomLevels()` derived the pyramid's LEVEL COUNT from the raster rect as well, so
    //     the input-scale slider was changing the bloom's angular REACH (measured, `bloom 0.11(L7) ->
    //     0.05(L6)` at scale 0.5). No tap coordinate can repair a pyramid that spans the wrong image.
    //     4c moves the pyramid onto the delivered rect, the tap becomes 1:1 again, and this lane and
    //     its ±1-input-row X/Y-ratio residual both go away.
    //
    //     ⚠ IT IS WRITTEN 1.0f AND NOT 0.0f, deliberately, even though the shader no longer reads it:
    //     a lane accidentally re-introduced into a multiply is then an IDENTITY rather than a black
    //     bloom. When a dead value is free, pick the one whose resurrection is harmless.
    //
    // ⚠ THE COMPOSITE IS FORCED TO LIVE IN THIS SHADER, and specifically inside the un-premultiplied
    // window between the exposure multiply and the curve branch. Both halves of that are forced:
    // bloom is LIGHT, so it has to be inside the curve rather than added to a display-referred image;
    // and it has to be in STRAIGHT colour for the identical reason the curve does
    // (tonemap(c*a) != tonemap(c)*a — the third entry in the rule list at the top of this file).
    //
    // ⚠ 0 IS AN EXACT IDENTITY **BY BRANCH**, NOT BY ARITHMETIC, and that distinction is the one
    // thing about this lane worth remembering. `lerp(x, b, 0) == x` holds only for FINITE b, and the
    // pyramid's mip 0 is not guaranteed finite: it is an fp16 UAV whose contents before the first
    // dispatch — or in a build where the pyramid failed to allocate and the slot falls back to
    // pAOBlur — are undefined, and 0 * NaN is NaN ([[project_nan_survives_zero_multiply]]), which
    // then survives every later multiply including the one by zero coverage. So the composite sits
    // behind `if (k > 0)`, which makes strength 0 bit-identical to the pre-bloom build by
    // construction and costs nothing when the feature is off. Uniform branch guarding a BLOCK, which
    // is this file's house rule anyway ([[project_uniform_branch_is_not_free]]).
    //
    // Eighth float4 = 128 B against a 256 B cbuffer, so STILL no allocation change.
    DATA(float4, bloom, None);

    // x != 0 => the tap loop already ran, in resolvefilter.comp, and gResolveFiltered holds its
    // normalised result. A LANE OF ITS OWN rather than a spare component of an existing one: every
    // component of `opts` is taken (x firefly, y scene-referred, z Mitchell C, w encode select) and
    // squatting on `dither.w` or `bloom.z` to save 16 bytes is how a lane ends up meaning two
    // things ([[feedback_one_knob_two_jobs]]). Ninth float4 = 144 B against a 256 B cbuffer, so
    // still no allocation change.
    // y != 0 => ANTI-RINGING: the filtered value is clamped to the min/max of the samples in its 3x3
    // pixels (both the compute filter and this pass's own tap loop; resolvefilter.srt.h mirrors
    // this lane). Host knob resolveAntiRing.
    DATA(float4, prefilter, None);

    // AUTO WHITE BALANCE (host knob wbAuto; user 2026-10-20). rgb = von Kries gains toward the frame's
    // own illuminant (gray world over the APL's scene mean, luminance-neutral, partial strength so a
    // torchlit room stays warm); w != 0 = armed. Multiplies scene radiance beside the exposure, before
    // either curve. APL measures the scene target ahead of this pass, so the gains never see themselves.
    // Tenth float4 = 160 B against the 256 B cbuffer.
    DATA(float4, wb, None);

    // MW's gamma slider in software: xyz = display-space power per channel, w = on (resolve.frag).
    DATA(float4, gamma, None);
};

BEGIN_SRT(ResolveSrtData)
    BEGIN_SRT_SET(PerDraw)
        DECL_CBUFFER(PerDraw, CBUFFER(ResolveParams), gResolveParams)
#if SAMPLE_COUNT > 1
        DECL_TEXTURE(PerDraw, Tex2DMS(float4, SAMPLE_COUNT), gResolveSource)
#else
        // M0: single-sample staging target. A Tex2DMS declared with SAMPLE_COUNT 1 is not the same
        // type as a Tex2D and would not bind against a non-MSAA resource — bloom.srt.h splits the
        // same slot the same way for the same reason.
        DECL_TEXTURE(PerDraw, Tex2D(float4), gResolveSource)
#endif
        // The bloom pyramid, mip 0 (step 4). APPEND-ONLY, and that matters: FSL assigns per-set
        // register offsets from ONE running counter, so inserting a resource above gResolveSource
        // would renumber it and silently repoint the host's SRT_RES_IDX
        // ([[project_forge_srt_one_per_header]]).
        //
        // No sampler joins this set. The upsample to full res is four LoadTex2Ds and weights, which
        // keeps this private SRT free of sampler plumbing — and a sampler could not have been used
        // for the clamp anyway, because the bound is the mip-0 RENDER sub-rect and not the surface.
        //
        // Bound unconditionally, even when the pyramid failed to build: the fallback is pAOBlur
        // (RGBA16F, always present) with the strength lane forced to 0, so the slot is never a null
        // SRV. Same fallback shape as gReflectMips -> pReflectColor.
        DECL_TEXTURE(PerDraw, Tex2D(float4), gBloomTex)
        // The PRE-FILTERED scene, when resolvefilter.comp ran (opts.w != 0). Same value this shader
        // used to compute in its own tap loop: sum/totalWeight, premultiplied, fp16 because
        // Catmull-Rom over- and undershoots. Everything downstream — the firefly undo, the
        // premultiplied clamp, the tonemap, the encode, the dither — is unchanged and still lives
        // here; only the 64 MSAA Loads per pixel moved.
        //
        // APPENDED, per the rule above: FSL numbers this set from one running counter, so it goes
        // last or gResolveSource and gBloomTex silently renumber.
        //
        // Bound unconditionally. When the compute filter did not run the slot still needs a live
        // SRV, so the host points it at the intermediate anyway (it is always allocated when MSAA
        // is on) and opts.w selects which path the shader takes — same fallback shape as gBloomTex.
        DECL_TEXTURE(PerDraw, Tex2D(float4), gResolveFiltered)
    END_SRT_SET(PerDraw)
END_SRT(ResolveSrtData)
