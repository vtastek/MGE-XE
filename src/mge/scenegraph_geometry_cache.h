#pragma once

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct IDirect3DDevice9;
struct IDirect3DVertexBuffer9;
struct IDirect3DIndexBuffer9;
struct IDirect3DTexture9;
struct IDirect3DVertexDeclaration9;

namespace MGE::GeometryCache {

    // Per-geometry entry keyed on NiTriShape* (cast to uint32_t on x86).
    // Non-skinned objects: worldTransformD3D updated each frame.
    // Skinned objects: bind-pose vertices with per-vertex weights + bone indices ship once;
    //   the bone matrices update per frame into bonePalette and the host's vertex shader
    //   skins (no per-frame CPU skinning, no per-frame re-ship).
    // Entries are created on first visit and evicted when the object is no longer
    // in the scene (skipped by a complete onFrameReady walk).
    // S5b: entries used to carry a DX9 mirror of the geometry — a double-buffered vertex
    // buffer (vb[2]/writeSlot/readVB), an index buffer, and the stride/FVF to bind them —
    // for MGE's own cache draws. S5a deleted the last of those draws (the depth pre-pass),
    // so the cache is a pure producer now: CPU-side bounds/material data plus the wire
    // stream it ships to the Forge host. Nothing here touches the D3D9 device.
    struct CachedGeometry {
        uint32_t vertexCount;
        uint32_t triangleCount;
        float    boundsCenter[3];       // model-space bound center (for culling)
        float    boundsRadius;          // model-space bound radius
        // Tight model-space AABB (min/max over the mesh verts), captured at upload.
        // Transformed (8 corners) to a world AABB for point-light selection, matching
        // FixedFunctionShader::computeBoundingBox on the reactive path — the cache VB
        // is WRITEONLY so renderMorrowind can't walk it. Non-skinned only; skinned
        // entries keep the bone-derived sphere bound for light selection.
        float    aabbMin[3];
        float    aabbMax[3];
        // Mip streaming meter (tasks/forge-mip-streaming.md): UV set 0 units per MODEL unit, the max over the mesh's
        // non-sliver triangles (area >= 0.25 x mean) of sqrt(uvArea / modelArea). 0 = unknown (no UVs / skinned).
        float    uvDensity = 0.0f;
        uint16_t revisionID;            // GeometryData::revisionID at last upload
        // Forge-mode "already shipped to host" sentinel. In default Forge play the dead DX9
        // mirror VB (e.vb) is no longer built (needMirror() false), so its pointer can no
        // longer serve as uploadEntry's content-identity gate "already uploaded" proxy. Set
        // true at the end of a capture (uploadEntry/buildSkinnedVB); cleared in releaseEntry
        // (topo change / eviction => must re-process + re-ship).
        bool     hostUploaded = false;
        bool     isSkinned;
        // Skinned: per-frame bone palette (model->world, 16 floats per bone) and
        // bone count. skinnedUnsupported set when numBones exceeds the shader palette
        // (kMaxBones) — such entries are skipped (reported), no CPU fallback.
        std::vector<float> bonePalette;
        uint32_t numBones;
        bool     skinnedUnsupported;
        uint8_t  dynamicHint;           // counts down from N when transform moves; 0 = static
        // g_frame of the last transform CHANGE (0 = never moved since capture). The Forge feed's
        // offscreen static re-emit keeps feeding a part for a while after it stops — longer than
        // the host's settle window (kCasterSettleFrames), or the host still reads its last sighting
        // as "moving" and its mover expiry drops the shadow (the rope lantern on a pause menu).
        uint64_t lastMoveFrame;
        // g_frame whose POSE (bone palette / world transform / mirrored) the main thread already took
        // in snapshotMoverPoses; ensureLive then skips its own live pose reads (see there).
        uint64_t poseFrame;
        // Parent is a NiBillboardNode. The shipped rotation is then built by the cache itself
        // (applyBillboardFacing), not read off the scene graph — see that function.
        bool     billboard;
        // True when the part's world/bone transform has negative determinant (a
        // mirrored left-side part). Clip-space winding is flipped, so the cache
        // depth/shadow draws must cull the opposite face for these.
        bool     mirrored;
        // True for entries walked from the world landscape (terrain) root. The
        // cache-driven color pass excludes these — terrain needs vertex colours +
        // texture splatting we don't synthesize yet (Phase 2); it stays on the
        // distant-land reflection path. Depth/shadow ignore this flag.
        bool     isLandscape;
        // True for entries walked from worldPickObjectRoot (dropped items, projectiles
        // etc.). That root is NOT traversed by the engine's world-camera occlusion
        // classify, so the Stage 2 engine-set cache cull keeps these via frustum
        // instead of dropping them for absence from the world classify.
        bool     isPickRoot;
        // C4d shadow-caster category: true = LIVE (the game says this part moves) —
        // geometry inside a character subtree (NPC/creature body parts + bone-attached
        // equipment/weapons, via the inCharacter walk verdict) or owned by an Activator/
        // Door reference (silt strider, steam machinery, doors; resolved once at capture
        // through the node's TES3 extra data). Ships in DrawItemWire.casterFlags: the
        // Forge host keeps LIVE casters out of the cached static shadow tiles and
        // re-renders them in the per-frame dynamic tile instead.
        bool     isLive;
        // Deliverable A source-mover: true when this LIVE part actually moves — it or an
        // ancestor in its own object hierarchy carries an ACTIVE transform-animating controller
        // (Keyframe/Path/LookAt/Roll). Distinguishes a swinging lantern from a fixed one (both
        // Activator = isLive). Ships in DrawItemWire.casterFlags as kDrawCasterAnimated; the host
        // (g_shadowSourceMover on) keeps only isLive && animated rigid casters in the dynamic
        // tile, baking still activators into the cached static tile. Set once at capture.
        bool     animated;
        // A part of an NPC or creature (LiveKind::Mover), rigid ones included. isLive alone also holds doors and
        // activators; the wall map wants the doors and not the actors. Ships as kDrawActorPart / kMMDrawFlagActorPart.
        bool     isActorPart = false;
        // Clutter or furniture, not the room's shell (referenceIsClutter). Ships as kDrawClutter / kMMDrawFlagClutter.
        bool     isClutter = false;
        // A plant STAT ("flora" in its ID; referenceIsClutter). Ships as kDrawFlora / kMMDrawFlagFlora.
        bool     isFlora = false;
        // The reference root's placement, as IPC::refOriginKey (0 = no reference, or it can move). Ships as DrawItemWire.refKey.
        uint32_t refKey = 0;
        // SK1 sky takeover: true for entries walked from skyRoot (atmosphere dome, stars,
        // sun, moons, clouds). Sky is alpha-blended and drawn by the Forge host's dedicated
        // sky pass (depth off, behind the opaque world) — it's EXCLUDED from every opaque
        // draw list and re-uploaded every frame (the dome's vertex-colour gradient changes
        // with sun angle / weather without a revisionID bump). srcBlend/destBlend are the
        // NiAlphaProperty blend factors (D3DBLEND_*), translated in extractMaterial.
        bool     isSky;
        // FAR HERO PROTO (tasks/forge-hero-statics.md Phase 6): a shape of a `_herodist` model's MW MASTER (never in
        // the scene graph), captured like any near shape so the host can place it at far DL instances through the
        // near sorted-alpha path. Never emitted by the world draw lists, never aged out (see heroProtos()).
        bool     isProto;
        // FP1a first-person takeover: true for entries walked from the WorldController
        // armCamera root (the first-person arms/weapon subtree, rendered by MW in its
        // own post-z-clear scene with its own camera). FP entries are EXCLUDED from
        // every main-scene draw list (dispatch, caster re-emit, frustum fallback) and
        // drawn only by the host's dedicated FP pass under the arm camera's viewProj.
        bool     isFP;
        // Cell-grid eviction (engine-authoritative gone-signal). Tagged at capture from MW's
        // DataHandler: null => this entry belongs to the EXTERIOR (its owning cell is derived
        // from worldTransformD3D at sweep time); non-null => the interior Cell* it was captured
        // under. The sweep evicts any entry whose home cell has left MW's live grid — exterior:
        // |cell - centralGrid| > kCellGridRadius; interior: homeInteriorCell != currentInteriorCell.
        // This replaces the parent-chain climb / age rule with the grid MW itself streams on.
        const void* homeInteriorCell = nullptr;
        unsigned char srcBlend;   // D3DBLEND_* (sky source blend factor)
        unsigned char destBlend;  // D3DBLEND_* (sky dest blend factor)
        // SK2: subtree visit order within the skyRoot walk (0 = first child visited).
        // walk() descends skyRoot children in deterministic array order each frame, so this
        // == MW's back-to-front sky draw order (atmosphere dome → stars → sun → moons). The
        // Forge sky pass sorts its draw list by this so multiple alpha-blended shapes layer
        // correctly. Only meaningful for isSky entries; stale (but harmless) otherwise.
        uint16_t skyOrder;
        // SK3 cloud scroll: MW scrolls the cloud layer by rewriting the shape's UVs in the
        // mesh data every frame, but sky VBs ship to the host ONCE — without this the host
        // clouds freeze at their capture-time scroll position. skyBaseUV/skyBaseUVLast =
        // vertex 0 / last-vertex UV at upload (the baseline baked into the shipped VB);
        // skyUVOffset = live vertex-0 UV − baseline, refreshed by the per-frame sky walk and
        // shipped in SkyDrawWire.uvOffset (sky.vert adds it; wrap sampler handles the modulo).
        // skyBaseUVLast exists only for the one-shot uniformity check (MW is expected to
        // shift ALL verts by the same delta). Only meaningful for isSky entries; zero otherwise.
        float    skyBaseUV[2];
        float    skyBaseUVLast[2];
        float    skyUVOffset[2];
        // SK4 sky vertex-colour tracking: FNV-1a hash of the vertex-colour array at last
        // upload. MW rebakes sky vcols in place (cloud weather tint, star fade) without our
        // walk seeing a re-upload trigger — sky skips the revisionID rule because MW bumps
        // it EVERY frame (UV scroll). The per-frame sky walk hashes the live vcols of
        // vColSource==2 shapes (the only ones whose real vcol ships to the host) and
        // re-runs uploadEntry on mismatch, so tint changes ship as they happen (byte-
        // quantized colour interpolation → a few re-uploads/sec during transitions).
        // Only meaningful for isSky entries; zero otherwise.
        uint32_t skyVcolHash;
        // W10b UNDERWATER SKY UN-BLEND. MW applies one affine blend toward its authored
        // UnderwaterColor the instant the eye submerges —
        //     c' = c·(1 − w) + underwaterColor·w      (w = 0.85, uwCol = 12,30,37 / 255)
        // — to currentSkyColor and currentFogColor, and it rebakes EVERY sky shape's vertex
        // colours from those. So what the walk reads while submerged is already tinted, and the
        // host inherits the dim (F11 shows it in the DX9 baseline too, which is what proves the
        // dim is an input rather than anything the host does).
        //
        // It cannot be undone with one formula for all shapes: the atmosphere dome is a gradient
        // between fogColor and skyColor and inverts exactly, but the CLOUDS measured
        // cloud' = 0.90·sky' + 0.10, so the same inverse would drive them to 0.99 where the truth
        // is 0.44. Each shape has its own response and the engine does not tell us what it is.
        //
        // So it is MEASURED, per vertex per channel, at the crossing:
        //     a      = (v_above − v_under) / (sky_above − sky_under)
        //     v_out  = v_live + a · (sky_unblended − sky_live)
        // which keeps the sky LIVE underwater — a thunder flash still reaches the dome — where
        // simply re-shipping the pre-dive buffer would freeze it. `a` is assumed constant for the
        // duration of one dive; it is re-measured at every crossing.
        //
        // skyVcolAbove is the last above-water colour array (4 bytes/vert, PackedColor) and is
        // latched every above-water frame, so the reference is the sky one frame before the dive
        // rather than whenever the entry was captured. Only meaningful for isSky entries.
        std::vector<uint8_t> skyVcolAbove;
        std::vector<float>   skyVcolResp;    // 3 per vertex; valid only when skyRespValid
        bool                 skyRespValid;
        // Material (pointers into NI memory — valid for the session)
        IDirect3DTexture9* d3dTexture;  // null if no base texture
        // Terrain decal overlay (TexturingProperty maps[6] = DECAL_1): the second
        // land texture, blended over the base by the AlphaGrid in vertex-colour
        // alpha. Null for non-terrain / single-texture tiles. Drives the cache
        // terrain reflection's two-texture splat.
        IDirect3DTexture9* d3dOverlay;
        // DECAL_1 overlay source filename (SourceTexture::fileName), for resolving the
        // overlay to a Forge bindless slot. Null when no overlay. The D3D9 cache terrain
        // pass uses d3dOverlay above; the Forge path needs the name to upload/resolve.
        const char*        overlayTextureName;
        // Multi-map texturing (e.g. "Glow in the Dark" night windows): the base
        // map's DARK/DETAIL/GLOW siblings on the same NiTexturingProperty. Each is
        // null when absent; *UV is the cached UV set the map samples (clamped to
        // {0,1} — the VB carries at most a second UV set). The cache color pass
        // reconstructs the PPL fixed-function multi-stage blend from these
        // (MODULATE dark / MODULATE2X detail / ADD glow), matching the FFE JIT.
        // BUMP/GLOSS are env-map effects MW disables in fixed function — out of
        // scope; terrain DECAL_1 stays on d3dOverlay.
        IDirect3DTexture9* d3dDark;
        IDirect3DTexture9* d3dDetail;
        IDirect3DTexture9* d3dGlow;
        // Each map's true UV set (NI texCoordSet, clamped 0..3 — the FFE shader's
        // texcoordIndex is 2-bit and an FVF carries at most 4 sets). The cache color
        // pass sets each stage's texcoordIndex to these so a map samples its OWN set
        // (e.g. the "Glow in the Dark" detail map on set 2), matching PPL. Glow-mod
        // windows carry 3 UV sets: base(0), dark(1), detail(2).
        uint8_t baseUV, darkUV, detailUV, glowUV;
        // Each map's NiTexturingProperty::Map::clampMode, RAW (0 CLAMP_S_CLAMP_T, 1 CLAMP_S_WRAP_T,
        // 2 WRAP_S_CLAMP_T, 3 WRAP_S_WRAP_T). PER MAP, not per shape: a glow map can clamp while the
        // base map wraps. The Forge host used to ignore this entirely and sampled everything through
        // one anisotropic REPEAT sampler, so any mesh with UVs outside [0,1] that relied on CLAMP
        // tiled instead of holding its edge texel (the texture "kept going" past the artist's edge —
        // glaring on alpha-tested cutouts).
        //
        // These MUST default to 3 (WRAP_S_WRAP_T), and that is why they carry explicit initializers
        // while every field around them does not: entries are created by `g_cache[key]`, which
        // value-initializes, and a zeroed clampMode would read as CLAMP_S_CLAMP_T — the exact
        // OPPOSITE of MW's default. A shape with no texturing property would clamp instead of wrap.
        uint8_t baseClamp = 3, darkClamp = 3, detailClamp = 3, glowClamp = 3;
        // Non-skinned VB UV-set count: the highest UV set any present map uses + 1,
        // bounded by the mesh's set count and 4 (1 = ordinary single-UV geometry, the 99%
        // case). Shipped to the host, which sizes its own vertex layout from it. Skinned
        // entries keep uvSetCount=1.
        // (S5b: the derived vbStride/vbFVF went with the DX9 mirror they bound.)
        uint8_t  uvSetCount;
        const char*        textureName; // SourceTexture::fileName, null if none
        // Multi-map sibling source filenames (SourceTexture::fileName), for resolving the
        // dark/detail/glow maps to Forge bindless slots. Null when the map is absent. The
        // D3D9 cache color pass uses the d3d* textures above; the Forge path needs the names.
        const char*        darkTextureName;
        const char*        detailTextureName;
        const char*        glowTextureName;
        float alphaRef;
        bool  alphaTest;
        bool  blendEnable;
        // A NiFlipController is attached to this shape's NiTexturingProperty: the bound base
        // NiSourceTexture is swapped over time (flip-book animation — fires, water, magic VFX;
        // 135 controllers across 131 NIFs in a modded install, tools/nif-controller-census.csv).
        // The swap never touches NiGeometryData, so revisionID does NOT move and the material
        // re-extract that every other texture change rides is never triggered. Entries carrying
        // this flag get their bound texture re-read each frame they are visited
        // (refreshAnimatedTexture); everything else pays nothing.
        bool  texAnimated;
        // A NiAlphaController and/or NiMaterialColorController is attached to this shape's
        // NiMaterialProperty: the property's alpha / diffuse / ambient / emissive are rewritten
        // over time (enchanted-item pulse, magic VFX fades; 1018 alpha controllers across 145 NIFs
        // and 64 colour controllers across 50, tools/nif-controller-census.csv).
        //
        // Same failure as the flip-book case above, one property over: the controller writes the
        // PROPERTY, never NiGeometryData, so revisionID does not move and the revision-gated
        // material re-extract never fires. The entry keeps whatever alpha happened to be live at
        // capture, forever. Repro: pc_act_ar_dwelkynd.nif (the dwemer crystal), one controller,
        // one curve, 0.80 -> 0.00 -> 1.00 on a 5 s loop, rendered as a constant dull crystal.
        //
        // Entries carrying this flag re-read their material colours each frame they are visited
        // (refreshAnimatedMaterial); everything else pays one bool test. matAlpha and matDiffuse
        // already ride the PER-FRAME draw wire (renderprocess buildGeometryDrawLists -> the host's
        // per-instance buffer), so refreshing the cached value is the whole fix — no wire change,
        // no host change.
        bool  matAnimated;
        // Narrower than matAnimated: the NiMaterialProperty carries a NiAlphaController
        // specifically. Shipped to the host (kSkinFlagAlphaAnim) because it is what separates a
        // solid body that merely fades (Dagoth Ur — alpha pinned at 1.0 until his death dissolve)
        // from something authored translucent. matAnimated is the superset that also catches
        // NiMaterialColorController and only governs whether to re-read the material each frame.
        bool  alphaAnimated;
        // NiStencilProperty DRAW_BOTH: the shape is authored two-sided (window panes,
        // waterfalls, thin cloth) and MW draws it with culling OFF. Single-sided shapes
        // (no stencil / not DRAW_BOTH) MW draws CULL_BACK — the Forge alpha pass must
        // honour this so a solid alpha mesh (draped altar cloth) doesn't show its back/
        // interior faces through the front. Default false = single-sided (CULL_BACK).
        bool  twoSided;
        // STENCIL "FAKE HOLE" PORTAL role — 0 none, 1 MASK, 2 HULL. See IPC::kDrawPortalMask.
        //
        // Classified BY MECHANISM, never by node name (a node NAME is not a promise — the ShadowBox
        // prune ate candle bodies on exactly that reasoning). The two roles are:
        //   MASK  stencil enabled, testFunc ALWAYS, passAction REPLACE — "stamp the opening here,
        //         but only where this quad is actually VISIBLE". Its own depth test IS the gate.
        //   HULL  stencil enabled, testFunc EQUAL, AND an inherited NiZBufferProperty with the depth
        //         test OFF — "overwrite the occluder's depth, but only inside the stamp".
        //
        // The Z-test-off requirement is what keeps this narrow. TEST_EQUAL alone also matches the
        // Morrowind-Enhanced effect meshes (@_NIF/*, OJ/ME/stencils/*), which use the stencil for a
        // different trick entirely and depth-test normally; classifying those as hulls would hand
        // them a depth-ERASING draw they never asked for. Erasing depth is the whole mechanism, so
        // requiring the property that erases it is the honest test.
        //
        // Read from the ACCUMULATED propertyState, which is what makes it work at all: half the
        // family hangs the stencil (and the NiZBufferProperty) on an NiNode — dwrvgratepipe's
        // `StencilObject`, imp_gall_port_in's — with the real geometry as its children.
        uint8_t stencilRole;
        // The placed OBJECT this shape belongs to: the nearest ancestor owning a TES3 reference
        // (falling back to the topmost reachable ancestor). This is the grouping key that says
        // "these draws are one portal" — a portal's helpers and its content must leave the GPU-driven
        // indirect groups together and draw inline in role order.
        //
        // It has to be the OBJECT root, not the parent. The family nests every way there is:
        // comGravePit parks its mask under an NiCollisionSwitch one level BELOW its hull's parent;
        // dwrvgratepipe puts the mask at the root and the hull's geometry under `StencilObject`;
        // imp_gall_port_in scatters hull-roled shapes across a NiSwitchNode's OFF / INT-DAY
        // branches. A parent key splits every one of those into pieces, and a portal split in half
        // is a mask with no hull — the one composition that must never reach the host.
        //
        // Raw engine node used ONLY as an identity key — never dereferenced, so it needs no vtable
        // guard (unlike switchOwner/visOwner, which are read). Cleared by purgeAll all the same, so
        // a recycled address cannot silently group two unrelated objects across a cell change.
        const void* portalOwner = nullptr;
        // Material colours (RGBA) captured from the NI MaterialProperty on the
        // create/material-change path, for the cache-driven color pass
        // (Phase 0.5). Default to white diffuse/ambient, zero emissive when the
        // shape has no material. Depth/shadow ignore these.
        float matDiffuse[4];
        float matAmbient[4];
        float matEmissive[4];
        // Per-channel emissive-boost gain derived from this fixture's OWN light at capture
        // (see computeEmissiveGain). 1,1,1 = not a lit fixture / no boost. Applied by
        // emissiveForDraw(), NOT folded into matEmissive, so a capture-once material can
        // still pick up a re-derived gain: the draw list is rebuilt every frame.
        float emissiveGain[3];
        // FIXTURE GROUPING (see computeEmissiveGain / emisRederive). flux/area DOUBLE-COUNTS when a
        // fixture is several emissive shapes sharing one light: `light_de_lantern_02` is 8
        // alpha-blended glass facets plus a flame billboard, and each was dividing that light's FULL
        // flux by its own small area, so the smallest shape won hardest (glass k_eff 26, flame 402
        // against the paper-lantern reference's 2.2). A fixture is ONE emitter, so the AREA is summed
        // across the shapes that share one light AND one texture — the texture split is what keeps
        // "glass" and "flame" as separate emitters, which they physically are.
        //   emissiveGroup : (own light identity, texture name) key. 0 = ungrouped.
        //   emissiveArea  : this shape's OWN contribution, so eviction subtracts exactly what it added.
        //   emissiveFlux  : kEmissiveFlux * lightColour — the numerator, kept per member so every
        //                   member's gain can be re-derived when the group grows or shrinks.
        std::uint64_t emissiveGroup;
        float         emissiveArea;
        float         emissiveFlux[3];
        //   emissivePhys  : the PHYSICAL flux over kEmissiveFlux for this member's own light (12-17):
        //                   4pi * colour / q, the radiance an emitter of the measured area needs to carry
        //                   the far-tail intensity colour/q of MW's 1/(c + l d + q d^2). Same rule as the
        //                   far glow core (dlDrawGlowBillboards). Applied in emissiveForDraw when
        //                   g_emissivePhysical; 1 = no own light / no quadratic term. PER CHANNEL: it also
        //                   carries decoded/raw of the light colour, since the host lights the walls with
        //                   the sRGB-DECODED colour while emissiveFlux holds MW's raw bytes (the paper
        //                   emitted a whiter spectrum than the light it cast: G/R 0.57 vs 0.29).
        float         emissivePhys[3];
        //   emisOwnRetry  : walks left to find the own light of a LIGH fixture's glowing shape. Its
        //                   light joins the snapshot a frame after the mesh (last frame's lights on
        //                   the async path), and the pairing otherwise ran only at capture.
        std::uint8_t  emisOwnRetry;
        // Vertex colour usage. hasVertexColor: the mesh carries per-vertex colours
        // (filled into the non-skinned VB's DIFFUSE slot). vColSource: NI
        // VertexColorProperty::source — 0 ignore (vcol unused, constant material),
        // 1 emissive, 2 ambient+diffuse. The color pass uses vcol only when both say
        // so, else real material colours win (don't white-wash them).
        bool    hasVertexColor;
        uint8_t vColSource;
        // VERTEX-COLOUR SPLIT (host bit 7): the mesh's own "unoccluded" vertex colour — the 95th
        // percentile of each vertex's brightest channel, 0..1 display-referred (0 = none / not baked).
        // Ships in matAmbient.x on DiffAmb draws, where MW's routing never reads the material ambient.
        float   vcolRef;
        // Lifecycle
        uint64_t lastFrame;             // frame counter from most recent visit
        // FP0: frame stamp set by markSubtreeSuppressed on entries under a subtree the
        // engine has appCulled this frame (the inactive-POV player body). The offscreen
        // shadow-caster re-emit loop sweeps the whole cache with no appCulled knowledge
        // (walk() early-returns on culled nodes without touching entries), so without
        // this the freshly-culled 3rd-person body keeps rendering until the eviction
        // sweep. Consumers skip entries with suppressedFrame == currentFrame().
        uint64_t suppressedFrame;
        // Frame stamp set by markSubtreePlayer on everything hanging off the player's own scene
        // node (body parts AND held equipment). The Forge feed's park mode fires frame N's
        // geometry with frame N+1's camera; that is exactly right for a world that did not move,
        // and exactly wrong for the one object the camera is welded to — the body renders where
        // it WAS while the camera looks where it IS. The emit helpers use this stamp to record
        // which shipped transforms need the player's own motion added back at fire time.
        uint64_t playerFrame;
        // FP2: frame stamp set by the OFF-VIEW body walk (1st person, body posed by an MWSE mod) on
        // every shape of the player's hidden 3rd-person body. Such an entry ships only from
        // buildGeometryDrawLists' off-view tail, with the kDraw/kSkin/kMMDrawFlag OffView bits; every
        // ordinary emit path skips it, so it can never reach the main view.
        uint64_t offViewFrame = 0;
        // FP3: the player sees this part in their own view (everything but the head, the arms and what they hold), and which bones of
        // such a skinned part are arm or head bones (a robe's sleeves: moved out of sight).
        bool     offViewSeen = false;
        uint64_t offViewArmBones[2] = {};
        uint8_t  offViewArms = 0;            // which arms it moves with (1 left, 2 right, with what they hold)
        uint64_t offViewSideBones[2][2] = {};   // and of a skinned part, the bones of each
        // Nearest NiSwitchNode ancestor at capture (null for the overwhelming majority of
        // entries), plus the index of the switch child this shape hangs under. A NiSwitchNode
        // displays ONLY the child at switchIndex — Glow in the Dahrk's "NightDaySwitch" flips
        // between coincident OFF / ON / INT-DAY window variants that differ only in material
        // (ON/INT-DAY are emissive white, OFF is not).
        //
        // walk() honours switchIndex (it descends the active child only), but it is the ONLY
        // thing that did: ensureLive()'s first-sight capture off the engine classify feed does
        // not, and the eviction sweep's parentVerdict only asks whether the chain still reaches
        // a live root — an INACTIVE switch child is still fully parented, so a variant captured
        // while it was active never left the cache. Both variants then sat in the host's draw
        // list at identical transforms and the winner was decided by draw order, not by the flag
        // that is supposed to decide it (the day/night window glow bug: MW drew the lit variant,
        // we drew whichever landed last).
        //
        // switchOwner is a raw engine node, so it is vtable-validated before every deref (same
        // guard the eviction climb uses) and cleared by purgeAll.
        const void* switchOwner = nullptr;
        int         switchChild = -1;
        // Nearest ancestor (this shape included) that carries a NiVisController — the controller
        // that hides/shows a subtree by keying appCulled over time. Null for the overwhelming
        // majority of entries (1084 controllers across 264 NIFs).
        //
        // Same shape of bug as switchOwner, one flag over: when the controller hides the node,
        // walk() early-returns on the appCulled ancestor and the entry is simply never visited
        // again — nothing marks it gone. It stays fully parented, so the eviction sweep's chain
        // climb votes ALIVE; and a creature is a mover candidate, so the offscreen shadow-caster
        // re-emit loop ships it EVERY frame from the cache, independently of the visible set.
        // Result: dwarvenspecter.nif's death animation hides the body over the last 0.8 s of every
        // death (keys at 50.067 OFF / 50.933 ON / 51.933 OFF, stop 52.667) and MW swaps in the ash
        // pile, while the host keeps drawing the last pose until the cell is purged.
        //
        // Only nodes that THEMSELVES carry a NiVisController are tested. Plain appCulled is not
        // usable as the signal: MGE app-culls roots of its own (MW-ONLY-UI suppression, the FP1b
        // arm root) and the inactive-POV player body is app-culled while perfectly enabled. Binding
        // to a controller found inside the object's own NIF keeps all of that out by construction.
        // Nearest owner only, exactly like switchOwner — no vanilla mesh nests vis controllers.
        //
        // Raw engine node → vtable-validated before every deref, and cleared by purgeAll.
        const void* visOwner = nullptr;
        // A NIF-authored NiTextureEffect of type FOG_MAP in this shape's ancestry (the reactor's haze,
        // xpc_imp_furn_reactor.nif: MW draws a second SRCALPHA/INVSRCALPHA pass of the shape with the
        // effect's texture at a world-projected UV). Pinned in g_fogMapPins (cleared by purgeAll), so the
        // per-frame read of its world transform never chases a freed effect. Bound once at capture.
        const void* fogMap = nullptr;
        // MW's enchanted-item glow reaches this shape: the game's ONE shared enchant
        // NI::TextureEffect is attached to a node above it, so MW's own fixed-function renderer
        // lays the magicitem\caust00..31 caustic environment map over the item. The Forge path has
        // no NiTextureEffect support at all, so the effect was simply dropped and every enchanted
        // item rendered plain — while MW's correct version stayed suppressed at the reject gate.
        //
        // NOT captured — recomputed EVERY frame, from the effect's own affectedNodes list
        // (stampEnchantGlow). It has to be: this flag changes the moment an item is equipped,
        // dropped, or picked up, and none of those touch NiGeometryData, so the revisionID gate
        // that re-extracts materials would never fire (the capture-once trap that froze the
        // NiAlphaController fade — see matAnimated). Driving it top-down from the ONE effect also
        // costs nothing on the 99.99% of entries that never glow: they are never visited by it.
        bool  enchantGlow;
        // ...and the colour MW would tint that glow with: the item's enchantment's FIRST magic
        // effect's MGEF lighting RGB (Alteration violet, Restoration blue, Destruction red, ...).
        // Resolved per ITEM, top-down with enchantGlow, from the glow root's own TES3 object —
        // every attachment root turns out to own a reference ('CLONE thief_ring' -> CLOT
        // 'thief_ring'), so no engine detour is needed. See enchantcolor.h.
        //
        // Only meaningful while enchantGlow is set. Defaults to white, which is what an
        // unresolvable enchantment falls back to — an untinted glow rather than a black one.
        float enchantTint[3] = { 1.0f, 1.0f, 1.0f };
        // The GeometryData* this entry was built from. A NiTriShape address can be
        // recycled onto a NEW shape (cell transitions) while the entry survives —
        // with deferred eviction + the far-keep hysteresis that window is real, so
        // identity is checked on every visit: mismatch rebuilds from scratch (the
        // same recycled-key guard the host-side captureGeometry dedup uses).
        const void* dataPtr;
        // D3D row-major world transform for non-skinned objects (model-space VBs).
        // Cast to D3DXMATRIX* for use with D3DXMatrixMultiply.
        // Skinned objects are CPU-skinned to world-space; worldTransformD3D is unused for them.
        float worldTransformD3D[16];
        // ExactPos: the same translation composed in DOUBLE from the parent chain (see
        // exactpos.h). Set wherever worldTransformD3D is (captureWorld), so the two always
        // describe the same pose; the emitters ship (worldT - eye) instead of rounding twice.
        double worldT[3];
        // Skinned: each bone's exact composed translation, worldT(bone) + R_bone·(s_bone·offset.T)
        // — the double twin of bonePalette's rows 12..14, filled by buildBonePalette.
        std::vector<double> bonePaletteT;
    };

    // A PART'S TEXTURES ARE ITS NAMES (12-16, tasks/forge-device-recreation.md). The host loads every map by file
    // name (resolveCachedSlot); MW's D3D texture pointer only says whether MORROWIND has created its own copy, which
    // it does lazily, when it draws the object. After a device re-creation (a resolution change) it has drawn nothing
    // in the takeover, so every pointer is null: testing the pointer dropped NPC heads, necks, feet and upper arms as
    // "textureless collision proxies" (they live under the pick root), and multi-map stages lost their dark/glow maps.
    // A real collision proxy has no texture at all, name included.
    inline bool hasBaseTex(const CachedGeometry& e)   { return e.d3dTexture || e.textureName; }
    inline bool hasDarkTex(const CachedGeometry& e)   { return e.d3dDark || e.darkTextureName; }
    inline bool hasDetailTex(const CachedGeometry& e) { return e.d3dDetail || e.detailTextureName; }
    inline bool hasGlowTex(const CachedGeometry& e)   { return e.d3dGlow || e.glowTextureName; }
    inline bool isMultiMapTex(const CachedGeometry& e) {
        return hasDarkTex(e) || hasDetailTex(e) || hasGlowTex(e);
    }

    // Must be called once before onFrameReady, with the D3D9 device.
    void init(IDirect3DDevice9* device);

    // Called once per frame from renderStage0. Walks the scenegraph
    // from the two world roots, creates/updates VBs for new/changed geometry,
    // and evicts entries not seen this frame. dataHandler is the
    // TES3::DataHandler* (typed void* to avoid TES3 header deps).
    //
    // W1.5 active-cell gate: when gateRadius > 0, whole NiNode subtrees whose world
    // bound lies entirely beyond gateRadius of gateEye (xyz) are SKIPPED — MW's own
    // view-distance cull means nothing there can enter any drawn set, so refreshing
    // those entries is dead per-frame work (the Forge host draws the far world from
    // its own data). Callers must size gateRadius to cover the frustum's far CORNERS
    // (view-z far plane * slope factor), not just the view distance. gateRadius <= 0
    // (or null eye) disables the gate — the full-walk behavior is unchanged. Skipped
    // entries go stale but are kept by the eviction sweep's hysteresis (see .cpp)
    // so returning to an area doesn't re-capture/re-upload it.
    // W3 live-read at build: when liveDrawBuild is true the per-frame refresh walk is
    // SKIPPED — the classify-visible keys are freshened individually via ensureLive()
    // in buildFrustumVisibleSet (lazy capture on first sight), and a frame with no
    // classify result pulls the full walk in via ensureFullWalk(). Sky walk, eviction
    // sweep (age-rule on live frames) and heartbeat still run here every frame.
    void onFrameReady(void* dataHandler, const float* gateEye = nullptr, float gateRadius = 0.0f,
                      bool liveDrawBuild = false);

    // Drop EVERY cached entry, routing each key through the normal eviction channel so the
    // Forge feed releases the matching host mesh slots. Call on a cell teardown (load door,
    // teleport, save load): the cache keys on shape addresses and cannot otherwise tell that the
    // whole scene graph was destroyed, so old-cell entries survive into the new cell and get
    // emitted for a frame — the one-frame flash of the previous cell's objects/NPCs. Survivors
    // are re-captured lazily on first sight.
    void purgeAll();

    // KEEP THE LAST EXTERIOR across an interior hop (MGE_KEEP_EXTERIOR; renderprocess decides).
    // parkExterior moves every exterior entry (and its engine pin and fixture groups) out of the
    // cache, keeping its host slot, and is called just BEFORE purgeAll on the way in. restoreParked
    // runs just AFTER purgeAll on the way out: within 1.5 cells of the parked eye it moves the
    // entries MW reattached back and releases the rest; further away it releases them all.
    // releaseParked routes every parked key through the eviction channel (purgeAll's). Each returns
    // the entry count it acted on. Callers drain released keys before the next capture.
    uint32_t parkExterior(const float eye[3]);
    uint32_t restoreParked(void* dataHandler, const float eye[3]);
    uint32_t releaseParked(const char* why);

    // Arm the post-load residency window: a few frames of forced full-cell capture, so the whole
    // active cell (interior) / active-cell grid (exterior) is captured and host-resident before the
    // player can turn around. Without it the cache fills only from the engine's FRUSTUM-limited
    // classify set, so geometry behind the camera pops in (or lands as one build-time burst) on the
    // first rotation after a load. purgeAll() calls this itself; call it directly for a load that
    // does NOT purge — the very first evaluation, where there is no old cell to flush.
    void armPostLoadWalk();
    // Our loading screen is up: the post-load walk captures as fast as it can instead of a little per shown frame.
    void noteActorsUnloaded();   // a loading bar is up: the actors listed now may be gone after it
    void setLoadBoost(bool on);
    bool postLoadWalkPending();   // the walk armed by a load has frames left (any thread)

    // The same window for an exterior CROSSING (the grid slid; nothing was purged). The cells the old
    // centre's 3x3 already covered are resident, so the window walks only the cells outside it
    // (MGE_SCOPED_WALK=0: a full window, as a load gets). A window already open stays full.
    void armCrossingWalk(int oldGridX, int oldGridY);

    // Refresh (or lazily capture) ONE entry straight off its live NiTriShape*. Only
    // valid for keys the engine drew THIS frame (classify visible set) — that is what
    // guarantees the pointer is alive. Refreshes exactly the per-frame-varying fields
    // the draw paths read (worldTransformD3D, bonePalette, mirrored, lastFrame) plus
    // the revision-gated re-upload; on a cache miss it captures with root-derived
    // context (object/pick/landscape). Returns null if the shape has no model data or
    // capture failed. A no-op lookup on entries the full walk already stamped.
    const CachedGeometry* ensureLive(uint32_t key);

    // MAIN THREAD, worker idle, right before an overlapped produce kick: take every mover candidate's
    // pose (skinned bone palette + world, rigid world transform) NOW, while the scene graph is the one
    // MW is about to draw. The worker's ensureLive then reads these instead of the live nodes, which
    // MW's NEXT frame (sim/AI/animation) is already rewriting while the worker builds. Reading them
    // live is what turned the animated-dialogue head bob (written on MWSE's render event, reset by the
    // next animation update) into a violent shake in PARK only. Entries whose geometry revision
    // changed are left to the worker's live path (re-extract). Returns the count snapped.
    uint32_t snapshotMoverPoses();

    // Run the full refresh walk NOW if this frame hasn't run one — the fail-safe for
    // live-draw-build frames where no classify result exists (the frustum fallback
    // iterates the whole cache and needs current-frame freshness). Idempotent.
    void ensureFullWalk();

    // FP0: stamp suppressedFrame = currentFrame() on every cached TriBasedGeom entry in
    // the subtree rooted at avObject (a NI::AVObject*, passed as void* to keep NI deps
    // out of headers), traversing WITHOUT the appCulled early-out — the whole point is
    // marking a subtree the engine just culled. Derefs only the live node the caller
    // fetched from the engine THIS frame; never touches cached keys. Returns the number
    // of entries stamped. Called from onFrameReady for the player's inactive-POV body.
    uint32_t markSubtreeSuppressed(void* avObject);

    // The caustic texture MW's enchanted-item glow is showing THIS frame
    // (textures\magicitem\caust00..31.dds — the engine advances it itself), or null when nothing
    // in the scene is enchanted / the effect has not been created yet. The name is a live pointer
    // into the engine's NiSourceTexture, valid for the frame; the draw builder resolves it to a
    // bindless slot and ships that in the frame's lighting block. Set by onFrameReady's glow pass,
    // beside the CachedGeometry::enchantGlow stamps that say which shapes it applies to.
    const char* enchantGlowTexture();

    // A bound NIF fog map's state THIS frame (CachedGeometry::fogMap — pinned, so always safe to read):
    // MW's own world projection, refreshed every update (NiTextureEffect 0xD8 rows + 0xFC translation:
    // uv = row.xyz . P_world + row.w, ABSOLUTE world), the texture's file name and its clamp mode.
    void fogMapRead(const void* fx, float rows[2][4], unsigned& clamp, const char*& texture);

    // The WHOLE 32-frame caustic book (engine-owned filename pointers, valid for the session).
    // Returns the frame count and writes a generation that bumps whenever MW reallocates the book,
    // so the caller can warm every frame's bindless slot ONCE rather than per frame. Warming is what
    // removes the load-time flicker: resolving only the frame MW is currently showing first-sights
    // each of the 32 separately as the animation plays, and each first sight is a slot that samples
    // empty until its DDS upload lands. Count 0 = the effect has not been created yet.
    int enchantGlowBook(const char* const*& out, uint32_t& generation);

    // MW-ONLY-UI world suppression. Drives appCulled on MW's world roots so the ENGINE stops
    // traversing them (Phase 2 stopped MGE drawing, but MW still walked the graph and issued
    // every draw for the proxy to reject). Applied in onFrameReady AFTER our capture walks.
    //
    // INDEPENDENT BITS, not a ladder. A cumulative ladder cannot attribute a symptom to a root:
    // "smoke vanished at level 2" only ever implied pick, because level 2 culled landscape AND
    // pick together. Each root must be switchable alone for the observation to mean anything.
    //
    // Suppressing a root also removes the blended DIPs captureAlphaDraw consumes from it (that
    // content reaches the host ONLY via MW actually issuing the draw). Weather/VFX/projectile/
    // spell roots are worldRoot siblings and are never suppressed.
    enum SuppressBits { kSuppressLand = 1, kSuppressPick = 2, kSuppressObjects = 4 };
    void applyWorldSuppression(int mask);
    // The mask currently APPLIED to the engine's roots (not the requested one). Consumers that
    // walk those roots themselves must consult this and bypass the root's appCulled flag, or they
    // read an empty scene — see SceneGraph::runWalk.
    int  worldSuppressionApplied();
    // Clear every flag we set. Called at the UI transition and at Present: the roots are shared
    // with MW's off-screen targets (local map), which must never render culled.
    void restoreWorldSuppression();
    // The local-map camera's scene root: culled while a tile is bound, MW's tile click draws nothing.
    void cullMapRoot(bool cull);

    const std::unordered_map<uint32_t, CachedGeometry>& cache();

    // Keys whose cached entry passes the offscreen shadow-caster PRE-DISTANCE mover filter
    // (skinned / multimap head / rigid LIVE — everything the Forge feed's offscreen re-emit loop
    // in buildGeometryDrawLists would consider before the per-frame distance cull). Maintained
    // incrementally at capture / reclassify / evict, so that loop iterates ~dozens of candidate
    // movers instead of scanning the WHOLE cache every frame (the fixed ~1ms tail probe pinned to
    // the full-map walk). Superset of what any want-flags admit — the consumer still applies the
    // per-frame distance / visible-set / suppressedFrame / want-flag checks unchanged.
    const std::unordered_set<uint32_t>& moverCandidates();

    // Sky / first-person membership sets — the same incremental-maintenance pattern as
    // moverCandidates, for the OTHER two full-cache scans the Forge feed used to pay every
    // frame (buildSkyDrawList's main + [sk-diag] loops, buildFPFrame's gather). Maintained
    // at capture / reclassify / evict alongside the mover set; every per-frame filter
    // (lastFrame freshness, host slot, classification re-check) stays with the consumer.
    // Invariant: both sets ⊆ keys(cache()).
    const std::unordered_set<uint32_t>& skyKeys();
    // Far hero protos (tasks/forge-hero-statics.md Phase 6): the BLENDED shapes of every model distant land bakes
    // as a hero (hero_anim.data ordinals with a blended subset; path from nifmap.txt), loaded from MW's NIF cache
    // and captured on the main thread by onFrameReady. `local` = the shape in NIF-ROOT space (D3D row-major, the
    // root's own transform excluded: a reference overwrites it). `ordinal` = the DL static index. Keys are in
    // cache() with isProto set whenever the list is non-empty.
    // Phase 7: a LIVE model (hero_anim.data LIVE record: keyframes / billboards) publishes EVERY shape, posed on MW's
    // clock each frame, on the path the near dispatch would give it (`kind`); a billboard shape's `local` is its
    // local under the node PRE-SCALED by the node's root-space scale, `bbNode` the node's root-space position (the
    // host faces it per copy). `blended` = Route C (a blended multi-map shape).
    enum HeroProtoKind : uint8_t { kHeroProtoAlpha = 0, kHeroProtoOpaque = 1, kHeroProtoMultiMap = 2 };
    struct HeroProto {
        uint32_t key; uint32_t ordinal; float local[16];
        uint8_t  kind = kHeroProtoAlpha; bool blended = true; bool billboard = false; float bbNode[3] = {};
        uint8_t  lodGroup = 0;   // IPC::kHeroLodGroupShift: the anchor node (a billboard's LOD follows its geometry)
    };
    const std::vector<HeroProto>& heroProtos();
    void refreshHeroes(void* dataHandler);   // main thread, at the main menu, where no world frame does it
    const std::unordered_set<uint32_t>& fpKeys();
    // FP2: this frame's OFF-VIEW body shapes (the hidden 1st-person body, walked only while an MWSE
    // mod poses it), in walk order. Rebuilt every frame; empty in 3rd person, with no posing mod,
    // or with MGE_FP2_BODY=0. Every key's entry carries offViewFrame == currentFrame().
    const std::vector<uint32_t>& offViewBodyKeys();
    // Where that body stands (world) and which way it faces, from the last walk that found it; false = never.
    bool offViewBodyFrame(float pos[3], float fwd[2], float shoulder[2][3]);

    // Keys carrying a stencil "fake hole" PORTAL role (CachedGeometry::stencilRole). Same
    // incremental-maintenance pattern as the sets above, and by far the smallest of them: the whole
    // 40k-NIF install holds ~50 shapes that really drive the stencil buffer. The Forge feed reads it
    // once per draw-list build to work out which PLACED OBJECTS are portals (an object needs BOTH a
    // mask and a hull to qualify) before it can tell a portal MEMBER from an ordinary static.
    // Invariant: ⊆ keys(cache()).
    const std::unordered_set<uint32_t>& portalRoleKeys();

    // Near-eye PLAIN-STATIC shadow-caster keys, rebuilt each eviction sweep (30-frame cadence).
    // Movers re-emit offscreen via moverCandidates(); a plain static (lantern, wall fixture) is
    // not a mover candidate, so without this its host caster record is never seeded until it is
    // drawn once — a fixture behind the camera on first cell load casts no shadow until looked at.
    // The Forge feed's offscreen re-emit iterates this set and re-applies the precise per-frame
    // filter (distance / visible-set / suppressedFrame / MM / collision-proxy). A distance-culled
    // snapshot, not a ⊆-maintained set — cleared+rebuilt wholesale each sweep. Stale keys are
    // harmless (the consumer guards with cache().find).
    const std::vector<uint32_t>& nearStaticCasters();

    // Near-eye ALPHA (blended alpha-over cutout) shadow-caster keys, same snapshot discipline as
    // nearStaticCasters(). Blended fixtures (lanterns/banners/foliage) cast via the host alpha
    // shadow path, which is fed by the VISIBLE alpha draw list — so an off-screen blended fixture
    // casts nothing until looked at. The Forge feed re-emits these into alphaCands so their caster
    // records seed regardless of view. Distance-culled snapshot; stale keys guarded by cache().find.
    const std::vector<uint32_t>& nearAlphaCasters();

    // Frames elapsed since the eviction sweep last ran (0 on a sweep frame). Build-spike
    // observability: tests whether build spikes align with the ~30-frame sweep cadence.
    uint32_t framesSinceEvictSweep();

    // Stamp playerFrame = currentFrame() on every cached shape under the player's scene node —
    // body parts and held equipment alike. Same walker and same contract as
    // markSubtreeSuppressed: touches only entries that already exist, derefs nothing but the
    // child arrays. Returns the number stamped.
    uint32_t markSubtreePlayer(void* avObject);

    // The player scene node's world translation right now. This is the ORIGIN the body moves
    // with, not its bound centre — a bound centre also shifts when the pose changes (arms out),
    // which would feed animation noise into a correction that only wants locomotion.
    // False if there is no player node yet (menus, load). Exact (ExactPos::worldT) under the
    // rigid ExactPos mode, the stored float translation widened otherwise.
    bool playerRootOrigin(double out[3]);
    // ...plus the node's world rotation x scale as a pos*M 3x3 (row-major, the upper-left of
    // buildD3DFromTransform). A 3rd-person mouse turn YAWS this node; the park-lag correction needs
    // that as much as the translation.
    bool playerRootXform(double t[3], float m[9]);

    // "The engine did not draw this shape this frame — is it merely off-screen, or is it GONE?"
    // The same vtable-validated parent climb the eviction sweep votes with, asked on demand at the
    // point of use instead of once per 30-frame sweep. FALSE only on a confirmed detach or a
    // disabled reference; every ambiguous state answers TRUE, because a false answer stops geometry
    // being drawn. The offscreen shadow-caster re-emit is the caller: eviction cadence is the right
    // speed for reclaiming memory and slots, and far too slow for a thing you can see.
    bool attachedNow(uint32_t key);

    // First-sight capture budget. setCaptureBudget(-1) = unlimited (the default);
    // setCaptureBudget(n >= 0) lets ensureLive() do at most n first-sight lazy captures
    // before deferring the rest (returns null — the classify set regenerates every frame,
    // so a deferred key re-arrives and captures next frame; a 1-frame delay, never a loss).
    // NEVER gates the refresh path — pose/palette freshness of cached entries is
    // correctness. Each call also resets the deferred counter; captureDeferredLastBuild()
    // reads how many first-sight keys were deferred since the last setCaptureBudget call.
    void setCaptureBudget(int budget);
    uint32_t captureDeferredLastBuild();
    // Diagnostic: "shape <- parent .. reference-root world=(x,y,z) r=R" for a key. Only for a key
    // from THIS frame's classify set (live by construction); never for a stored key.
    void describeKey(uint32_t key, char* buf, size_t n);

    // Statics near/far handover: every reference root MW holds in its LOADED exterior cells — the
    // children of each cell's own static/pick roots — as (placement origin, grid of the cell it is
    // FILED under). A reference can stand outside that cell, which is why the host needs this and
    // not just the loaded mask. Returns a signature of the set (cells, roots, child counts); `out`
    // is filled only when `fill` is true, so the per-frame change test costs no list.
    struct HeldRef { float x, y, z; int cellX, cellY; };
    std::uint64_t heldRefs(void* dataHandler, bool fill, std::vector<HeldRef>& out);

    // Running first-sight lazy-capture count for the current cache frame (reset by
    // onFrameReady). Snapshot before/after a build loop to count captures-this-build.
    uint32_t liveCaptureCount();

    // Drain the keys the eviction sweep dropped since the last call (objects that left the world
    // within a cell — picked up, despawned, disabled). The Forge feed maps each to its host mesh
    // slot and ships a release sentinel so the host forgets the slot's shadow-caster record.
    // Moves the internal list into `out` and clears it (so each key is delivered exactly once).
    void takeEvictedKeys(std::vector<uint32_t>& out);

    // The cache's frame counter (incremented by each onFrameReady). Eviction is a
    // periodic sweep, not per-frame, so consumers that scan the WHOLE cache must
    // treat entries with lastFrame != currentFrame() as stale (not in the scene this
    // frame). Consumers driven by a current-frame visible set don't need this.
    uint64_t currentFrame();

    // The emissive triple a draw should ship: matEmissive times emissiveGain times g_emissiveScale.
    // Every Forge draw-list builder goes through this so the boost has exactly one definition; the
    // DX9 baseline path reads matEmissive directly and stays vanilla (it is the A/B reference).
    // `out` receives 3 floats.
    // Writes the 3-channel emissive GAIN (post-cap, post-scale) — NOT matEmissive * gain. The
    // product must be formed on the HOST, after decodeAuthored(), or the ratio gets
    // exponentiated by the sRGB decode. See the definition for the measured numbers.
    void emissiveForDraw(const CachedGeometry& e, float* outGain);

    // LIVE emissive level (dev panel slider). Rides HERE rather than in kEmissiveFlux because the
    // per-entry gain is computed once at cache-fill: a constant needs a rebuild plus a full re-walk,
    // this needs neither. 1.0 = the reference paper lantern at k_eff 2.2; **2.05 = the measured 4.5**.
    // ⚠ Pair it with g_expStat = p90 — see the definition for the measured reason (one lantern can be
    // 69% of a frame's light energy in 0.23% of its area, and a frame-mean meter will chase it).
    extern float g_emissiveScale;

    // LIVE ceiling on k_eff. **DEFAULT 0 = OFF**, and it stays off: it was a band-aid for flux
    // double-counting, which the fixture GROUPING (see EmisGroup in the .cpp) fixed properly — the
    // glass shade fell k_eff 26.05 -> 3.26 by itself. Left in as a safety valve for a mod that ships a
    // one-triangle emissive sliver with a light inside it. Hue-preserving (one scalar over all three
    // channels; per-channel clipping snaps R:G:B and reads as hot cream).
    // ⚠ Check `grpArea`/`pieces` in the [emissive] log before using it — pieces=1 on a fixture that
    // plainly has many means the GROUPING is broken, and clamping would only hide that again.
    extern float g_emissiveMaxK;

    // LIVE: fixture emissive at the PHYSICAL flux of its own light (emissivePhys), default ON (12-17).
    // OFF = the 07-16 constant-flux model (kEmissiveFlux, radius not an input), for A/B.
    extern bool g_emissivePhysical;

    // Vertex buffer format used by the reflection-moon shapes below (and, until S5b, by
    // each CachedGeometry's DX9 mirror VB).
    // D3DFVF_XYZ | D3DFVF_NORMAL | D3DFVF_DIFFUSE | D3DFVF_TEX1
    // Layout: float3 pos, float3 normal, DWORD color(0xFFFFFFFF), float2 uv
    static constexpr unsigned int kVBStride = 36;
    static constexpr unsigned int kVBFVF    = 0x152; // XYZ|NORMAL|DIFFUSE|TEX1

    // S5b: kVBStridePos / kVBFVFBase sized the multi-map mirror VB, and kSkinnedVBStride +
    // skinnedDecl() described the skinned one. Both mirrors are gone; uvSetCount is shipped
    // to the host, which sizes its own layout.

    // Palette bound for the FORGE path, which packs bones contiguously (mgeHost64 skinPackNext) and
    // so has no per-part stride to bust. A census of this install's meshes -- 47401 NIFs, 3394
    // skinned -- tops out at 94 bones (TR's dreugh queen), with authoring spikes at exactly 32 and
    // 64; 128 clears all of it.
    //
    // This was 32, matching MAX_BONES in "XE Common.fx", and it silently deleted 350 skinned meshes
    // (10.3%), nixhound.nif at 48 among them. That was survivable in the DX9 era for a reason worth
    // remembering: skinnedUnsupported only meant "the cache will not accelerate this", and MW's own
    // draw still rendered the creature. S4 suppressed MW's draws, which turned the same guard into
    // a creature that does not exist. A cap shared with a fallback path is not the same cap once
    // the fallback is gone.
    static constexpr unsigned int kMaxBones = 128;

    // NOTE: the DX9 effect path cannot follow this up — "XE Common.fx" declares boneMatrices[32]
    // and vs_3_0 has only 256 constant registers. It clamps locally at its own SetMatrixArray
    // (ffeshader.cpp); it draws nothing under the seam, but the palette upload still runs.

    // ---- Reflection moon support -------------------------------------------------
    // One drawable billboard shape of a moon (its Shadow Node cutout or Moon Node disc),
    // materialized from the live scene graph so the water reflection can draw moons that
    // are up but outside the main-camera frustum (recordSky only captures what the main
    // view drew). VB/IB are in kVBFVF/kVBStride layout (matches the sky StatVertIn).
    struct MoonShapeDraw {
        IDirect3DVertexBuffer9* vb;       // kVBFVF, kVBStride
        IDirect3DIndexBuffer9*  ib;       // D3DFMT_INDEX16 triangle list
        IDirect3DTexture9*      texture;  // base map (null draws skipped by caller)
        unsigned int vertCount;
        unsigned int triCount;
        unsigned char srcBlend;           // D3DBLEND_* (translated from NiAlphaProperty)
        unsigned char destBlend;          // D3DBLEND_*
        bool  isMoonShadow;               // dark-side cutout (destBlend == INVSRCALPHA)
        float worldTransform[16];         // D3D row-major model->world
    };

    // Materialize the drawable shapes (Shadow Node + Moon Node, up to 2) of the moon
    // rooted at moonRoot (a NI::Node*, passed as void* to keep NI deps out of headers).
    // Returns 0 when the moon's root node is app-culled (down/hidden by phase — the
    // engine's own "is this moon up" oracle) or has no drawable shape; else the shape
    // count, shadow-cutout first. The VB/IB are owned by an internal per-NiGeometry
    // cache (created once, vertex data refreshed each call).
    // Where the sky stood when its shapes were last captured (its own root, not the camera). False = never walked.
    bool skyRootAt(float out[3]);
    int buildMoonDrawList(void* moonRoot, MoonShapeDraw out[2]);

    // MOONLIGHT P1 (tasks/forge-moonlight.md). Reads one TES3::Moon (MWBridge::moonObject) as MW
    // placed it this frame: dir = unit vector toward the drawn disc (bound centre minus the sky
    // root's world translation; z up), phase 0..7 (0 new, 4 full), red = moonIsRed, shown = neither
    // the moon root nor its disc node is app-culled. Offsets from MWSE TES3Moon.h: sgNode 0x0,
    // sgMoonNode 0x4, moonIsRed 0x4A, phase 0x4C. False (shown = false) when unreadable.
    struct MoonState { float dir[3]; int phase; bool red; bool shown; };
    bool readMoon(void* moon, MoonState& out);

    // Reverse map: IDirect3DTexture9* → SourceTexture::fileName.
    // DORMANT — the reverse map is currently unpopulated (the per-frame rebuild was
    // removed as unused; see scenegraph_geometry_cache.cpp). Always returns null until
    // a consumer repopulates it incrementally from extractMaterial.
    const char* resolveTextureName(IDirect3DTexture9* tex);
    // `name` (from resolveTextureName) hangs under Morrowind's snow node (1) or its storm node (2: blizzard, ash, blight); 0 = neither.
    int weatherTextureKind(const char* name);

    // Engine references on the classify set, so a first-sight key stays alive for the async build that
    // reads it (see the .cpp). All three are MAIN-thread only. pinVisibleShapes: at the classify
    // hand-off (replaces the previous unadopted pins). adoptVisiblePins: when a produce job is kicked.
    // releaseAdoptedPins: once that job has been waited.
    void pinVisibleShapes(void* const* shapes, int count);
    void adoptVisiblePins();
    void releaseAdoptedPins();

    // The host mirrors Morrowind: names (interned, SourceTexture::fileName spelling) whose LAST
    // Morrowind D3D texture was destroyed since the previous call — Morrowind has let go of that file,
    // so the host may too. Delivered once each. Only names the reverse map ever registered appear.
    void takeDroppedTextureNames(std::vector<const char*>& out);
    // Morrowind still holds a D3D texture registered under this interned name (a name dropped and
    // re-created before the feed drained it must not be released).
    bool textureNameLive(const char* interned);

    // ---- FP particle billboarding (torch flame, enchant sparks) --------------------
    // buildFPParticleQuads (run during the first-person walk) billboards each FP particle
    // system's live particles against the arm camera into camera-facing quads. MW's particle
    // renderer does this at draw time; under FP suppression that never runs, and visitGeometry
    // captured only particle CENTERS (a degenerate mesh). The client's buildFPFrame appends
    // these quads to the shared captured-alpha VB/IB and emits kAlphaSlotCaptured FP alpha
    // items. Vert data is IPC::GeomVertexWire[]; index data is uint16[] (rebased per system to
    // 0 at vertexBase). See tasks/forge-fp-particles.md.
    struct FPParticleRec {
        uint32_t vertexBase;   // first vertex in fpParticleVerts()
        uint32_t vertexCount;
        uint32_t indexBase;    // first index in fpParticleIndices()
        uint32_t indexCount;
        IDirect3DTexture9* texture;   // base map GPU texture (resolve to a bindless slot)
        uint32_t srcBlend;            // D3DBLEND_* (from NiAlphaProperty)
        uint32_t destBlend;           // D3DBLEND_*
        float    matEmissive[3];      // NiMaterialProperty emissive (flame glow; smoke = 0)
    };
    const void* fpParticleVerts(uint32_t& countOut);    // GeomVertexWire[countOut]
    const void* fpParticleIndices(uint32_t& countOut);  // uint16[countOut]
    const std::vector<FPParticleRec>& fpParticleRecs();

}
