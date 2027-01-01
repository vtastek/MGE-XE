#include "../support/xespaths.h"
#include "mge_se_prelude.h"

#include "NIAmbientLight.h"
#include "NIAVObject.h"
#include "NIGeometry.h"
#include "NIGeometryData.h"
#include "NINode.h"
#include "NISwitchNode.h"
#include "NIBillboardNode.h"
#include "NICamera.h"
#include "NIProperty.h"
#include "NIRTTIDefines.h"
#include "NISourceTexture.h"
#include "NIDX8TextureData.h"
#include "NITriBasedGeometry.h"
#include "NIParticles.h"
#include "NIParticleSystemController.h"
#include "NIColor.h"
#include "NITriBasedGeometryData.h"
#include "NISkinInstance.h"
#include "NIUVController.h"
#include "NIFlipController.h"
#include "NITextureEffect.h"

#include "configuration.h"
#include "datahandler_view.h"
#include "enchantcolor.h"
#include "mge_tracy.h"
#include "mwbridge.h"
#include "proxydx/d3d8texture.h"
#include "proxydx/devicelock.h"
#include "scenegraph.h"
#include "scenegraph_geometry_cache.h"
#include "worldcontroller_view.h"
#include "renderprocess.h"
#include "distantland.h"   // DistantLand::mwWorldSuppress (MW-ONLY-UI suppression level)
#include "exactpos.h"
#include "ipc/geomwire.h"
#include "support/log.h"

#include <atomic>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace MGE::GeometryCache {

    namespace {

        IDirect3DDevice9* g_device          = nullptr;
        uint64_t          g_frame          = 0;
        // Set while walking the landscape (terrain) root so visitGeometry can tag
        // entries (CachedGeometry::isLandscape). Terrain is excluded from the
        // cache color pass — it stays on the distant-land path.
        bool              g_walkingLandscape = false;
        // Set while walking worldPickObjectRoot so visitGeometry can tag entries
        // (CachedGeometry::isPickRoot) — that root is outside the engine's world-camera
        // occlusion classify; the Stage 2 engine-set cull keeps these via frustum.
        bool              g_walkingPick = false;
        // Set while walking skyRoot (SK1 sky takeover) so visitGeometry tags entries
        // (CachedGeometry::isSky) and forces a per-frame re-upload — the dome's vertex-colour
        // gradient changes every frame (sun angle / weather) without bumping revisionID.
        bool              g_walkingSky = false;
        // Vertex-colour routing rule (extractMaterial): true = MW's (a colour array drives diffuse
        // and its alpha, property or not), false = the pre-12-05 property-driven rule. Startup env
        // MGE_VCOL_MW=0 picks the old one; read once, no per-frame cost.
        bool vcolMWRule() {
            static const bool on = [] {
                char v[8] = {};
                const bool off = GetEnvironmentVariableA("MGE_VCOL_MW", v, sizeof(v)) > 0 && v[0] == '0';
                LOG::logline(">> [vcol] vertex-colour rule: %s", off ? "PROPERTY-DRIVEN (MGE_VCOL_MW=0)" : "MW (colour array drives diffuse + alpha)");
                return !off;
            }();
            return on;
        }
        // Set while walking the WorldController armCamera root (FP1a first-person
        // takeover) so visitGeometry tags entries (CachedGeometry::isFP). The FP walk
        // is exempt from the active-cell gate (the arm subtree rides the camera) and
        // bypasses the ROOT's own app-cull flag (FP1b forces it culled to suppress
        // MW's own arm draws while the capture must keep running).
        bool              g_walkingFP = false;
        // FP2: set while walking the hidden 1st-person body (onFrameReady, after the FP walk). Every
        // shape visited is stamped offViewFrame and listed in g_offViewBodyKeys, in walk order.
        bool                  g_walkingOffViewBody = false;
        std::vector<uint32_t> g_offViewBodyKeys;
        float                 g_offViewBodyAt[5] = {};   // where it stands, which way it faces (offViewBodyFrame)
        bool                  g_offViewBodyKnown = false;
        float                 g_offViewShoulder[2][3] = {};   // left, right
        // The body is LIVE (posed by an MWSE mod) this frame: its own AnimationData clock moved within
        // the last kOffViewLiveFrames. Decided in the FP0 block, read by the body walk.
        bool                  g_offViewBodyLive = false;
        // FP particle systems (torch flame, enchant sparks) met during the FP walk. NiParticles
        // reach visitGeometry (they ARE NiTriBasedGeom in MW RTTI) but capture only as degenerate
        // particle-center meshes; collected here instead so buildFPParticleQuads can billboard
        // them against the arm camera. Cleared at each FP walk start; pointers are live only for
        // the remainder of the frame's build. See tasks/forge-fp-particles.md.
        std::vector<NI::Particles*> g_fpParticleSystems;
        // Billboarded FP-particle quads built by buildFPParticleQuads, shipped by the client's
        // buildFPFrame as FP captured-alpha geometry. Reused frame-to-frame. g_fpPartRecs is one
        // record per particle system (its vertex/index range + texture + blend).
        std::vector<IPC::GeomVertexWire>  g_fpPartVerts;
        std::vector<std::uint16_t>        g_fpPartIndices;
        std::vector<FPParticleRec>        g_fpPartRecs;
        // SK2: monotonic counter assigned to each isSky entry's skyOrder during the skyRoot
        // walk (reset to 0 at the start of each sky walk). Encodes back-to-front subtree order
        // so the Forge sky pass can sort its alpha-blended draws (dome → stars → sun → moons).
        uint16_t          g_skyVisitCounter = 0;

        // NiAlphaProperty blend-function index (Gamebryo order) -> D3DBLEND. Defined with the
        // moon support below; forward-declared so extractMaterial can translate sky blend modes.
        D3DBLEND niBlendToD3D(unsigned int ni);

        // NiAlphaProperty (testFunc, testRef) -> the ONE predicate the host implements: keep a
        // fragment iff `alpha >= alphaRef` (a2c.h.fsl, depthonly*.frag, multimap*.frag all share
        // it, and the Z-prepass/colour CMP_EQUAL parity depends on them agreeing). MW's test is a
        // full D3D comparison function, so the property has to be TRANSLATED, not copied.
        //
        // GREATER is the whole point. `a > R` and `a >= R+1` select the same texels for 8-bit
        // source alpha, so GREATER is exactly representable — but only if the +1 is applied.
        // Skipping it is invisible at any R >= 1 (a 1/255 shift in the cutout threshold) and
        // TOTAL at R == 0: `a >= 0` is always true, so the test evaporates and a cutout card
        // renders as a solid quad. `GREATER 0` — "discard only the fully transparent texels" — is
        // an ordinary authoring idiom, not an edge case: a census of 43977 meshes
        // (tools/nif-alpharef-census.py) finds 661 properties using it, 55 of them unblended and
        // so landing on the OPAQUE path. in_cave_plant00.nif is one (a loose override that
        // retunes vanilla's 0x00ED BLEND to 0x12EC TESTREF); MGE's own OAAB market stalls and
        // grass are others.
        //
        // This is the same rule renderprocess.cpp:6339 already applies on the captured-alpha path
        // (`rs->alphaFunc == D3DCMP_GREATER ? 1 : 0`), which reads the live D3D8 device state. It
        // was simply never carried across to the scene-graph PROPERTY path. Gamebryo's test-func
        // enum is D3DCMP-1, so the two are the same list read from different sources.
        //
        // Everything else collapses to "no test" (0). ALWAYS genuinely means that. LESS / EQUAL /
        // LEQUAL / NOTEQUAL are not one-sided thresholds and cannot be expressed here at all —
        // today they are silently run as GEQUAL, which INVERTS what LESS asked for; drawing the
        // whole surface is the honest failure. 54 properties across the census, none of them
        // unblended. NEVER (draw nothing) is unrepresentable for the same reason and unattested.
        float niAlphaTestRef(unsigned short flags, unsigned char testRef) {
            if ((flags & NI::AlphaProperty::TEST_ENABLE_MASK) == 0) { return 0.0f; }
            const unsigned func = (flags & NI::AlphaProperty::TEST_FUNC_MASK)
                                >> NI::AlphaProperty::TEST_FUNC_POS;
            switch (func) {
            case 4:  // TEST_GREATER      keep a > R   ==  keep a >= R+1 (8-bit alpha)
                return (testRef >= 255) ? 1.0f : (float)(testRef + 1) / 255.0f;
            case 6:  // TEST_GREATEREQUAL keep a >= R  ==  the host predicate verbatim
                return (float)testRef / 255.0f;
            default: // ALWAYS, and the four we cannot express
                return 0.0f;
            }
        }
        uint32_t          g_uploadedThisFrame  = 0;
        uint64_t          g_uploadedInterval   = 0; // cumulative over log interval
        uint32_t          g_walkSerial         = 0; // ++ per onFrameReady (reship-streak probe)
        // Phase 0 diagnostic: null-bone influence accounting (the suspected NPC
        // "explosion" source — a null SkinInstance::bones[b] currently falls back
        // to identity, parking influenced verts at the model/cell origin).
        uint32_t          g_nullBoneHitsInterval  = 0; // total null bones seen / interval
        uint32_t          g_nullBonePartsInterval = 0; // distinct parts with >=1 null bone
        const char*       g_nullBoneSampleTex     = nullptr; // a sample part's texture

        std::unordered_map<uint32_t, CachedGeometry>      g_cache;
        // Offscreen shadow-caster candidate keys — the subset of g_cache whose entry passes the
        // pre-distance mover filter (skinned / multimap head / rigid LIVE). Maintained incrementally
        // (updateDerivedMembership at capture/reclassify; erased at every g_cache erase/clear) so the
        // Forge feed's offscreen re-emit loop iterates this instead of scanning the whole cache each
        // frame. Exposed via moverCandidates(). Invariant: g_moverCandidates ⊆ keys(g_cache).
        std::unordered_set<uint32_t>                      g_moverCandidates;
        // Sky / FP membership sets (same pattern as g_moverCandidates): buildSkyDrawList and
        // buildFPFrame iterate these instead of scanning the whole cache each frame. Maintained
        // by updateDerivedMembership + the same erase sites as the mover set. ⊆ keys(g_cache).
        std::unordered_set<uint32_t>                      g_skyKeys;
        std::unordered_set<uint32_t>                      g_fpKeys;
        // Keys whose entry hangs under a NiSwitchNode (see CachedGeometry::switchOwner). Tiny —
        // only glow-mod windows and similar variant meshes qualify — so the per-frame "is your
        // branch still the displayed one?" pass iterates this instead of the whole cache. Same
        // maintenance contract as the sets above. ⊆ keys(g_cache).
        std::unordered_set<uint32_t>                      g_switchKeys;
        // Keys whose entry hangs under a NiVisController-bearing node (see CachedGeometry::
        // visOwner). Tiny — creatures with hide/show death or transform animations, magic VFX — so
        // the per-frame "has your owner been hidden?" pass iterates this instead of the whole
        // cache. Same maintenance contract as the sets above. ⊆ keys(g_cache).
        std::unordered_set<uint32_t>                      g_visKeys;
        // Keys whose entry carries a stencil PORTAL role (see CachedGeometry::stencilRole). Tinier
        // than any set above — 141 stencil shapes exist across the whole 40k-NIF install, of which
        // this rule keeps the ~50 that really drive the buffer — so the per-frame "which objects are
        // portals?" pass iterates this instead of the cache. Same maintenance contract. ⊆ keys(g_cache).
        std::unordered_set<uint32_t>                      g_portalRoleKeys;
        // Keys stamped enchantGlow LAST frame, so the next frame's pass can clear them before it
        // re-stamps. Unlike the sets above this is NOT membership derived from capture — it is a
        // per-frame undo list, rebuilt from scratch every frame from the engine's own affected-node
        // list. That is why it needs no maintenance at the eviction / purge / ensureLive-drop sites
        // the others do: a key whose entry has gone simply misses on find(), and the very next
        // frame's rebuild drops it. Typically a handful of entries (the items you are carrying).
        std::unordered_set<uint32_t>                      g_glowKeys;
        // The caustic frame the enchant effect is showing this frame (NiSourceTexture::fileName,
        // engine-owned, re-read every frame because MW advances the flip itself). Null = nothing
        // enchanted on screen / the effect has not been created yet.
        const char*                                       g_enchantGlowTex = nullptr;
        // The WHOLE 32-frame caustic book (engine-owned NiSourceTexture::fileName pointers), plus a
        // generation that bumps whenever it is (re)collected. The draw builder warms every frame's
        // bindless slot off this instead of resolving only the one frame MW happens to be showing —
        // see the flicker note in refreshEnchantGlow.
        std::vector<const char*>                          g_enchantBook;
        uint32_t                                          g_enchantBookGen = 0;
        // Per-item glow tint, memoized by the effect's attachment root (an item's enchantment is
        // fixed while attached). Bounded by the number of enchanted items in play — single digits.
        std::unordered_map<const void*, std::array<float, 3>> g_glowTint;
        // Near-eye PLAIN-STATIC shadow-caster keys, rebuilt each eviction sweep (30-frame cadence)
        // by collecting kept entries near the eye. The mover set above re-emits offscreen skinned/
        // MM/rigid-LIVE casters every frame; a plain static (lantern, wall fixture) is NOT a mover
        // candidate, so on first cell load a fixture behind the camera has no host caster record and
        // casts nothing until it enters the frustum once. The Forge feed's offscreen re-emit loop
        // iterates this set (instead of scanning the whole cache) so those records seed regardless
        // of view direction. Superset of what the feed emits (the feed re-applies the precise
        // per-frame filter); stale keys are harmless (the feed guards with cacheMap.find).
        // NOT ⊆-maintained like the sets above — it is a distance-culled snapshot, so it is
        // cleared+rebuilt wholesale each sweep and simply cleared on purgeAll.
        std::vector<uint32_t>                             g_nearStaticCasters;
        // Near-eye ALPHA (blended cutout) shadow-caster keys — the same snapshot as above but for
        // alpha-OVER blended geometry (lanterns/banners/foliage). These cast via the host's alpha
        // shadow path (refreshCasterRecord alphaCaster=true), fed by the VISIBLE alpha draw list —
        // so an off-screen blended fixture (a lantern behind the camera) casts nothing until looked
        // at (the reported "lantern shadow completes on rotate"). The Forge feed re-emits these into
        // alphaCands so their caster records seed regardless of view. Same lifetime as above.
        std::vector<uint32_t>                             g_nearAlphaCasters;
        // STRONG reference to every cached NiTriShape, keyed exactly like g_cache.
        //
        // The cache KEY IS THE RAW ADDRESS of the shape, and ensureLive() dereferences that address
        // (geom->getModelData()) BEFORE it can validate anything — so if the engine freed the shape
        // while we still hold the key, that deref is a use-after-free. It is not defendable at the
        // deref site: you cannot ask a dangling pointer whether it is dangling. (Crash 2026-07-13:
        // loading a save tore down the scene; the offscreen near-actor re-emit path ensureLive()d the
        // now-freed keys still sitting in the cache. The old guard reasoned "near ⇒ alive", which is a
        // proximity argument, not a liveness one — a teardown frees near and far alike.)
        //
        // So make the pointer genuinely valid instead: hold an actual engine reference for exactly as
        // long as we cache the key. NI::Pointer is RAII (claim on assign, DecRef in the dtor), so the
        // shape cannot be destroyed under us, and every later deref of a cached key is sound BY
        // CONSTRUCTION. The ref is taken in visitGeometry — the one capture point, reached only from
        // the walk or ensureLive's lazy capture, where the shape is provably alive because we are
        // reading it right then.
        //
        // It also retires the recycled-address hazard: an address cannot be handed to a NEW shape
        // while we still own a reference to the old one. The dataPtr identity guards stay as
        // belt-and-braces (a live setModelData swap still needs them).
        std::unordered_map<uint32_t, NI::Pointer<NI::TriBasedGeometry>> g_geomRefs;
        // GEOMETRY DEDUP 1b-1 (tasks/forge-geometry-dedup.md): the content hash per SOURCE mesh, so a
        // repeat instance aliases its block (RenderProcess::captureAliasKnown) without the wire build,
        // the hash, or (skinned) the weight inversion. The key holds everything that shapes the wire
        // bytes: the source arrays (data, skin), their revision and counts, the kind, and the
        // per-instance inputs (`variant`: base UV set or UV-set count, plus the vcol routing bit).
        // Sky (unblended vcol), landscape (unique per patch) and uvAnim parts (shared UV arrays) never
        // enter it. The strong refs pin the addresses — a freed NiTriShapeData cannot recycle into a
        // live key, as with g_geomRefs. Cleared at purgeAll and wholesale past kSourceMemoCap: a SUM
        // bound on what it keeps alive. MGE_GEOM_MEMO=0 turns it off.
        struct SourceKey {
            uint32_t data, skin, vc, tc;
            uint16_t rev;
            uint8_t  kind, variant;
            bool operator==(const SourceKey& o) const {
                return data == o.data && skin == o.skin && vc == o.vc && tc == o.tc && rev == o.rev
                    && kind == o.kind && variant == o.variant;
            }
        };
        struct SourceKeyHash {
            size_t operator()(const SourceKey& k) const {
                return (size_t)(k.data * 0x9E3779B1u) ^ k.skin ^ (k.vc << 7) ^ (k.tc << 13)
                     ^ ((uint32_t)k.rev << 17) ^ ((uint32_t)k.kind << 27) ^ ((uint32_t)k.variant << 21);
            }
        };
        struct MemoEntry {
            uint64_t                 hash;
            NI::Pointer<NI::Object>  dataRef, skinRef;
        };
        std::unordered_map<SourceKey, MemoEntry, SourceKeyHash> g_sourceMemo;
        constexpr size_t kSourceMemoCap = 16384;

        bool geomMemoOn() {
            static const bool on = [] {
                const char* e = std::getenv("MGE_GEOM_MEMO");
                return !(e && e[0] == '0');
            }();
            return on;
        }

        // A memo hit that aliased (or found the part already shipped): the caller skips its build.
        bool memoAlias(const SourceKey& sk, uint32_t key) {
            auto it = g_sourceMemo.find(sk);
            return it != g_sourceMemo.end()
                && RenderProcess::captureAliasKnown(sk.kind, key, sk.rev, sk.data, sk.vc, sk.tc * 3u,
                                                    it->second.hash);
        }

        // After a capture: keep the hash the dedup computed (0 = it did not hash this part).
        void memoStore(const SourceKey& sk, uint64_t hash, NI::Object* data, NI::Object* skin) {
            if (!hash) return;
            if (g_sourceMemo.size() >= kSourceMemoCap) g_sourceMemo.clear();
            g_sourceMemo[sk] = MemoEntry{ hash, data, skin };
        }
        // Keys evicted by the sweep since the last drain (object left the world within a cell).
        // The Forge feed drains these each frame (takeEvictedKeys) to release the matching host
        // mesh slot so its shadow-caster record stops ghosting. Only the "genuinely gone" sweep
        // eviction feeds this — NOT the identity-mismatch rebuild (that reuses the same key/slot).
        std::vector<uint32_t>                             g_evictedKeys;
        // Character-subtree verdict per NiNode* (walk()'s "does any direct child carry
        // a skin" look-ahead). The scan is O(children) RTTI checks per node PER FRAME
        // and character assemblies essentially never change, so the verdict is computed
        // once on first sight and cached. Cleared at every eviction sweep, which bounds
        // both staleness (a node GAINING a skinned child later) and pointer recycling
        // (freed NiNode address reused) to kEvictSweepInterval frames — and the only
        // consumer of the flag is dynamicHint, a distance-fade/VB heuristic that
        // self-heals via the per-frame transform compare (movement forces hint=4).
        std::unordered_map<uint32_t, bool>                g_charNodeVerdict;
        // Deferred eviction: entries not visited by the walk used to be evicted EVERY
        // frame — a full traversal of the (scattered, ~10k-entry) map per frame just to
        // find stale entries. Stale entries are harmless between sweeps: nothing draws
        // them (all draw paths consume current-frame visible sets or filter on
        // lastFrame == g_frame), they only hold memory/VBs a little longer. The sweep
        // now runs every kEvictSweepInterval frames.
        constexpr uint64_t kEvictSweepInterval = 30;
        // Parent-chain eviction. NOTE: this replaced a REFCOUNT test that did not work — recorded
        // here because the failure is the interesting part. The refcount premise was "a parented
        // shape is held by its parent's child list, so unlinking leaves us the sole holder at
        // refCount == 1". In practice MW keeps a SECOND reference to a removed object's shape
        // (rc stayed 2 on entries the walk proved gone), so the signal never once fired: 20 sweeps
        // logged `evicted=0 byRef=0` while `walk=GONE ref=ALIVE` ran ~344/sweep. Eviction silently
        // degraded to the kFarKeepFrames age rule alone, which is the "picked-up clutter keeps its
        // shadow for ~3.6s, but re-appears instantly" asymmetry, and left ~14k entries (each
        // holding a strong NI::Pointer) resident far longer than the walk rule did.
        //
        // Reachability is the property we actually care about, and it is directly observable:
        // climb NIAVObject::parentNode (0x18) and see whether the chain still terminates at one of
        // MW's live roots. A lingering reference cannot mask that. O(depth) — a handful of derefs
        // per entry per sweep, nothing like a full walk, so the spike stays dead.
        //
        // CAVEATS, both real:
        //  - parentNode is a RAW back-pointer. Sound only under the NI convention that a dying
        //    parent detaches its children (nulling the field); our strong ref protects the shape
        //    itself, NOT its ancestors.
        //  - Sky entries hang off skyRoot, which is found on demand (findSkyRoot) and not tracked
        //    here, so their chain would end at an "unknown" root and read as GONE. isSky entries
        //    are therefore excluded and fall back to the age rule.
        // The kEvictValidateSweeps window below cross-checks every verdict against the walk oracle;
        // `walk=KEEP parent=GONE` is the dangerous direction and must stay 0.
        //
        // The walk-based "visitable but unvisited = gone" rule is precise but costs a FULL graph
        // walk on every sweep frame (~6.6ms over 12.5k entries) — amortised in the [gc] average to
        // a harmless-looking 0.22ms, but on the wire a ~7ms main-thread hitch 3x/second (Tracy:
        // walksappear.png). The parent-chain test gets the same answer without traversing anything.
        //
        // g_evictByParentChain = A/B escape hatch back to the walk rule. While
        // g_evictSweepNo < kEvictValidateSweeps the sweep still forces the walk and CROSS-CHECKS the
        // two verdicts into [evict-cmp] lines; "walk=KEEP parent=GONE" is the dangerous direction
        // (would evict a live object) and must be zero before the validation window is retired.
        // Non-recovering freeze reported 2026-07-20: ROOT CAUSE FOUND, and it is NOT eviction. The
        // bisect (g_evictByParentChain off = original forced-walk path, no eviction bursts) STILL
        // froze, which exonerated the verdict change. The real culprit is the produce finish-gate:
        // waitFinishGate() was the one unbounded wait in the pipeline (every IPC wait caps at
        // MaxWait=60s), and drainPendingIfFull parks the WORKER on it mid-build — any missed
        // openFinishGate() wedged forever with zero log. Fixed in renderprocess.cpp by bounding that
        // wait (500ms) + logging "[gate] finish-gate WEDGED ... in '<who>'". The earlier "wrong
        // waiter drains the completion" theory was wrong: finishAndCopy already skips a second
        // renderSceneFinish on the early-finished path.
        // 2026-07-20: perf win RE-ENABLED (parentChain=true, forceWalk=false) with the ROOT-CAUSE
        // FIX finally in place. The two earlier freezes on this flip were BOTH downstream of the
        // eviction verdict, not the verdict itself:
        //   1. Raw flip froze on a DANGLING parentNode deref (we hold a ref on each cached leaf but
        //      not its parent; a freed detached subtree left stale heap under p->parentNode). FIXED
        //      by the isLiveNode() vtable guard in the sweep block (engine-informed, MWSE vtable
        //      addresses, no disasm) — the instrumented probe measured ~87% of the cache dangling
        //      (vtBad) yet countMs~1ms, proving the climb itself is cheap.
        //   2. Instrumented flip then froze on the RELEASE FLOOD: with no forced re-stamp, orphaned
        //      far cells age out en masse (512/sweep), and each host-slot release rode the BLOCKING
        //      present-time geometry RPC (measured 517 parts = 5.5ms, backlog blew the 32MB staging
        //      cap). FIXED in renderprocess.cpp: releases now queue and drain a bounded
        //      kMaxReleasesPerFlush per present (safe because host slots are monotonic/never reused),
        //      so mass eviction can never flood the RPC again. Watch >> [release] draining.
        // The instrumentation (isLiveNode guard, 250ms climb watchdog, >> [evict-climb] line) stays.
        // Escape hatch back to the known-good walk rule: false / true.
        // CELL-GRID EVICTION (2026-07-21) — the engine-authoritative gone-signal that replaces
        // BOTH the parent-chain climb (froze) and the age rule (LEAKED: a 9999-speed flight
        // captured tens of thousands of far meshes the sweep never shed → host draw set grew to
        // 16k survivors / GBs). MW streams exterior cells in a fixed 3x3 active / 5x5 background
        // grid centered on DataHandler::centralGrid (see cellgrid overlays); each cache entry is
        // tagged with its home cell at capture, and a cell that leaves the grid evicts its entries.
        // O(entries) int compares, no walk (kills the 6.6ms spike), bounded to <=25 cells no matter
        // the speed (leak is structurally impossible). When ON it OWNS eviction; g_evictByParentChain
        // is the A/B escape hatch back to the (leaking) parent-chain path. Interior <-> exterior and
        // door/teleport transitions stay handled by renderprocess's purgeAll (g_cellEpoch); this
        // fills the gap those miss: continuous EXTERIOR grid-shift.
        bool               g_evictByCellGrid    = true;
        constexpr int      kCellGridRadius      = 2;      // match MW's 5x5 background-load ring
        constexpr float    kCellSize            = 8192.0f; // MW exterior cell size (world units)
        // Home-cell capture context: MW's current interior Cell* (null in exterior), refreshed once
        // per frame at onFrameReady entry and stamped onto every entry captured this frame.
        const void*        g_captureInteriorCell = nullptr;
        bool               g_evictByParentChain = true;
        bool               g_evictForceWalk     = false;  // bisect knob; false = the perf win
        constexpr unsigned kEvictValidateSweeps = 20;
        // Ancestor-climb bound. MW object subtrees are shallow (single digits); exceeding this means
        // an unexpected/cyclic graph, so the verdict is "unknown" and the age rule decides.
        constexpr int      kMaxParentDepth      = 24;
        unsigned           g_evictSweepNo       = 0;
        unsigned           g_evictDisagreeWalkGone   = 0;  // walk=GONE parent=ALIVE (retention only)
        unsigned           g_evictDisagreeGraphGone  = 0;  // walk=KEEP parent=GONE (DANGEROUS)
        // W1.5 active-cell gate (see onFrameReady's header comment). g_gateThisFrame
        // arms the walk's subtree skip for the current frame only; g_gateEye/
        // g_gateRadius persist across ungated frames (menus, the renderDepth
        // fallback) so the eviction hysteresis below keeps working there — the
        // player can't move while the gate is down, so the last gated eye is valid.
        bool     g_gateThisFrame = false;
        float    g_gateEye[3]    = {};
        float    g_gateRadius    = 0.0f;
        // Eviction hysteresis: a stale entry BEYOND the gate radius was most likely
        // just skipped by the gate (not removed from the scene), so it is kept — no
        // re-capture/re-upload churn when the player returns. Bounded by age: far
        // entries untouched this long are evicted anyway (frees VBs of genuinely
        // unloaded far cells; they re-capture only if the area is ever revisited).
        constexpr uint64_t kFarKeepFrames = 600;
        // DETACH despawn signal (the ghost-shadow / lingering-sword fix). kFarKeepFrames is a
        // FAR-entry hysteresis, but under cell-grid eviction it became the only within-cell despawn
        // rule too — so a picked-up object kept its host shadow-caster record for the full 600
        // frames (~3.6s at 165fps), and repeated drop/pickup stacked one ghost per cycle.
        // parentVerdict already answers "despawned?" unambiguously and immediately (a removed
        // object's shape is left with a detached parent chain); it was just gated behind the age
        // rule. The sweep now climbs every in-grid entry and evicts a detached chain on the spot.
        // Entries that are merely off-screen (or freshly stamped) are still PARENTED and survive
        // the climb, so the 360deg-turn re-capture churn the age rule protects against cannot come
        // back. See the sweep for why no distance or staleness pre-filter is applied.
        // W3 live-read at build: on Forge-owned frames the per-frame refresh walk is
        // SKIPPED entirely — buildFrustumVisibleSet freshens exactly the classify-
        // visible keys via ensureLive() (live NiTriShape reads + lazy capture on first
        // sight) and calls ensureFullWalk() on frames with no classify. State below
        // tracks whether the walk ran this frame (eviction rule + deferred walk) and
        // the per-frame root pointers (capture context + deferred walk).
        uint64_t  g_walkRanFrame = 0;      // frame stamp of the last full refresh walk
        NI::Node* g_objRoot  = nullptr;
        NI::Node* g_pickRoot = nullptr;

        // MW-ONLY-UI world suppression: the level currently APPLIED to the engine's roots, so the
        // flags can be restored exactly (and only when they were ours to set). 0 = nothing culled.
        int g_worldSuppressApplied = 0;
        NI::Node* g_landRoot = nullptr;
        uint32_t  g_liveRefreshThisFrame = 0;
        uint32_t  g_liveCaptureThisFrame = 0;
        // Post-load residency window: frames of forced full-cell capture remaining after a cell
        // transition. Armed by armPostLoadWalk (from purgeAll, and from the first-eval load which
        // does not purge); counted down in onFrameReady. Two shapes, one counter:
        //   INTERIOR (bug #2 re-entry) — DEEP bypassCull walk of obj+pick, gate off. Gives a door
        //     transition the same full-cell capture a fresh save-load gets for free, so off-screen
        //     fixtures (the lantern) cast at once.
        //   EXTERIOR (behind-camera pop-in) — a plain gated refresh walk. Under the Forge seam the
        //     per-frame refresh walk is skipped (liveDrawBuild), so the cache is populated purely by
        //     ensureLive off the engine's FRUSTUM-limited classify set: geometry behind the camera is
        //     never captured, so it is never host-resident either. Benign in steady state (the cache
        //     accumulates the full grid as you look around, and cell-grid eviction keeps it), but
        //     right after a purge the cache is empty — turn 180 and several thousand first-sight keys
        //     arrive in one build (a rotation hitch inside the capture grace window, a ~30-frame
        //     pop-in trickle past it). One walk per window frame front-loads the whole active-cell
        //     grid into the load hitch instead.
        int       g_postPurgeCaptureFrames = 0;
        constexpr int kPostPurgeCaptureFrames = 12;   // ~1 eviction-sweep window; interiors are small
        // Exteriors need a longer window than interiors: MW background-loads the 5x5 grid over
        // several frames after a transition, so a 12-frame window can close before the neighbour
        // cells even exist — and on the arm frame itself g_gateEye may still be the OLD cell's eye
        // (which the later frames self-correct). This is the MINIMUM window; the capture budget
        // below extends it until the cell is actually resident, so the number only has to cover the
        // late-arriving cells, not the capture volume.
        constexpr int kPostLoadWalkFramesExterior = 30;
        // Per-frame first-sight capture cap for the window walk, and the hard ceiling on how long
        // the window may stay open waiting for the budget to finish. 256/frame clears a ~13k
        // exterior grid in ~51 frames (~0.3s at 165fps) — far inside the 600-frame capture grace,
        // and far inside the time it takes a player to physically turn around. The ceiling only
        // exists so a pathological scene cannot hold the window open indefinitely.
        constexpr int kPostLoadCaptureBudget   = 256;
        constexpr int kPostLoadCaptureBoost    = 2048;   // while nobody sees the frames (setLoadBoost)
        std::atomic<bool> g_loadBoost{ false }, g_walkPending{ false };
        constexpr int kPostLoadWalkFramesMax   = 180;
        // Armed ONLY around the window walk (disarmed immediately after, so the sky/FP walks later
        // in the same frame are never gated). -1 = unlimited, >= 0 = captures still allowed.
        int       g_windowCaptureBudget   = -1;
        // HERO SCROLL PHASE (Phase 6b, IPC::heroScrollPhase): every BLENDED shape of a hero master, by geometry key,
        // with its authored UVs — recorded while refreshHeroProtos captures them (g_capturingHeroProto). A near clone
        // matching one is a ghostfence / lava-crust layer: its MW controller and its shipped track take the reference's
        // origin phase, and its UVs are the master's. g_heroPhased counts the clones rewritten.
        bool                         g_capturingHeroProto = false;
        std::unordered_map<uint64_t, std::vector<std::vector<float>>> g_heroLayers;   // geometry key -> authored UV arrays
        uint32_t                     g_heroPhased = 0;
        // LIVE HERO CLOCK (Phase 7): the far copies of a live model (keyframed planets) are posed from its MW MASTER,
        // whose controllers keep the AUTHORED phase; a near clone may carry its own (MW stamps clones at load, as the
        // UV controllers showed in 6b), and one model has one master pose per frame, so no per-instance phase is
        // possible far. The near clone takes the master's instead: every non-UV controller of the clone's reference
        // tree gets its master counterpart's phase/startTime (parallel walk; the UV layers keep 6b's origin phase).
        // g_heroLiveData: a live master shape's geometry DATA (clones share it) -> that master's root.
        std::unordered_map<const void*, NI::Node*> g_heroLiveData;
        uint32_t                     g_heroLiveAligned = 0;
        void heroCopyClock(NI::AVObject* clone, NI::AVObject* master, bool root = false) {
            if (!clone || !master) { return; }
            // Below the reference root the two trees must be the SAME tree (MW may hang extra children on a clone):
            // a node whose name differs from its master counterpart ends the walk down that branch.
            if (!root) {
                const char* cn = clone->name;
                const char* mn = master->name;
                if ((cn == nullptr) != (mn == nullptr) || (cn && std::strcmp(cn, mn) != 0)) { return; }
            }
            NI::TimeController* c = clone->controllers.get();
            NI::TimeController* m = master->controllers.get();
            for (; c && m; c = c->nextController.get(), m = m->nextController.get()) {
                if (*reinterpret_cast<void**>(c) != *reinterpret_cast<void**>(m)) { break; }   // not the same chain
                if (c->isInstanceOfType(NI::RTTIStaticPtr::NiUVController)) { continue; }      // 6b owns the UV phase
                c->phase = m->phase;
                c->startTime = m->startTime;
            }
            if (clone->isInstanceOfType(NI::RTTIStaticPtr::NiNode) && master->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
                auto* cn = static_cast<NI::Node*>(clone);
                auto* mn = static_cast<NI::Node*>(master);
                const size_t n = std::min(cn->children.getEndIndex(), mn->children.getEndIndex());
                for (size_t i = 0; i < n; ++i) { heroCopyClock(cn->children.at(i).get(), mn->children.at(i).get()); }
            }
        }
        // A near shape of a live model: align its whole reference to the master's clock (idempotent, so every
        // first-sight capture of one of its shapes may run it).
        void heroAlignLiveClone(NI::TriBasedGeometry* geom, const void* data) {
            auto hit = g_heroLiveData.find(data);
            if (hit == g_heroLiveData.end()) { return; }
            for (NI::AVObject* a = geom; a; a = a->parentNode) {
                if (!a->getTes3Reference(false)) { continue; }
                heroCopyClock(a, hit->second, /*root=*/true);
                ++g_heroLiveAligned;
                return;
            }
        }
        uint32_t  g_windowCaptureDeferred = 0;   // first-sight keys the budget turned away this frame
        // RESUMABLE WINDOW WALK (MGE_WALK_RESUME, default on). The budget only gated captures: every
        // window frame still traversed the whole grid and refreshed every cached shape (~7 ms on an
        // exterior return, 64 frames of it). Instead the window walks the world roots' CHILDREN (the
        // cell roots) itself, and stops the moment the budget is spent:
        //  - g_winStopAtBudget arms walk()'s early return; g_winStopped reports that it fired.
        //  - g_winCursor is the cell root the last frame stopped in. A POINTER, not an index: the
        //    child arrays change while cells stream. Gone = restart from the first child.
        //  - g_winDone holds the roots finished without a stop. Once capture is done, the trailing
        //    frames visit only roots not in it (late background-loaded cells).
        // Only a frame that visited EVERY root without a stop may stamp g_walkRanFrame (the frustum
        // fallback and the sweep trust that stamp to mean "every reachable entry is fresh").
        int       g_walkResume            = -1;  // -1 = env not read yet
        bool      g_winStopAtBudget       = false;
        bool      g_winStopped            = false;
        uint64_t  g_winDeferFrame         = 0;   // frame whose window walk stopped at the budget
        const void* g_winCursor           = nullptr;
        std::unordered_set<const void*> g_winDone;
        struct WinUnit { NI::AVObject* root; uint8_t kind; };   // kind: 0 obj, 1 pick, 2 land
        std::vector<WinUnit> g_winUnits;    // this frame's unit list (scratch)
        uint32_t  g_winUnitsWalked        = 0;   // receipt: units walked over the window
        uint32_t  g_winRecheck            = 0;   // round-robin index of the trailing re-walk
        constexpr uint32_t kWindowVisitBudget = 2048;   // shapes visited per window frame (~1.5 ms)
        // KEEP THE LAST EXTERIOR across an interior hop (MGE_KEEP_EXTERIOR, default on; the decision
        // lives in renderprocess checkCellEpochAndPurge). MW keeps the exterior loaded while the
        // player is inside, so its entries are still valid on the way out: they wait here instead of
        // being purged and re-captured. Parked entries are OUT of g_cache and every derived set, so
        // no emit path or sweep can see them inside, but their host slots stay (no g_evictedKeys, no
        // releaseEntry) and their pins stay (no address can recycle while parked).
        std::unordered_map<uint32_t, CachedGeometry>                    g_parked;
        std::unordered_map<uint32_t, NI::Pointer<NI::TriBasedGeometry>> g_parkedRefs;
        float     g_parkEye[3]            = {};
        uint32_t  g_parkResighted         = 0;   // parked keys re-captured while parked (the player)
        std::vector<uint32_t> g_parkDropped;   // receipt: keys the last restore released

        constexpr float kParkRestoreDist  = 12288.0f;   // 1.5 cells: "the same exterior"
        uint32_t  g_deepDisabledSkips     = 0;   // DISABLED reference subtrees the deep walk refused
        uint32_t  g_deepDisabledShapes    = 0;   // shapes under them (the refusal's collateral)
        int       g_postLoadFramesUsed    = 0;   // frames the current window has actually consumed
        // CROSSING scope (armCrossingWalk): the window walks only the loaded cells outside the old
        // centre's 3x3 instead of the whole gated grid. Off for loads (purge/first eval), which have
        // no resident cells to skip.
        bool      g_postLoadScoped        = false;
        int       g_scopeOldGX = 0, g_scopeOldGY = 0;
        uint32_t  g_scopedCellsLast       = 0;   // receipt: new cells the last scoped frame walked
        uint32_t  g_scopedFullFallback    = 0;   // receipt: scoped frames that fell back to the full walk
        uint32_t  g_scopedRootExtra       = 0;   // receipt: world-root children that are no 3x3 cell's root
        // [postload-walk] observability, sampled at arm time and reported once when the window
        // closes (once per cell transition — not a hot path).
        bool      g_postLoadInterior      = false;
        int       g_postLoadFramesArmed   = 0;
        uint32_t  g_postLoadCacheAtArm    = 0;
        uint64_t  g_postLoadCapturesAtArm = 0;
        // Monotonic count of first-sight captures (walk AND ensureLive — they share one insertion
        // point), so a window can report exactly how many entries it brought in.
        uint64_t  g_captureTotal = 0;
        // First-sight capture budget (see setCaptureBudget in the header). -1 = unlimited;
        // >= 0 = remaining first-sight lazy captures ensureLive may still do before deferring.
        int       g_captureBudget   = -1;
        uint32_t  g_captureDeferred = 0;   // first-sight keys deferred since last setCaptureBudget
        // Frame stamp of the last eviction sweep, for framesSinceEvictSweep() (build-spike
        // vs sweep-cadence alignment test).
        uint64_t  g_lastSweepFrame  = 0;
        // Per-phase walk timing (QPC), logged every kGcHeartbeatFrames frames as
        // ">> [gc] ..." — the walk is on the dense-city serial chain, so its cost is
        // tracked with the same always-on heartbeat discipline as [hb]/[forge-hb].
        struct GcAccum { double obj, pick, land, sky, evict, visited, gateSkip, live, cap, kept, detach; uint64_t n; };
        GcAccum           g_gcAccum = {};
        constexpr uint64_t kGcHeartbeatFrames = 300;
        // Per-frame gate observability, accumulated into the [gc] heartbeat:
        // entries actually visited vs whole subtrees the gate skipped.
        uint32_t          g_visitedThisFrame  = 0;
        uint32_t          g_gateSkipsThisFrame = 0;
        // Reverse map GPU texture -> SourceTexture::fileName, for resolveTextureName().
        // AT3 captured-alpha consumer: populated INCREMENTALLY (never per-frame) from
        // extractMaterial (base/dark/detail/glow/overlay maps of every cached shape) AND from
        // walk()'s NiGeometry branch (NiParticles, which never reach extractMaterial). The
        // client's captureAlphaDraw resolves rs.texture (a proxy realTexture pointer, identical
        // to getDX9Texture) -> the source name -> a bindless slot. insert_or_assign so a
        // recycled NiTriShape*/GPU-texture pointer self-corrects to the current name.
        //
        // TWO HAZARDS, both closed here, both of which only became reachable in practice once
        // flip books started feeding this map hundreds of short-lived VFX textures:
        //
        // 1. THREADING. registerTextureName runs on the PRODUCE WORKER (ensureLive ->
        //    extractMaterial / refreshAnimatedTexture) while resolveTextureName is read from MAIN
        //    (captureAlphaDraw, every captured blended DIP). An insert that rehashes frees the
        //    bucket array under main's find -> garbage `const char*` or an outright AV. This is
        //    the exact race that corrupted the heap once already on the sibling residency map
        //    (g_texSlot / g_texResidencyMx in renderprocess.cpp); this map was simply missed.
        //    Uncontended, and reads are memoized per frame, so the lock is noise.
        //
        // 2. LIFETIME. The map keys on a GPU texture pointer but holds NO reference to the NI
        //    texture that owns the name, and it is never erased. A VFX texture that goes away
        //    (the spell ends) frees its SourceTexture::fileName, leaving a dangling value — and
        //    its D3D pointer can then be recycled onto a new texture that still hashes to the
        //    stale entry. So names are INTERNED into a set this module owns forever. std::
        //    unordered_set is node-based, so an interned string's address is stable for the
        //    process lifetime, which also makes the pointer identity that renderprocess's
        //    SlotInfo cache keys on (baseNamePtr) exact rather than incidental.
        std::mutex                                          g_texNameMx;
        std::unordered_set<std::string>                     g_texNamePool;
        std::unordered_map<IDirect3DTexture9*, const char*> g_textureNameMap;
        // THE HOST MIRRORS MORROWIND (user, 2026-09-30: "host mirrors mw, so if mw stays about 1gb, we
        // should stay about the same. we should not be growing unchecked"). The Forge feed used to
        // release a texture only by AGE (600 frames unsampled, and never while the grid pinned it), so
        // hopping cells kept every visited cell's textures for ten seconds and the host peaked at
        // 2.9 GB of textures while Morrowind held 150 MB of its own. Morrowind's set is the truth: it
        // frees a texture when the cells using it unload. So each interned name counts the live
        // Morrowind D3D textures carrying it (normally one — NiSourceTextures are shared by file), and
        // when the proxy reports the last one destroyed the name lands on g_texNamesDropped, which the
        // feed drains and releases on the host. All under g_texNameMx.
        std::unordered_map<const char*, uint32_t>           g_texNameLive;
        std::vector<const char*>                            g_texNamesDropped;
        // Declared AFTER the maps above, so it is destroyed BEFORE them: Morrowind can still release
        // textures during process teardown, and the hook must be gone before the maps it touches are.
        struct TexHookGuard { ~TexHookGuard() { g_onProxyTextureDestroyed = nullptr; } } g_texHookGuard;

        // Caller holds g_texNameMx.
        void texNameRef(const char* interned) { ++g_texNameLive[interned]; }
        void texNameUnref(const char* interned) {
            auto it = g_texNameLive.find(interned);
            if (it == g_texNameLive.end()) { return; }
            if (--it->second == 0) {
                g_texNameLive.erase(it);
                g_texNamesDropped.push_back(interned);
            }
        }

        // g_onProxyTextureDestroyed target: runs on whichever thread released the texture (MAIN).
        void onTextureDestroyed(void* real) {
            std::lock_guard<std::mutex> lk(g_texNameMx);
            auto it = g_textureNameMap.find(static_cast<IDirect3DTexture9*>(real));
            if (it == g_textureNameMap.end()) { return; }   // never captured: not ours to mirror
            const char* name = it->second;
            g_textureNameMap.erase(it);   // the pointer may be recycled onto a new texture now
            texNameUnref(name);
        }

        void releaseEntry(CachedGeometry& e) {
            // S5b: released the entry's DX9 mirror VB slots + IB. The entry owns no GPU
            // resources at all now; what remains is invalidating the host ship.
            e.hostUploaded = false;   // uploads invalidated -> must re-process + re-ship
        }

        // S5b: needMirror() decided whether to build the entry's DX9 mirror VB/IB, for the
        // legacy cache draws (renderDepthFromCache and, before S3, renderShadowFromCache).
        // S5a deleted the last of them and proved the predicate constant-false in a shipped
        // build; the buffers and this gate go with it. The host IPC capture
        // (captureGeometry/…) was always independent and is unaffected.

        IDirect3DTexture9* getDX9Texture(NI::Texture* tex) {
            if (!tex || !tex->rendererData) return nullptr;
            auto* srd = static_cast<NI::DX8SourceTextureData*>(
                static_cast<void*>(tex->rendererData));
            if (!srd->d3dTexture) return nullptr;
            return static_cast<ProxyTexture*>(srd->d3dTexture)->realTexture;
        }

        // AT3: register a confirmed-NiSourceTexture's GPU texture -> source fileName in the
        // reverse map, so the Forge alpha-capture path can resolve rs.texture (a proxy
        // realTexture pointer) to a bindless slot by name. No-op for non-SourceTextures /
        // Hand a flip controller's whole frame list to the texture-residency layer, which turns it
        // into one gFlipArrays Texture2DArray (see RenderProcess::registerFlipBook). Only the
        // NAMES cross over — the host loads the DDS itself — so this never depends on MW having
        // bound a given frame, and it runs at most once per distinct book.
        void registerFlipBookOf(const NI::FlipController* fc) {
            if (!fc) return;
            const size_t n = fc->textures.getEndIndex();
            if (n < 2 || n > IPC::kMaxFlipLayers) return;   // a 1-frame "book" is just a texture
            std::vector<const char*> names;
            names.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                NI::Texture* t = fc->textures.at(i).get();
                if (!t || !t->isInstanceOfType(NI::RTTIStaticPtr::NiSourceTexture)) return;
                const char* fn = static_cast<NI::SourceTexture*>(t)->fileName;
                if (!fn || !*fn) return;                   // incomplete list — leave it per-slot
                names.push_back(fn);
            }
            RenderProcess::registerFlipBook(names.data(), (uint32_t)names.size());
        }

        // unloaded (no rendererData) textures. Cheap: one hash insert per material extract.
        // The NI fileName is copied into the intern pool (see g_texNamePool) — never stored
        // directly — because this map outlives the textures it names.
        void registerTextureName(NI::Texture* tex) {
            if (!tex) return;
            if (!tex->isInstanceOfType(NI::RTTIStaticPtr::NiSourceTexture)) return;
            IDirect3DTexture9* d3d = getDX9Texture(tex);
            if (!d3d) return;
            const char* name = static_cast<NI::SourceTexture*>(tex)->fileName;
            if (!name) return;
            std::lock_guard<std::mutex> lk(g_texNameMx);
            const char* interned = g_texNamePool.emplace(name).first->c_str();
            auto it = g_textureNameMap.find(d3d);
            if (it == g_textureNameMap.end()) {
                g_textureNameMap.emplace(d3d, interned);
                texNameRef(interned);
            } else if (it->second != interned) {
                // GPU pointer recycled onto a different source without us seeing the old one die.
                texNameUnref(it->second);
                it->second = interned;
                texNameRef(interned);
            }
        }

        // Registration-only subtree sweep: map every NiGeometry's base-map GPU texture to its
        // source name, no capture, no cache writes. For the worldRoot siblings the walks never
        // visit (Precipitation Rain/Snow Root, Storm Root, WorldProjectileRoot, WorldSpellRoot,
        // WorldVFXRoot): their alpha-blended particle DIPs reach captureAlphaDraw with GPU
        // textures absent from g_textureNameMap, fell back to slot 0, and drew as opaque WHITE
        // quads (ashstorm/blizzard whiteout). Culled subtrees are swept too, so inactive
        // precipitation pre-registers before its storm starts.
        std::unordered_map<const char*, int> g_weatherTexKind;   // interned name -> weatherTextureKind; under g_texNameMx
        void registerSubtreeTextureNames(NI::AVObject* av, int weatherKind = 0) {
            if (!av) return;
            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiGeometry)) {
                auto* geom = static_cast<NI::Geometry*>(av);
                auto* ps = reinterpret_cast<NI::PropertyState*>(geom->propertyState);
                if (ps && ps->texture) {
                    const auto* baseMap = ps->texture->getBaseMap();
                    if (baseMap && baseMap->texture) {
                        registerTextureName(baseMap->texture.get());
                        if (weatherKind != 0) {
                            if (const char* name = resolveTextureName(getDX9Texture(baseMap->texture.get()))) {
                                std::lock_guard<std::mutex> lk(g_texNameMx);
                                g_weatherTexKind[name] = weatherKind;
                            }
                        }
                    }
                }
                return;
            }
            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
                auto* node = static_cast<NI::Node*>(av);
                const auto count = node->children.getEndIndex();
                for (size_t i = 0; i < count; ++i) {
                    registerSubtreeTextureNames(node->children.at(i).get(), weatherKind);
                }
            }
        }

        // SK4: FNV-1a over the live vertex-colour array (PackedColor = 4 bytes/vert).
        // Sky shapes hash a few hundred bytes/frame — cheaper than any IPC round-trip.
        uint32_t hashVertexColors(const void* vcol, uint32_t vertexCount) {
            const auto* p = static_cast<const uint8_t*>(vcol);
            uint32_t h = 2166136261u;
            for (uint32_t i = 0; i < vertexCount * 4u; ++i) {
                h = (h ^ p[i]) * 16777619u;
            }
            return h;
        }

        // ---- W10b: UNDO MW's UNDERWATER TINT ON THE SKY ---------------------------------------
        // MW runs one global weather state and blends it toward its authored UnderwaterColor the
        // instant the eye submerges. MEASURED 2026-08-10, exact to three decimals in four places:
        //     c' = c·(1 − w) + underwaterColor·w      w = 0.85, uwCol = (0.047, 0.118, 0.145)
        // It lands on currentSkyColor, currentFogColor, the sun and the ambient — and every sky
        // shape's vertex colours are rebaked from the first two, which is how the dim reaches us.
        //
        // We undo it rather than write MW's state, deliberately: the host owns the underwater
        // image now (unified water fog models the absorption properly), so MW's blend is a cruder
        // duplicate of a term we already have — but MW's own frame stays authentic, which the
        // F11 baseline depends on. See CachedGeometry::skyVcolAbove for why the per-vertex
        // response has to be measured instead of inverted.
        //
        // ⚠ A BLEND TOWARD A CONSTANT IS AFFINE, AND CANNOT BE CANCELLED BY DIVIDING. The ratio
        // c'/c = (1 − w) + uwCol·w/c depends on c, which is exactly why the host's earlier
        // multiplicative cancel drifted (its own log spans sun 0.190→0.323, ambient 0.224→0.801)
        // and over-brightened submerged objects by up to 2x. Everything below is affine.
        bool  g_uwSkyActive    = false;   // submerged AND MW's tint is live and invertible
        bool  g_uwSkyHaveAbove = false;
        float g_uwSkyLive[3]   = {};      // MW's currentSkyColor right now (tinted while under)
        float g_uwSkyAbove[3]  = {};      // last above-water currentSkyColor (the measure basis)
        float g_uwSkyTarget[3] = {};      // the un-blended colour the sky SHOULD be showing
        float g_uwSkyStrength  = 1.0f;    // 0 = ship MW's tinted colours untouched (the A/B)

        // Once per frame, before the sky walk. Operands come from MW's LIVE struct, not from the
        // ini, so a mod that moves either at runtime is followed rather than contradicted.
        void updateSkyUnblend() {
            g_uwSkyActive = false;
            MWBridge* mwb = MWBridge::get();
            if (!mwb || !mwb->IsLoaded()) return;
            MWBridge::WeatherState w;
            if (!mwb->getWeatherState(w)) return;

            g_uwSkyLive[0] = w.skyCol.r; g_uwSkyLive[1] = w.skyCol.g; g_uwSkyLive[2] = w.skyCol.b;

            if (!(mwb->CellHasWater() && mwb->IsUnderwater(DistantLand::eyePos.z))) {
                for (int c = 0; c < 3; ++c) { g_uwSkyAbove[c] = g_uwSkyLive[c]; }
                g_uwSkyHaveAbove = true;
                return;
            }
            // A save that LOADS underwater has no above-water reference and cannot invent one;
            // it ships MW's tinted sky until the player surfaces once. Same honest degradation
            // the light-tint measurement had, minus the seeded constant that made it invisible.
            if (!g_uwSkyHaveAbove) return;

            const float wgt = (w.uwWeight < 0.0f) ? 0.0f
                            : (w.uwWeight > 0.99f ? 0.99f : w.uwWeight);   // 1.0 is not invertible
            const float inv = 1.0f / (1.0f - wgt);
            const float uw[3] = { w.uwCol.r, w.uwCol.g, w.uwCol.b };
            for (int c = 0; c < 3; ++c) {
                const float t = (g_uwSkyLive[c] - uw[c] * wgt) * inv;
                g_uwSkyTarget[c] = (t < 0.0f) ? 0.0f : t;
            }
            g_uwSkyActive = (wgt > 0.01f);
        }

        // Returns the colours to SHIP: MW's live array above water, a corrected copy below.
        std::vector<uint8_t> g_skyVcolScratch;   // 4B/vert; single-threaded cache walk

        const NI::PackedColor* skyVcolUnblend(CachedGeometry& e,
                                              const NI::PackedColor* vcol, uint32_t n) {
            if (!vcol || n == 0) return vcol;
            const auto* live = reinterpret_cast<const uint8_t*>(vcol);

            if (!g_uwSkyActive) {
                // Above water this IS the reference. Latch every frame so the basis is the sky one
                // frame before the dive, not whenever the entry happened to be captured. Dropping
                // the response here is what makes each dive re-measure.
                e.skyVcolAbove.assign(live, live + 4u * n);
                e.skyRespValid = false;
                return vcol;
            }
            if (e.skyVcolAbove.size() != 4u * n) return vcol;   // never seen above water at this size

            // MEASURE, once per dive — but only once MW's tint has actually LANDED in the vertex
            // data. The eye crosses the plane before the engine rebakes, so measuring on the
            // geometric crossing alone divides two identical buffers, locks in a = 0, and produces
            // a correction that silently does nothing for the rest of the dive. Gating on the sky
            // colour having moved keeps the two in step, because MW rebakes the vcols in the same
            // update that writes currentSkyColor.
            if (!e.skyRespValid) {
                float den[3];
                for (int c = 0; c < 3; ++c) {
                    den[c] = g_uwSkyAbove[c] - g_uwSkyLive[c];
                    if (std::fabs(den[c]) < 0.02f) return vcol;   // not landed yet, or a sky ≈ uwCol
                }
                e.skyVcolResp.resize(3u * n);
                for (uint32_t i = 0; i < n; ++i) {
                    for (int c = 0; c < 3; ++c) {
                        const uint32_t src = 4u * i + (2u - (uint32_t)c);   // PackedColor = (b,g,r,a)
                        const float above = e.skyVcolAbove[src] * (1.0f / 255.0f);
                        const float under = live[src] * (1.0f / 255.0f);
                        const float a = (above - under) / den[c];
                        // Clamped, not trusted: a shape whose colour barely responds to the sky
                        // gives a ratio of two small noisy numbers, and an unbounded one would be
                        // multiplied by the full delta every frame after.
                        e.skyVcolResp[3u * i + (uint32_t)c] = (a < -4.0f) ? -4.0f : (a > 4.0f ? 4.0f : a);
                    }
                }
                e.skyRespValid = true;
            }

            // APPLY. The delta is recomputed from the LIVE sky colour every frame, so time of day
            // and a thunder flash still move the sky while submerged; only the per-vertex response
            // is held. Quantising back to 8 bits is lossless in the sense that matters — the value
            // being reconstructed was itself an 8-bit above-water colour.
            g_skyVcolScratch.assign(live, live + 4u * n);
            const float s = (g_uwSkyStrength < 0.0f) ? 0.0f
                          : (g_uwSkyStrength > 1.0f ? 1.0f : g_uwSkyStrength);
            for (uint32_t i = 0; i < n; ++i) {
                for (int c = 0; c < 3; ++c) {
                    const uint32_t dst = 4u * i + (2u - (uint32_t)c);
                    const float v = live[dst] * (1.0f / 255.0f)
                                  + s * e.skyVcolResp[3u * i + (uint32_t)c]
                                      * (g_uwSkyTarget[c] - g_uwSkyLive[c]);
                    const int q = (int)(v * 255.0f + 0.5f);
                    g_skyVcolScratch[dst] = (uint8_t)((q < 0) ? 0 : (q > 255 ? 255 : q));
                }
            }
            return reinterpret_cast<const NI::PackedColor*>(g_skyVcolScratch.data());
        }

        // Per-walk copy of the scene-graph point-light snapshot, for computeEmissiveGain.
        // Copied (not read under the lock) because the geometry walk is ~1.5ms and would
        // stall the async scene-graph worker's swap, and because ensureLive's lazy capture
        // calls extractMaterial after onFrameReady has returned. One frame stale on the
        // async path — fixture light colours are static, so that never shows.
        std::vector<MGE::SceneGraph::PointLight> g_lightSnapshot;

        // Emissive fixtures carry HDR the 8-bit texture never held. A light's own emissive
        // surface is far brighter than the illumination it casts — a candle core is ~1000 nits —
        // so `emissive 1,1,1` ("show the texture unlit at full") lands ~two orders of magnitude
        // short of the authored intent. The engine is not at fault: all three independent FFE
        // implementations agree on lit = matDiffuse*d + matAmbient*a + matEmissive with no
        // multiplier, and the clipping happened at texture-export time, in ~1999. Restoring it
        // is our deliberate feature.
        //
        // The restored value is the emitter's RADIANCE, and radiance is flux over area:
        //
        //     emissive = authored(1.0) * kEmissiveFlux * lightColour / emissiveArea
        //
        // The light record supplies the flux; the MESH supplies the area. That split is the
        // whole point — it is why one constant covers every fixture class. A candle flame
        // concentrates a modest flux into a tiny billboard (huge radiance); a paper lantern
        // spreads the same kind of flux over a big diffuse sphere (small radiance). Nothing is
        // fitted per asset: feed it the mesh and the light and the answer falls out. Radius is
        // deliberately NOT an input — the same lantern NIF ships at radii 64..512, so radius and
        // emitter size are independent authored values.
        //
        // The texture then shapes the result for free: the frag already computes
        // c = albedo * lit, so a candle-flame texture's own falloff scales the radiance down
        // exactly where the artist painted it dark. (For fixtures whose texture is itself an
        // unwitting record of clip(k*L) — the lantern papers — this applies the texture's colour
        // a second time and reads slightly more saturated than the raw light. Deliberate: the
        // texture is a modulation here, not the colour source.)
        //
        // Applied only where the emission demonstrably CAME FROM a light: the shape must be
        // emissive AND own a light. Meshless-emissive assets (glowing mushrooms, the ampoule
        // pod) have no flux to divide and are deliberately left untouched.
        //
        // CALIBRATION: kEmissiveFlux = k_ref * area_ref.
        //
        // k_ref is deliberately BELOW the measured 4.5 (Light_paper_lantern_01's paper fits
        // clip(4.52*L), rms 0.063; the blue _02 fits 5.03). Reason: the colour chain is
        // B8G8R8A8_UNORM and tonemap()'s polynomial reaches 1.0 at c=2.2, so anything past that
        // pins to white. The reference paper's brightest texel clips once albedo_R*k*L_R > 2.2
        // => k > 2.29; at the authored 4.5 both R and G pin, R:G snaps to 1.00, and the lantern
        // reads hot CREAM instead of its light's orange. 2.2 is the largest boost that keeps the
        // reference fixture entirely under the knee, so its hue survives and can be matched
        // against. Restore k_ref to the measured 4.5 when the HDR/linear post lands — that is
        // what makes the authored value expressible.
        //
        // area_ref is the paper's emissive area, which the [emissive] logline prints; until a
        // lantern has actually been walked past in-game it is an ESTIMATE (a ~20cm paper sphere
        // ~= r7 units => 4*pi*r^2 ~= 600), so every fixture's absolute brightness scales with it.
        // The RATIOS between fixture classes are already correct — they come from the meshes, not
        // from this number. (Small-area emitters — candle flames — still blow past 2.2 and pin to
        // white by construction; only HDR fixes those.)
        // ⚠ area_ref IS NO LONGER AN ESTIMATE — MEASURED 2026-08-18, and the estimate was 3.1x LOW.
        // The note above says to read `area=` off the [emissive] logline at a real lantern; done:
        //     >> [emissive] fixture tex=Tx_Misc_lantern_paper_02.tga emissive=(1.00,1.00,1.00)
        //        light=(0.961,0.549,0.157) d=0.4 r=14.6 tol=14.6 area=1883.5 gain=(0.67,0.38,0.11)
        // The paper-lantern reference is **1883.5** units^2, not 600. Every consequence of that is
        // visible in the same log, and the direction is the opposite of "boost":
        //     paper lantern  area 1883.5 -> k_eff = 1320/1883.5 = 0.70   <-- DIMMED to 70% of authored
        //     BC mushroom    area 3042.3 -> k_eff = 0.43
        //     glass lantern  area  159.1 -> k_eff = 8.30
        //     candle flame   area   10.3 -> k_eff = 128
        // i.e. the reference fixture the constant was named for was getting 0.70 where the whole
        // point was 2.2, which is exactly the reported symptom ("paper lanterns are weak"). Class
        // RATIOS were right all along — they come from the meshes — so this only ever mis-set the
        // absolute level, which is precisely what the comment above predicted it would do.
        //
        // ⚠ RE-DERIVED 2026-08-19, WHEN THE GAIN GOT ITS OWN LINEAR WIRE LANE. Two corrections to
        // everything above, and the first one is that AREA_REF WAS NEVER THE STALE CONSTANT — it is a
        // measurement of a mesh (1883.5 units^2 of paper), and how the gain travels down the wire
        // cannot move it. The stale constant is k_ref, for two independent reasons:
        //
        // 1. THE CONSTRAINT THAT PINNED IT AT 2.2 NO LONGER EXISTS. 2.2 was "the largest boost that
        //    keeps the reference fixture under the knee", the knee being tonemap()'s old polynomial
        //    reaching 1.0 at c = 2.2. AgX owns the curve now and, measured off a paired EXR/TGA dump
        //    at E = 5.47, display white arrives at scene luma ~3 rather than 2.2 — with the toe and
        //    shoulder shaped so that scene 0.9 -> display 0.91 and scene 1.6 -> display ~0.98. The
        //    headroom the old knee was rationing is simply there now.
        //
        // 2. THE GAIN USED TO BE EXPONENTIATED AND IS NOT ANY MORE. Folded into matEmissive, it went
        //    through the vertex stage's decodeAuthored() — the sRGB EOTF, UNCLAMPED above 1 — so the
        //    multiplier that actually reached the pixel was srgbToLinear(k*L)/L, a function of the
        //    LIGHT COLOUR. For this reference fixture that was (5.87, 2.80, 0.62) per channel, not
        //    2.2: nearly 3x in red, 0.6x in blue, i.e. the boost also warped the hue.
        //
        // THE DERIVATION. There is exactly one continuity target that does not inherit that hue error:
        // the k which reproduces the reference fixture's on-screen LUMINANCE with a NEUTRAL gain.
        //
        //     L        = (0.961, 0.549, 0.157)                 luma(L)  = 0.6083
        //     old gain = 2.2 * L      = (2.114, 1.208, 0.345)
        //     what the vert produced  = (5.640, 1.540, 0.098)   luma     = 2.3073
        //     k_new    = 2.3073 / 0.6083 = 3.793
        //
        // and it is the ONLY fixture the target is available for: the exponentiation was catastrophic
        // everywhere else (the glass pot's effective gain was (0.01, 526, 2188), and the candle flame
        // — vColSource 1 — got NO gain at all, because the frags read In.Color and never
        // In.MatEmissive). There was no "old look" to preserve for any of them.
        //
        // ⚠ THE CITED "MEASURED 4.5" IS NOT SUPPORTED BY THE TEXTURES — checked, and dropped. The fit
        // it came from assumed the paper is a clipped record of clip(k*L*s), which predicts that R AND
        // G both pin at the texture's brightest texel. They do not: Tx_misc_lantern_paper_02's peak
        // texel is sRGB (0.968, 0.825, 0.645) with G nowhere near 1.0 and only 0.023% of R clipped,
        // and its hue ratio 1:0.85:0.67 is far LESS saturated than the light's 1:0.57:0.16. That is
        // what an off-white paper diffuser transilluminated by an orange flame looks like — the paper
        // has its own colour — so the texture cannot pin k in either direction. `_01` reads the same.
        //
        // WHAT MOVES, at x1.72 on every fixture: reference lantern display 0.91 -> ~0.98 (still
        // unclipped), glass pot k_eff 26.05 -> 44.90, candle flame 402.89 -> 693.62, torch 3.30 ->
        // 5.69. On anything already in AgX's shoulder this is nearly invisible by construction; where
        // it IS visible is BLOOM, which reads scene-referred radiance with no shoulder in front of it.
        // That makes k_ref primarily a bloom-coupling knob now, which is worth knowing before it gets
        // re-tuned by eye against a bloom change.
        constexpr float kEmissiveRefK    = 3.793f;    // DERIVED: luma continuity across the un-exponentiation
        // MEASURED (Tx_Misc_lantern_paper_02, area= logline) at 1883.5 when the paper's back faces were
        // still counted; halved with the twin-face rule below so the LEGACY gain is unchanged.
        constexpr float kEmissiveRefArea = 1883.5f * 0.5f;
        constexpr float kEmissiveFlux    = kEmissiveRefK * kEmissiveRefArea;

        // World-space emissive surface area: sum of triangle areas, scaled by the world
        // transform. Correct for both a lantern's sphere and a flame's flat billboard, which a
        // bound-radius sphere proxy would get wrong by ~4x in opposite directions. Runs once per
        // cache entry (alongside the VB upload's own full vertex walk), never per frame.
        float computeEmissiveArea(const NI::TriBasedGeometry* geom) {
            const auto* data = geom->getModelData().get();
            if (!data) return 0.0f;
            const auto* verts = data->vertex;
            const auto* tris  = data->getTriList();
            const uint32_t tc = static_cast<uint32_t>(data->getActiveTriangleCount());
            if (!verts || !tris || !tc) return 0.0f;

            // ⚠ TWIN FACES COUNT ONCE. MW's paper lanterns are modelled DOUBLE-SIDED: every triangle has
            // a coincident twin facing the other way (inside + outside of the paper; 5 of 6 lantern
            // papers in the fixture bake, 2026-12-18). Summing both doubled the area, so the light's
            // flux was spread over twice the surface the viewer sees and the paper drew at HALF its
            // radiance — the near lantern came in 2x under the far core that replaces it at the handover
            // (light_de_streetlight_01). A twin = same centroid (within 0.01 model units), opposite normal.
            struct TriRec { float cx, cy, cz, nx, ny, nz; double a; };
            std::vector<TriRec> recs;
            recs.reserve(tc);
            double area = 0.0;
            for (uint32_t i = 0; i < tc; ++i) {
                const auto& a = verts[tris[i].vertices[0]];
                const auto& b = verts[tris[i].vertices[1]];
                const auto& c = verts[tris[i].vertices[2]];
                const float ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
                const float vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
                const float cx = uy * vz - uz * vy;
                const float cy = uz * vx - ux * vz;
                const float cz = ux * vy - uy * vx;
                const double ta = 0.5 * std::sqrt(double(cx * cx + cy * cy + cz * cz));
                area += ta;
                const float inv = (ta > 0.0) ? (float)(0.5 / ta) : 0.0f;
                recs.push_back({ (a.x + b.x + c.x) / 3.0f, (a.y + b.y + c.y) / 3.0f, (a.z + b.z + c.z) / 3.0f,
                                 cx * inv, cy * inv, cz * inv, ta });
            }
            std::sort(recs.begin(), recs.end(), [](const TriRec& l, const TriRec& r) { return l.cx < r.cx; });
            std::vector<uint8_t> used(recs.size(), 0);
            constexpr float kTwinEps = 0.01f;
            for (size_t i = 0; i < recs.size(); ++i) {
                if (used[i]) { continue; }
                for (size_t j = i + 1; j < recs.size() && recs[j].cx - recs[i].cx <= kTwinEps; ++j) {
                    if (used[j]) { continue; }
                    const TriRec& p = recs[i]; const TriRec& q = recs[j];
                    if (std::fabs(p.cy - q.cy) > kTwinEps || std::fabs(p.cz - q.cz) > kTwinEps) { continue; }
                    if (p.nx * q.nx + p.ny * q.ny + p.nz * q.nz > -0.99f) { continue; }
                    used[i] = used[j] = 1;
                    area -= std::min(p.a, q.a);   // the pair counts as ONE surface
                    break;
                }
            }
            const float s = geom->worldTransform.scale;   // model -> world: area scales by s^2
            return static_cast<float>(area) * s * s;
        }

        // ─── FIXTURE GROUPING ────────────────────────────────────────────────────────────────────
        // A FIXTURE IS ONE EMITTER, even when it is drawn as many pieces. `light_de_lantern_02` is 8
        // alpha-blended glass facets (each area 159.1) plus a flame billboard (area 10.3), and every
        // one of them was dividing that light's FULL flux by its own area — so the flux was emitted
        // once and claimed ten times, and the SMALLEST piece won hardest:
        //     paper lantern (1 shape) k_eff   2.2   <- the reference
        //     glass facet   (x8)      k_eff  26.0
        //     flame quad              k_eff 402.0
        // Summing the area over a fixture's pieces removes that entirely, and it is the physically
        // right thing rather than a fudge: the emitting surface is the whole glass shade, not one pane.
        //
        // GROUPED BY (own light, texture) — the light identifies the fixture, and the texture keeps
        // GLASS and FLAME as separate emitters, which they are: a flame really is a small, intense
        // emitter and a shade really is a large, dim one, and collapsing them into one area would
        // average away the very ratio the flux/area model exists to produce.
        //
        // ⚠ The key is the LIGHT'S IDENTITY (PointLight::source, the NI::PointLight*), NOT a node
        // name — a node NAME is not a promise ([[project_shadowbox_name_prune]]), and two lanterns of
        // the same model in one room must not merge. A freed light's address can be recycled, which
        // would merge two fixtures for as long as both entries live; harmless (it can only make a
        // fixture dimmer, never nuclear) and it self-corrects on the next capture.
        //
        // ⚠⚠ ALL OF THIS RUNS ON THE CACHE PATH, never on the draw path. emissiveForDraw() stays a
        // pure per-entry read, so no map is touched while draw lists are being built — the worker /
        // main split that [[project_forge_texslot_race]] records makes that a hard requirement, not a
        // preference.
        // ⚠ NO forward declaration of g_emissiveScale / g_emissiveMaxK here. They are defined with
        // emissiveForDraw() far below, in the ENCLOSING MGE::GeometryCache namespace, and the header
        // already declares them there — so unqualified lookup from this nested namespace finds them.
        // Re-declaring them here instead created a SECOND entity in this namespace and every use
        // became `error C2872: ambiguous symbol`.
        // ⚠ MEMBERS ARE CACHE KEYS, NOT `CachedGeometry*`. They were pointers — "g_cache is
        // node-based, so these pointers are stable" — which is true only while the entry LIVES.
        // purgeAll() clears g_cache without touching this map, so after every cell transition every
        // group held pointers into freed nodes, and emisRederive() below WRITES three floats through
        // each member. That is a 12-byte write into a freed heap block, and it landed as an access
        // violation in whatever the allocator handed that block to next — observed crashing inside an
        // unrelated `unordered_map::find` in uploadEntry, on interior->exterior, 2026-08-19.
        //
        // Keys resolve through g_cache, so a member that is gone is simply not found: the same rule
        // g_geomRefs already states for stale shape addresses — "a MISSED purge degrades to a harmless
        // ghost rather than to a use-after-free". The unlink calls below are still the correctness
        // path (they keep `area` right); this is what makes forgetting one non-fatal.
        struct EmisGroup {
            double area = 0.0;                        // summed world-space emissive area of the members
            std::vector<std::uint32_t> members;       // g_cache keys — see above, NEVER pointers
        };
        std::unordered_map<std::uint64_t, EmisGroup> g_emisGroups;
        // Groups whose members are ALL parked exterior entries (see g_parked): they wait with them,
        // so a restored fixture keeps the gain it had instead of re-deriving it against whatever
        // light snapshot is current on the way out (the interior's, on the async path).
        std::unordered_map<std::uint64_t, EmisGroup> g_parkedGroups;

        std::uint64_t emisGroupKey(const void* light, const char* tex) {
            std::uint64_t h = (std::uint64_t)(std::uintptr_t)light * 0x9E3779B97F4A7C15ull;
            for (const char* p = tex; p && *p; ++p) {
                h ^= (std::uint64_t)(unsigned char)(*p);
                h *= 0x100000001B3ull;
            }
            return h | 1ull;   // never 0 — 0 is the "ungrouped" sentinel
        }

        // Re-derive every member's gain from the group's CURRENT total area. Called whenever the group
        // grows (a new facet captured) or shrinks (one evicted), so a fixture's brightness does not
        // depend on how many of its pieces happen to be resident.
        // A member key that no longer resolves is dropped here rather than dereferenced. With the
        // unlink sites below all covered this never fires; it exists so that adding a fifth cache-erase
        // site later costs a slightly-too-large group area (survivors mildly dim, self-correcting on the
        // next capture) instead of a heap write into freed memory.
        void emisRederive(EmisGroup& g) {
            auto& m = g.members;
            m.erase(std::remove_if(m.begin(), m.end(),
                                   [](std::uint32_t k) { return g_cache.find(k) == g_cache.end(); }),
                    m.end());
            const float a = (float)((g.area > 1.0e-6) ? g.area : 1.0e-6);
            for (std::uint32_t k : m) {
                CachedGeometry& e = g_cache.find(k)->second;
                e.emissiveGain[0] = e.emissiveFlux[0] / a;
                e.emissiveGain[1] = e.emissiveFlux[1] / a;
                e.emissiveGain[2] = e.emissiveFlux[2] / a;
            }
        }

        // Take an entry out of its group and re-derive the survivors. Called from the cache-erase
        // sites and from the top of computeEmissiveGain (a re-capture must not double-count its area).
        // MUST be called at EVERY site that destroys a cache entry, before the entry dies — that is
        // what keeps the group's summed area equal to the areas actually resident. purgeAll() is the
        // exception and clears g_emisGroups outright instead (the whole cache goes at once).
        void emisUngroup(std::uint32_t key, CachedGeometry& e) {
            if (!e.emissiveGroup) { return; }
            auto it = g_emisGroups.find(e.emissiveGroup);
            if (it != g_emisGroups.end()) {
                EmisGroup& g = it->second;
                g.area -= (double)e.emissiveArea;
                auto& m = g.members;
                m.erase(std::remove(m.begin(), m.end(), key), m.end());
                if (m.empty()) {
                    g_emisGroups.erase(it);
                } else {
                    if (g.area < 0.0) { g.area = 0.0; }   // float drift can only ever go slightly negative
                    emisRederive(g);
                }
            }
            e.emissiveGroup = 0;
            e.emissiveArea  = 0.0f;
            e.emissivePhys[0] = e.emissivePhys[1] = e.emissivePhys[2] = 1.0f;
            e.emissiveGain[0] = e.emissiveGain[1] = e.emissiveGain[2] = 1.0f;
        }

        // The shape's OWN light = a point light whose world position lies inside the shape's own
        // world bound — a lantern's NiPointLight sits at the flame, inside its paper. Nearest
        // wins if several qualify. The snapshot is already filtered to lights the engine would
        // actually render (radius > 0 and affectedNodes non-empty — see scenegraph.cpp's walk),
        // so a logically-off lantern can't donate a gain.
        // WHY did a shape that plainly looks like a fixture not get a gain? Every early return in
        // computeEmissiveGain is silent, so the log only ever showed SUCCESSES — and the inference
        // that follows from "candle A logged, candle B did not" is that B's mesh authors no
        // emissive. That inference was wrong once already, and expensively: these flames are
        // generated at RUNTIME by an MWSE mod, so there is no disk NIF to check and scanning
        // light_de_candle_12.nif proved nothing about the flame at all. The gate that actually
        // rejected a shape has to say so itself.
        //
        // One line per texture (interned pointer, same key as the success log), logging builds only.
        void emisLogReject(const CachedGeometry& e, const char* why,
                           float r, float tol, float nearestD, float area) {
            if (!Configuration.LogDistantPipeline) return;
            static std::unordered_set<const void*> s_loggedRej;
            static const char kNoTexR[] = "";
            const void* texKey = e.textureName ? (const void*)e.textureName : (const void*)kNoTexR;
            if (s_loggedRej.size() >= 64 || !s_loggedRej.insert(texKey).second) return;
            LOG::logline(">> [emissive] REJECT tex=%s why=%s emissive=(%.2f,%.2f,%.2f) "
                         "r=%.1f tol=%.1f nearestLight=%.1f area=%.1f vCol=%u blend=%u/%u",
                         e.textureName ? e.textureName : "(none)", why,
                         e.matEmissive[0], e.matEmissive[1], e.matEmissive[2],
                         r, tol, nearestD, area,
                         (unsigned)e.vColSource, (unsigned)e.srcBlend, (unsigned)e.destBlend);
        }

        void computeEmissiveGain(CachedGeometry& e, const NI::TriBasedGeometry* geom) {
            // A re-capture must not add its area to the group twice, and every early return below has
            // to leave the entry ungrouped with gain 1,1,1 — which is exactly what this does.
            // The cache key IS the shape address (see visitGeometry), so the group needs no extra
            // plumbing to hold keys rather than pointers.
            const std::uint32_t emisKey = (std::uint32_t)(std::uintptr_t)geom;
            emisUngroup(emisKey, e);
            // Retry budget: taken here so that EVERY return below leaves it at 0 (no retry) except the
            // one "own light not in the snapshot yet" return, which hands back the rest.
            const std::uint8_t retriesLeft = e.emisOwnRetry;
            e.emisOwnRetry = 0;
            // Hoisted so the gate-1 diagnostic below can use the same thresholds the real gates do.
            constexpr float kMaxFixtureBoundRadius = 64.0f;   // ~1.4m across: brazier/chandelier still fit
            constexpr float kMaxOwnLightDistance   = 32.0f;   // the emitter sits in the fixture body
            if (e.matEmissive[0] <= 0.0f && e.matEmissive[1] <= 0.0f && e.matEmissive[2] <= 0.0f) {
                // ⚠ Do NOT log every such shape — that is most of the world, and a flat budget would
                // fill with walls and rocks before the fixture under investigation ever printed (the
                // exact trap the success log already fell into). A shape is only worth a line if a
                // point light is INSIDE it, which is the fixture-candidate test; the probe is
                // logging-builds-only so it costs a release build nothing.
                if (Configuration.LogDistantPipeline) {
                    const float rr = geom->worldBoundRadius;
                    if (rr > 0.0f && rr <= kMaxFixtureBoundRadius) {
                        float nd2 = 3.0e30f;
                        for (const auto& pl : g_lightSnapshot) {
                            const float dx = pl.worldPos[0] - geom->worldBoundOrigin.x;
                            const float dy = pl.worldPos[1] - geom->worldBoundOrigin.y;
                            const float dz = pl.worldPos[2] - geom->worldBoundOrigin.z;
                            const float d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < nd2) { nd2 = d2; }
                        }
                        if (nd2 <= kMaxOwnLightDistance * kMaxOwnLightDistance) {
                            emisLogReject(e, "authors-no-emissive", rr, 0.0f, std::sqrt(nd2), 0.0f);
                        }
                    }
                }
                return;
            }
            const float r = geom->worldBoundRadius;
            if (!(r > 0.0f)) { emisLogReject(e, "bound-radius<=0", r, 0.0f, 0.0f, 0.0f); return; }

            // This models a self-illuminated FIXTURE: a lantern is a ~30cm object with its emitter
            // inside it. Measured, that is bound radius 14.1 units with the light 0.5 units off
            // centre (a candle flame: 2.6 / 1.5) — so a MW unit is ~1cm and a fixture's bound is
            // tens of units, not hundreds.
            //
            // Two independent things must hold: the shape has to BE a fixture, and the light has
            // to be INSIDE it. Testing only "is the light within the world bound" checked neither
            // once the mesh got large, because the tolerance then scaled with the mesh: a
            // Glow-in-the-Dahrk window strip spans a whole facade (r=529.6), so a street lantern
            // 365 units away was claimed as its own light and the flux/area term divided the
            // authored emissive by an 87,000-unit^2 area — emissive=(1,1,1) reached the host as
            // (0.01,0.01,0.00) and those windows stayed dark, while every smaller window in the
            // same scene (gain 1,1,1) glowed correctly.
            //
            // Gate both, absolutely: architecture is rejected outright rather than merely needing a
            // nearer lantern. (The "their own radius still binds" that used to be claimed here is no
            // longer true and was never right — see kMinFixtureTol below, where a flame sliver's
            // 2.6-unit radius was rejecting its own candle's light.)
            // Rejection leaves emissiveGain at 1, so the authored emissive passes through — the
            // correct answer for a shape that has no fixture light of its own.
            if (r > kMaxFixtureBoundRadius) {                 // architecture, not a fixture
                emisLogReject(e, "bound-too-big(architecture)", r, kMaxFixtureBoundRadius, 0.0f, 0.0f);
                return;
            }
            // ⚠ A CEILING WAS NOT ENOUGH: min(r, 32) MEASURES THE WRONG OBJECT.
            //
            // tol was the EMISSIVE SLIVER'S OWN radius, so a flame billboard (r 2.6 — about 2.6 cm)
            // demanded that its light sit inside the flame polygon. Two flames generated by the SAME
            // MWSE mod, same CandleFlameAnimNode, same authored emissive (1,1,1), same r 2.6,
            // differed only in where the mod parked the light node:
            //
            //     r0_candleflame_blu.dds   d=1.3  ->  accepted, gain (1.57, 220.46, 399.97)
            //     r0_candleflame.dds       d=3.7  ->  REJECTED, no gain at all
            //
            // A 1.1-unit difference decided whether a flame was self-illuminated. The fixture is the
            // CANDLE, whose body is tens of units across; the flame is one sliver of it and its own
            // radius says nothing about where the wick is relative to the wax.
            //
            // 16 units (~16 cm) is the order of the fixture bodies themselves (observed r 6..20) and
            // twice the largest offset any ACCEPTED fixture showed (7.6, the glass shade). Loosening
            // is fail-safe in the only direction that matters: fixture grouping sums area over the
            // pieces sharing a light, so a wrongly-claimed light can only make a fixture DIMMER,
            // never nuclear. And the case that genuinely went wrong before — a facade-wide window
            // strip (r=529.6) claiming a street lantern 365 units away — is rejected by
            // kMaxFixtureBoundRadius above, which is the gate that was actually load-bearing.
            constexpr float kMinFixtureTol = 16.0f;
            const float tolRaw = (r < kMaxOwnLightDistance) ? r : kMaxOwnLightDistance;
            const float tol    = (tolRaw > kMinFixtureTol) ? tolRaw : kMinFixtureTol;

            // ⚠ NEAREST IS NOT OWN when the shape belongs to a LIGH reference. The snapshot is last
            // frame's on the async path, so a lantern spawned where another was just deleted (the
            // GoboInspect audit steps through fixtures on one spot) found the DELETED lantern's
            // light inside its paper and latched that colour: Green05 glowed purple, Purple05's.
            // A LIGH fixture's own light is the one its own reference carries, so only that light
            // qualifies (reference AND base, so a recycled reference address cannot pass). A shape
            // on any other reference keeps nearest-wins: a STAT lantern with a separate LIGH placed
            // inside it is a common mod layout, and its light is a different reference by design.
            const void* shapeRef  = geom->getTes3Reference(/*searchParents=*/true);
            const void* shapeBase = shapeRef ? *reinterpret_cast<void* const*>(
                                                   static_cast<const char*>(shapeRef) + 0x28) : nullptr;
            const bool  ownByRef  = shapeBase && *reinterpret_cast<const uint32_t*>(
                                                   static_cast<const char*>(shapeBase) + 0x4) == 'HGIL' /*LIGH*/;
            const MGE::SceneGraph::PointLight* own = nullptr;
            const MGE::SceneGraph::PointLight* nearest = nullptr;   // regardless of tol
            float bestD2 = tol * tol;   // doubles as the inside-the-fixture threshold
            float nearD2 = 3.0e30f;     // nearest light REGARDLESS of tol — for the reject line only
            for (const auto& pl : g_lightSnapshot) {
                if (ownByRef && (pl.ownerRef != shapeRef || pl.ownerBase != shapeBase)) { continue; }
                const float dx = pl.worldPos[0] - geom->worldBoundOrigin.x;
                const float dy = pl.worldPos[1] - geom->worldBoundOrigin.y;
                const float dz = pl.worldPos[2] - geom->worldBoundOrigin.z;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < nearD2) { nearD2 = d2; nearest = &pl; }
                if (d2 <= bestD2) { bestD2 = d2; own = &pl; }
            }
            // ⚠ ONE LIGHT, MANY EMITTERS. A LIGH model can carry many small emitters that MW stands in
            // for with a single light: the CAP staircase (ah\ex_Candleredux.nif) is ONE reference with
            // ONE light and 226 candles whose 654 flames the r0 mod turns into billboards. Only the
            // few flames within tol of that light found it; the other 417 fell to gain 1 and read as
            // unlit next to their boosted neighbours (the "missing flames"). Such a piece is its own
            // emitter — a candle, not a facet of one lamp — so it takes its OWN light's colour and one
            // fixture's flux over ITS OWN area, in a group of one. Pooling them would divide one
            // candle's flux across the whole field. Sliver-sized pieces only (r < kMinFixtureTol): a
            // lantern's facets sit well inside tol of its light and keep the shared-group rule.
            bool soloEmitter = false;
            if (!own && ownByRef && nearest && r < kMinFixtureTol) {
                own = nearest;
                bestD2 = nearD2;
                soloEmitter = true;
            }
            // ⚠ THE LIGHT IS NAMED BY THE REFERENCE, so distance is only a sanity bound. A LIGH's own
            // light sits at its AttachLight, which need not be inside the glowing piece: on every
            // light_de_lantern the light hangs 25.5 u from the paper's centre against a tol of 17.5
            // (the paper's own radius), so the search never found it, the shape spent its retries, and
            // the measured REFERENCE fixture of this model (Tx_Misc_lantern_paper_02) drew at gain 1
            // (found 12-17 with the near-emissive calibration). The candidates were already filtered
            // to this reference's own lights; accept the nearest one that sits on the fixture's body.
            if (!own && ownByRef && nearest && nearD2 <= (r + kMaxOwnLightDistance) * (r + kMaxOwnLightDistance)) {
                own = nearest;
                bestD2 = nearD2;
            }
            // ⚠ THE HELD CANDLE (first person). The arm scene lives in its own space, nowhere near
            // the carried light's world position, so no light is ever within tol and the held
            // flame stayed at gain 1 — no bloom, while every placed candle bloomed. Its reference
            // does not name its light either: the shape resolves to the PLAYER, the light to the
            // equipped item's own reference (measured: 275A7598 vs 27496988). What does identify
            // it is the light walk's `carried` tag (scenegraph.cpp runWalk: every point light under
            // the player's body root in first person). That light is this piece's own light, and
            // the whole held candle — wax and flames — shares its group exactly as a placed
            // candle's pieces share the light inside them.
            const bool fpShape = g_walkingFP || e.isFP;
            if (!own && fpShape) {
                for (const auto& pl : g_lightSnapshot) {
                    if (pl.carried) { own = &pl; break; }
                }
                if (own) {
                    const float dx = own->worldPos[0] - geom->worldBoundOrigin.x;
                    const float dy = own->worldPos[1] - geom->worldBoundOrigin.y;
                    const float dz = own->worldPos[2] - geom->worldBoundOrigin.z;
                    bestD2 = dx * dx + dy * dy + dz * dz;
                }
            }
            // The own light may simply not be in the snapshot YET — it joins a frame after the
            // mesh. Stay unboosted and let the walk ask again (emisOwnRetry, walk cache-hit path)
            // instead of latching "no light" for the life of the entry. A lantern that is off has
            // no light at all and just spends its retries. A first-person piece waits the same way
            // for the carried light (an equip lands the mesh before the light walk sees it).
            if (!own && (ownByRef || fpShape) && retriesLeft > 0) {
                e.emisOwnRetry = (std::uint8_t)(retriesLeft - 1);
                return;
            }
            if (!own) {
                // ⚠ THE LIKELIEST REJECTION FOR A FLAME, and the one worth reading the numbers on.
                // tol is min(r, 32) — the EMISSIVE SHAPE'S OWN radius — so a tiny billboard gets a
                // tiny search sphere. A flame quad is r~2.6, which demands its light sit within 2.6
                // units of the quad centre. That holds for a stubby candle and fails for a tall
                // taper whose light node is at the base while the flame is at the wick. If this line
                // shows nearestLight >> tol, the tolerance is measuring the wrong object: the
                // fixture's extent is the parent reference's, not the flame sliver's.
                emisLogReject(e, "no-light-within-tol", r, tol, std::sqrt(nearD2), 0.0f);
                return;
            }

            // AREA: the summed polygon area when there is geometry to measure, and the bound's
            // silhouette when there is not.
            //
            // A PARTICLE system has no static triangle list — getActiveTriangleCount() is 0 — so
            // MW's own torch fire (tx_firealpha10.tga) found its light comfortably (2.8 units against
            // a tol of 20), carried emissive (1,1,1), and was then thrown out on area<=0. That is a
            // SECOND and independent reason flames came out dead, and it is the one that hit
            // TORCHES rather than candles.
            //
            // pi*r^2 is the disc the sprite cloud covers. It is deliberately a LOWER bound on the
            // true summed quad area — overlapping billboards exceed their own silhouette — and
            // therefore an UPPER bound on the gain, which is the honest direction for a fallback to
            // err. It lands MW's torch fire at k_eff ~3.3, in family with the paper-lantern
            // reference's 2.2 rather than with the candle flame's 402.
            //
            // ⚠ r is ALREADY world-space (it is compared against light WORLD positions above), so
            // unlike computeEmissiveArea this must NOT re-apply worldTransform.scale.
            float area = computeEmissiveArea(geom);
            const bool areaFromBound = !(area > 0.0f);
            if (areaFromBound) {
                area = 3.14159265f * r * r;
            }
            if (!(area > 0.0f)) {
                emisLogReject(e, "area<=0", r, tol, std::sqrt(bestD2), area);
                return;
            }

            // JOIN THE FIXTURE'S GROUP. The numerator is this light's flux; the denominator is the
            // WHOLE fixture's emissive area for this texture, not this one piece's — see EmisGroup.
            for (int i = 0; i < 3; ++i) {
                e.emissiveFlux[i] = kEmissiveFlux * own->diffuse[i];
            }
            // PHYSICAL flux (12-17): beyond its near field MW's light is a point of intensity colour/q,
            // and an emitter of area A carries it at radiance 4pi*I/A (a convex emitter shows A/4 from
            // any direction). kEmissiveFlux stands where 4pi/q belongs; the ratio rides emissivePhys.
            // Per channel it also decodes the light colour (decoded/raw): the host lights the walls with
            // the sRGB-decoded diffuse, so that is the spectrum the emitter must carry.
            {
                const float phys = (own->falloff[2] > 0.0f)
                                 ? (4.0f * 3.14159265f / own->falloff[2]) / kEmissiveFlux : 1.0f;
                for (int i = 0; i < 3; ++i) {
                    const float c = own->diffuse[i];
                    const float lin = (c <= 0.04045f) ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
                    e.emissivePhys[i] = (own->falloff[2] > 0.0f) ? phys * ((c > 1.0e-6f) ? lin / c : 0.0f) : 1.0f;
                }
            }
            e.emissiveArea  = area;
            // A solo emitter's group is keyed by the piece itself, so it can never pool with siblings.
            e.emissiveGroup = soloEmitter
                ? emisGroupKey(reinterpret_cast<const void*>((std::uintptr_t)own->source ^ ((std::uintptr_t)emisKey << 1)),
                               e.textureName ? e.textureName : "")
                : emisGroupKey(own->source, e.textureName ? e.textureName : "");
            EmisGroup& grp = g_emisGroups[e.emissiveGroup];
            grp.area += (double)area;
            grp.members.push_back(emisKey);
            emisRederive(grp);   // rewrites THIS member and every sibling already resident

            if (Configuration.LogDistantPipeline) {
                // ⚠ ONE LINE PER TEXTURE, not the first N lines. A flat budget is worthless here and
                // that cost real time: a FLICKERING light re-captures its flame every few frames, and
                // 13 of 24 slots went to one blue candle flame re-logging itself while the fixture
                // actually under investigation never printed at all. textureName is interned
                // (g_textureNameMap), so the pointer is a stable per-texture key.
                static std::unordered_set<std::uint64_t> s_loggedTex;   // (texture, own light radius)
                // Textureless emissive shapes share one slot rather than one each — they are rare and
                // indistinguishable in the log anyway. (`this` is not available: free function.)
                static const char kNoTex[] = "";
                const void* texKey = e.textureName ? (const void*)e.textureName : (const void*)kNoTex;
                // Keyed by (texture, own light's radius): one texture serves several fixtures (the Vivec
                // lantern and light_de_streetlight_01 share Tx_Misc_lantern_paper_02 with different lights).
                const float qR = own->falloff[2] > 0.0f ? std::sqrt(3.25f / own->falloff[2]) : 0.0f;
                const std::uint64_t texRKey = ((std::uint64_t)(std::uintptr_t)texKey << 16) ^ (std::uint64_t)(std::uint32_t)qR;
                if (s_loggedTex.size() < 64 && s_loggedTex.insert(texRKey).second) {
                    // `area` is this PIECE; `grpArea`/`pieces` are the FIXTURE. gain is derived from the
                    // fixture, so a lantern's 8th facet re-derives the other 7 and all of them move.
                    // capGain is what emissiveForDraw() will actually ship with the current knobs — the
                    // number to compare against a dump, because the raw gain never reaches the frame.
                    float cg[3] = { e.emissiveGain[0], e.emissiveGain[1], e.emissiveGain[2] };
                    const float pk = (cg[0] > cg[1]) ? ((cg[0] > cg[2]) ? cg[0] : cg[2])
                                                     : ((cg[1] > cg[2]) ? cg[1] : cg[2]);
                    if (g_emissiveMaxK > 0.0f && pk > g_emissiveMaxK) {
                        const float k = g_emissiveMaxK / pk;
                        cg[0] *= k; cg[1] *= k; cg[2] *= k;
                    }
                    // ⚠ blend/matAlpha are here because a huge emissive can still land as nothing on
                    // screen: an ALPHA-BLENDED draw contributes `rgb*a + dst*(1-a)`, so a flame sprite
                    // whose alpha is low delivers a fraction of whatever radiance it was handed. When
                    // `draw=` is large and the frame is not, this is the next thing to read — and it
                    // separates "the gain never reached the draw" from "the draw could not deliver it".
                    LOG::logline(">> [emissive] fixture tex=%s emissive=(%.2f,%.2f,%.2f) light=(%.3f,%.3f,%.3f) "
                                 "d=%.1f r=%.1f tol=%.1f area=%.1f grpArea=%.1f pieces=%u "
                                 "gain=(%.2f,%.2f,%.2f) -> draw=(%.2f,%.2f,%.2f) [k_eff %.2f cap %.0f x%.2f] "
                                 "blend=%u/%u matAlpha=%.2f vCol=%u areaSrc=%s R=%.1f k=(%.4g,%.4g,%.4g)",
                                 e.textureName ? e.textureName : "(none)",
                                 e.matEmissive[0], e.matEmissive[1], e.matEmissive[2],
                                 own->diffuse[0], own->diffuse[1], own->diffuse[2],
                                 std::sqrt(bestD2), r, tol, area,
                                 (float)grp.area, (unsigned)grp.members.size(),
                                 e.emissiveGain[0], e.emissiveGain[1], e.emissiveGain[2],
                                 cg[0] * g_emissiveScale, cg[1] * g_emissiveScale, cg[2] * g_emissiveScale,
                                 kEmissiveFlux / (float)((grp.area > 1e-6) ? grp.area : 1e-6),
                                 g_emissiveMaxK, g_emissiveScale,
                                 (unsigned)e.srcBlend, (unsigned)e.destBlend,
                                 e.matDiffuse[3], (unsigned)e.vColSource,
                                 // `bound` means this is a particle sprite measured by its
                                 // silhouette, not by polygons — read k_eff with that in mind.
                                 areaFromBound ? "bound" : "tri",
                                 // The light's reach and falloff: the flux the fixture should carry
                                 // (devkit emissive-truth.py scores the gain against it).
                                 own->radius, own->falloff[0], own->falloff[1], own->falloff[2]);
                }
            }
        }

        // Does this object own a controller of the given RTTI type? MW chains an NiObjectNET's
        // controllers through TimeController::nextController; a shape/node/property carries a
        // handful at most. Bounded so a corrupt or cyclic chain cannot spin the frame.
        bool hasController(const NI::ObjectNET* obj, std::uintptr_t rtti) {
            if (!obj) return false;
            const NI::TimeController* c = obj->controllers.get();
            for (int i = 0; c && i < 16; ++i, c = c->nextController.get()) {
                if (c->isInstanceOfType(rtti)) return true;
            }
            return false;
        }

        // Is this NiZBufferProperty switching the depth TEST off? That — not the stencil — is the
        // mechanism behind the "fake hole" portals: the hull overwrites the occluder's depth, so it
        // must not be depth-tested against it. NIF 4.0.0.2 has no function field, only the flags
        // word (bit 0 = test enable, bit 1 = write enable), which is why the flag is the primary
        // reading and MW's synthesized testFunction is only accepted as a second opinion. Censused
        // across the install: hulls carry flags=2 (test OFF, write ON), ordinary shapes 1 or 3.
        bool zTestDisabled(const NI::ZBufferProperty* zp) {
            return (zp->flags & 0x1u) == 0
                || zp->testFunction == NI::ZBufferProperty::TestFunction::ALWAYS;
        }

        void extractMaterial(CachedGeometry& e, NI::TriBasedGeometry* geom) {
            e.d3dTexture  = nullptr;
            e.d3dOverlay  = nullptr;
            e.d3dDark     = nullptr;
            e.d3dDetail   = nullptr;
            e.d3dGlow     = nullptr;
            e.baseUV = e.darkUV = e.detailUV = e.glowUV = 0;
            e.textureName = nullptr;
            e.overlayTextureName = nullptr;
            e.darkTextureName = e.detailTextureName = e.glowTextureName = nullptr;
            e.alphaRef    = 0.0f;
            e.alphaTest   = false;
            e.blendEnable = false;
            e.texAnimated = false;
            e.matAnimated = false;
            e.alphaAnimated = false;
            e.twoSided    = false;   // single-sided (CULL_BACK) unless NiStencilProperty DRAW_BOTH
            // SK1 sky: default to the standard transparency blend; overwritten below from the
            // NiAlphaProperty flags when present. Only consumed for isSky entries (the Forge
            // sky pass); opaque/alpha-test draws ignore these.
            e.srcBlend    = static_cast<unsigned char>(D3DBLEND_SRCALPHA);
            e.destBlend   = static_cast<unsigned char>(D3DBLEND_INVSRCALPHA);
            // Default material: white diffuse/ambient, no emissive (texture-only
            // opaque). Overwritten below when the shape carries a MaterialProperty.
            e.matDiffuse[0]  = e.matDiffuse[1]  = e.matDiffuse[2]  = e.matDiffuse[3]  = 1.0f;
            e.matAmbient[0]  = e.matAmbient[1]  = e.matAmbient[2]  = e.matAmbient[3]  = 1.0f;
            e.matEmissive[0] = e.matEmissive[1] = e.matEmissive[2] = e.matEmissive[3] = 0.0f;
            e.emissiveGain[0] = e.emissiveGain[1] = e.emissiveGain[2] = 1.0f;   // no boost
            e.emissivePhys[0] = e.emissivePhys[1] = e.emissivePhys[2] = 1.0f;
            // Fixture grouping starts empty. NOT reset via emisUngroup here: this runs on the capture
            // path BEFORE computeEmissiveGain, which calls emisUngroup itself — clearing the key here
            // without touching the map would orphan this entry's area inside its old group and every
            // sibling would go permanently dim.
            e.emissiveFlux[0] = e.emissiveFlux[1] = e.emissiveFlux[2] = 0.0f;
            e.emisOwnRetry = 60;   // ~1 s of walks to find a LIGH fixture's own light (computeEmissiveGain)
            // Vertex-colour routing: MW's rule (2026-12-05). D3D fixed function defaults
            // D3DRS_DIFFUSEMATERIALSOURCE to D3DMCS_COLOR1, so vanilla MW takes diffuse — RGB AND
            // alpha — from the colour array whenever the shape has one, property or not; OpenMW does
            // the same (nifosg/nifloader.cpp: setColorMode(hasVertexColors ? AMBIENT_AND_DIFFUSE :
            // OFF), before any property is read). So a shape with colours and no NiVertexColorProperty
            // is source 2 here, and every source-2 shape's diffuse alpha is the VERTEX alpha:
            // MaterialProperty::alpha is dropped (vcolMWRule below, applied after the material read).
            //
            // History: until 12-05 the rule was PROPERTY-driven (no property = SOURCE_IGNORE, the
            // material's alpha kept), a deliberate divergence from 2026-08-01 for TR_velk.nif's mane
            // (white colours, alpha 1, material alpha 0.180 + blend: MW draws an opaque card). The
            // transcandle save showed its cost: vanilla light_de_candle_24's wax (material alpha 0.40,
            // vertex alpha 1) drew see-through. A scan of every NIF in use found 150 such shapes
            // (127 non-skinned: the vanilla wax/lantern glass, TR/OAAB glass and ice, a TR ceiling and
            // button.nif at material alpha 0 = invisible, 13 with vertex-alpha edge fades we ignored).
            // User call (12-05): MW faithful. MGE_VCOL_MW=0 = the old rule (read once at startup).
            //
            // The sky keeps its own routing (property-driven, material alpha kept): the host sky pass
            // replicates MW's star night-fade / cloud cross-fade through matDiffuse[3].
            const bool mwVcol = vcolMWRule() && !g_walkingSky;
            // THE COLOUR ARRAY, not the property, decides where alpha comes from: MW's PropertyState
            // carries an inherited default NiVertexColorProperty (source AMB_DIFF) on shapes that never
            // authored one, so vColSource is 2 on a shape WITHOUT colours too. D3D's COLOR1 source with
            // no colour stream falls back to the material, so such a shape keeps its material alpha
            // (seethrough save, 2026-12-06: tr_furn_de_rm_wallscrn's paper at 0.80, every blended prop
            // in the room at 1.00 since a9281104 - the paper drew opaque).
            const bool hasVcolArray = [&] { const auto* md = geom->getModelData().get(); return md && md->color; }();
            e.vColSource = (mwVcol && hasVcolArray) ? 2 : 0;   // property, when present, overrides below
            e.vcolRef = 0.0f;   // baked with the vertex data (the upload walk)

            auto* ps = reinterpret_cast<NI::PropertyState*>(geom->propertyState);
            if (!ps) return;

            if (ps->vertexColor) {
                e.vColSource = static_cast<uint8_t>(ps->vertexColor->source);  // 0 ignore, 1 emissive, 2 amb+diff
            }

            if (ps->material) {
                const auto* mp = ps->material;
                e.matDiffuse[0]  = mp->diffuse.r;  e.matDiffuse[1]  = mp->diffuse.g;
                e.matDiffuse[2]  = mp->diffuse.b;  e.matDiffuse[3]  = mp->alpha;
                e.matAmbient[0]  = mp->ambient.r;  e.matAmbient[1]  = mp->ambient.g;
                e.matAmbient[2]  = mp->ambient.b;  e.matAmbient[3]  = 1.0f;
                e.matEmissive[0] = mp->emissive.r; e.matEmissive[1] = mp->emissive.g;
                e.matEmissive[2] = mp->emissive.b; e.matEmissive[3] = 0.0f;
                // Animated material: a NiAlphaController (alpha) or NiMaterialColorController
                // (diffuse/ambient/emissive) rewrites this property over time. The write never
                // touches NiGeometryData, so revisionID does not move and this re-extract is never
                // triggered again — the values above would freeze at capture. Flag it so the
                // per-frame visit re-reads them (refreshAnimatedMaterial).
                // Tracked separately as well as folded into matAnimated: a NiAlphaController is the
                // authored statement "this shape's alpha is DRIVEN, and its resting value is 1.0".
                // That is the difference between a solid body wearing a blend flag so it can
                // dissolve on death (Dagoth Ur) and something authored translucent for good. The
                // host needs it to decide draw ORDER; matAnimated only decides whether to re-read.
                e.alphaAnimated = hasController(mp, NI::RTTIStaticPtr::NiAlphaController);
                e.matAnimated = e.alphaAnimated
                             || hasController(mp, NI::RTTIStaticPtr::NiMaterialColorController);
                // MW's rule (see the routing note above): diffuse from the vertex = alpha from the vertex.
                if (mwVcol && hasVcolArray && e.vColSource == 2) { e.matDiffuse[3] = 1.0f; }
            }

            if (ps->alpha) {
                const auto* ap = ps->alpha;
                e.alphaTest   = (ap->flags & NI::AlphaProperty::TEST_ENABLE_MASK) != 0;
                e.blendEnable = (ap->flags & NI::AlphaProperty::ALPHA_MASK) != 0;
                // TRANSLATED, not copied — see niAlphaTestRef. alphaTest stays the raw
                // TEST_ENABLE bit: it answers "does this shape carve holes with its texture
                // alpha", which is a statement about authoring intent that kSkinFlagAlphaTest
                // needs even when the function itself is one we drop to 0.
                e.alphaRef    = niAlphaTestRef(ap->flags, ap->alphaTestRef);
                // Sky blend factors (same translation the moon path uses).
                e.srcBlend  = static_cast<unsigned char>(niBlendToD3D(
                    (ap->flags & NI::AlphaProperty::SRC_BLEND_MASK)  >> NI::AlphaProperty::SRC_BLEND_POS));
                e.destBlend = static_cast<unsigned char>(niBlendToD3D(
                    (ap->flags & NI::AlphaProperty::DEST_BLEND_MASK) >> NI::AlphaProperty::DEST_BLEND_POS));
            }

            // NiStencilProperty draw mode → two-sided flag. DRAW_BOTH means MW disables
            // culling (thin double-sided geometry). Absent stencil or any other mode
            // (DRAW_CCW_OR_BOTH / DRAW_CCW / DRAW_CW) is single-sided → CULL_BACK in the
            // alpha pass. (DRAW_CW is reversed single-sided; rare — treated as CULL_BACK
            // for now, revisit if a shape reads inside-out.)
            // STENCIL "FAKE HOLE" PORTAL role, classified by MECHANISM (see CachedGeometry::
            // stencilRole). The property here is the ACCUMULATED one, which is the only reason this
            // works: half the family hangs the stencil on an NiNode with the geometry underneath.
            //
            // A hull must ALSO have the depth test switched off, because that — not the stencil — is
            // what erases the occluder. MW expresses it as an NiZBufferProperty whose test function
            // is ALWAYS. Requiring it keeps the Morrowind-Enhanced meshes (which use TEST_EQUAL for
            // an unrelated trick, depth-testing normally) out by construction.
            e.stencilRole = 0;
            if (ps->stencil) {
                const auto* sp = ps->stencil;
                e.twoSided = (sp->drawMode == NI::StencilProperty::DRAW_BOTH);
                if (sp->enabled) {
                    if (sp->testFunc == NI::StencilProperty::TEST_ALWAYS
                        && sp->passAction == NI::StencilProperty::ACTION_REPLACE) {
                        e.stencilRole = 1;      // MASK
                    } else if (sp->testFunc == NI::StencilProperty::TEST_EQUAL
                               && ps->zBuffer && zTestDisabled(ps->zBuffer)) {
                        e.stencilRole = 2;      // HULL (stencil EQUAL + depth test OFF)
                    }
                }
            }

            if (ps->texture) {
                const auto* baseMap = ps->texture->getBaseMap();
                if (baseMap && baseMap->texture) {
                    auto* tex = baseMap->texture.get();
                    if (tex->isInstanceOfType(NI::RTTIStaticPtr::NiSourceTexture)) {
                        auto* st = static_cast<NI::SourceTexture*>(tex);
                        e.textureName = st->fileName;
                        e.d3dTexture  = getDX9Texture(tex);
                        e.baseUV = baseMap->texCoordSet >= 3u ? 3u : static_cast<uint8_t>(baseMap->texCoordSet);
                        // The map's address mode (CLAMP_S_CLAMP_T .. WRAP_S_WRAP_T), shipped raw to
                        // the host — without it every draw sampled REPEAT and clamped meshes tiled.
                        e.baseClamp = static_cast<uint8_t>(baseMap->clampMode) & 3u;
                        registerTextureName(tex);   // AT3 reverse-map populate (base map)
                    }
                }
                // Flip-book detection. The controller hangs off the TEXTURING PROPERTY (not the
                // geometry, where findUVAnimController looks), and advancing it rebinds a
                // different NiSourceTexture without touching NiGeometryData — so the revisionID
                // rule that re-extracts every other texture change never fires here. Both
                // consumers then go stale: the reverse name map keeps the capture-time texture
                // (so an engine-drawn flip frame reaches captureAlphaDraw unnamed and falls back
                // to bindless slot 0 = host default WHITE), and a host-owned cached draw keeps
                // rendering the capture-time frame forever. Flag it; the refresh happens on the
                // per-frame visit paths.
                for (const NI::TimeController* c = ps->texture->controllers; c; c = c->nextController) {
                    if (c->isOfType(NI::RTTIStaticPtr::NiFlipController)) {
                        e.texAnimated = true;
                        // The controller carries the WHOLE book, and every source is already named
                        // at mesh load — so the frame list can be handed straight to the host as
                        // ONE Texture2DArray with nothing required of the mesh author. Doing it
                        // here (rather than per drawn frame) is what collapses a 300-frame book
                        // from 300 bindless slots to one descriptor. Idempotent per book; a refusal
                        // just leaves it on the per-slot path that refreshAnimatedTexture drives.
                        if (RenderProcess::wantsGeometryCapture()) {
                            registerFlipBookOf(static_cast<const NI::FlipController*>(c));
                        }
                        break;
                    }
                }
                // Multi-map siblings (dark/detail/glow) on the same property — the
                // PPL fixed-function blend the cache color pass reconstructs. Store
                // the D3D9 texture and the UV set it samples (its true texCoordSet,
                // clamped to 0..3). uploadEntry sizes the VB so every used set is
                // carried (e.g. the glow-mod detail map on set 2).
                auto captureMap = [&](NI::TexturingProperty::Map* map,
                                      IDirect3DTexture9*& outTex, uint8_t& outUV,
                                      const char*& outName, uint8_t& outClamp) {
                    if (!map || !map->texture) return;
                    auto* mtex = map->texture.get();
                    if (!mtex->isInstanceOfType(NI::RTTIStaticPtr::NiSourceTexture)) return;
                    IDirect3DTexture9* d3d = getDX9Texture(mtex);
                    if (!d3d) return;
                    outTex = d3d;
                    // The map's texture is a confirmed NiSourceTexture — also record its
                    // source filename so the Forge path can resolve it to a bindless slot.
                    outName = static_cast<NI::SourceTexture*>(mtex)->fileName;
                    registerTextureName(mtex);   // AT3 reverse-map populate (dark/detail/glow)
                    // Store the map's TRUE UV set (clamped to 3 — FFE texcoordIndex is
                    // 2-bit / FVF carries <=4 sets). uploadEntry sizes the VB to cover it.
                    outUV  = map->texCoordSet >= 3u ? 3u : static_cast<uint8_t>(map->texCoordSet);
                    // Per-map address mode — each stage carries its OWN (a glow map can clamp over a
                    // wrapping base), so this cannot be hoisted to one value per shape.
                    outClamp = static_cast<uint8_t>(map->clampMode) & 3u;
                };
                captureMap(ps->texture->getDarkMap(),   e.d3dDark,   e.darkUV,   e.darkTextureName,   e.darkClamp);
                captureMap(ps->texture->getDetailMap(), e.d3dDetail, e.detailUV, e.detailTextureName, e.detailClamp);
                captureMap(ps->texture->getGlowMap(),   e.d3dGlow,   e.glowUV,   e.glowTextureName,   e.glowClamp);

                // (The enchanted-item GLOSS probe deliberately does NOT live here: extractMaterial is
                // revision-gated, and MW attaches the enchant effect to an already-captured shape
                // without touching NiGeometryData — the same capture-once trap as matAnimated — so a
                // probe on this path would never fire for the very case it is meant to observe. It
                // runs in the per-frame glow pass instead, where the state is live by construction.)

                // Terrain decal overlay: maps[6] = DECAL_1 (the second land texture
                // for splat blending). Present on multi-texture terrain patches.
                if (ps->texture->maps.getEndIndex() > 6u) {
                    const auto* decalMap = ps->texture->maps.at(6);
                    if (decalMap && decalMap->texture) {
                        auto* dtex = decalMap->texture.get();
                        if (dtex->isInstanceOfType(NI::RTTIStaticPtr::NiSourceTexture)) {
                            e.d3dOverlay = getDX9Texture(dtex);
                            // Record the overlay source filename so the Forge path can
                            // resolve it to a bindless slot (same cast captureMap uses).
                            e.overlayTextureName = static_cast<NI::SourceTexture*>(dtex)->fileName;
                            registerTextureName(dtex);   // AT3 reverse-map populate (decal overlay)
                        }
                    }
                }
            }

            // Last: needs matEmissive (read above) and, for the diagnostic logline, the
            // captured base texture name. Materials are captured once per cache entry, so
            // the gain is derived here and applied per draw by emissiveForDraw().
            computeEmissiveGain(e, geom);
        }

        // The entry's texture names, read again from the live shape. They point into Morrowind's NiSourceTextures, which our
        // reference on the SHAPE does not keep: a save load can give a shape that stays new textures and free the old ones, names
        // included (12-23: AV in the grid prefetch, 13 reloads in, on a restored exterior's entry). True = something moved.
        bool refreshTextureNames(CachedGeometry& e, NI::TriBasedGeometry* geom) {
            auto* ps = reinterpret_cast<NI::PropertyState*>(geom->propertyState);
            NI::TexturingProperty* tp = ps ? ps->texture : nullptr;
            bool moved = false;
            auto again = [&](const NI::TexturingProperty::Map* map, const char*& name, IDirect3DTexture9*& d3d) {
                if (!name) { return; }   // the map was not captured
                NI::Texture* tex = map ? map->texture.get() : nullptr;
                if (!tex || !tex->isInstanceOfType(NI::RTTIStaticPtr::NiSourceTexture)) { name = nullptr; d3d = nullptr; moved = true; return; }
                const char* now = static_cast<NI::SourceTexture*>(tex)->fileName;
                if (now == name) { return; }
                name = now;
                if (IDirect3DTexture9* t = getDX9Texture(tex)) { d3d = t; }
                registerTextureName(tex);
                moved = true;
            };
            again(tp ? tp->getBaseMap() : nullptr,   e.textureName,       e.d3dTexture);
            again(tp ? tp->getDarkMap() : nullptr,   e.darkTextureName,   e.d3dDark);
            again(tp ? tp->getDetailMap() : nullptr, e.detailTextureName, e.d3dDetail);
            again(tp ? tp->getGlowMap() : nullptr,   e.glowTextureName,   e.d3dGlow);
            again(tp && tp->maps.getEndIndex() > 6u ? tp->maps.at(6) : nullptr, e.overlayTextureName, e.d3dOverlay);
            return moved;
        }

        // Per-frame refresh for e.texAnimated entries (NiFlipController flip books). Deliberately
        // NOT a full extractMaterial: that re-derives the emissive gain, which scans the whole
        // point-light snapshot and re-integrates the shape's triangle area — neither of which can
        // change when a flip controller merely advances a frame, and this runs every frame the
        // shape is drawn. Only the bound BASE map moves; the dark/detail/glow siblings and every
        // property flag are untouched by the controller.
        //
        // Both stale consumers are fixed by the two writes below:
        //   - registerTextureName  -> captureAlphaDraw can resolve this frame's GPU texture to its
        //                             source name, instead of falling back to bindless slot 0
        //                             (host default white — a fully opaque WHITE QUAD, which is
        //                             what a strobing flip book looks like on screen);
        //   - textureName/d3dTexture -> a host-OWNED cached draw re-resolves its bindless slot
        //                             (SlotInfo keys on the name POINTER) and so animates instead
        //                             of freezing on the capture-time frame.
        void refreshAnimatedTexture(CachedGeometry& e, NI::TriBasedGeometry* geom) {
            auto* ps = reinterpret_cast<NI::PropertyState*>(geom->propertyState);
            if (!ps || !ps->texture) return;
            // The GLOW map too (12-05): a NiFlipController animates whichever map its affectedMap names,
            // and pc_auroran's chest carries its flip book as base AND glow. Same keep-on-null rule.
            if (const auto* glowMap = ps->texture->getGlowMap(); glowMap && glowMap->texture
                && glowMap->texture->isInstanceOfType(NI::RTTIStaticPtr::NiSourceTexture)) {
                auto* gt = glowMap->texture.get();
                IDirect3DTexture9* gd = getDX9Texture(gt);
                if (gd && gd != e.d3dGlow) {
                    e.glowTextureName = static_cast<NI::SourceTexture*>(gt)->fileName;
                    e.d3dGlow = gd;
                    registerTextureName(gt);
                }
            }
            const auto* baseMap = ps->texture->getBaseMap();
            if (!baseMap || !baseMap->texture) return;
            auto* tex = baseMap->texture.get();
            if (!tex->isInstanceOfType(NI::RTTIStaticPtr::NiSourceTexture)) return;
            IDirect3DTexture9* d3d = getDX9Texture(tex);
            // Null = MW has not uploaded this flip frame yet (rendererData still absent). Keep the
            // previous frame's texture rather than blanking the entry — the next visit retries,
            // and a one-frame-stale flip frame is invisible next to a white quad.
            if (!d3d || d3d == e.d3dTexture) return;
            e.textureName = static_cast<NI::SourceTexture*>(tex)->fileName;
            e.d3dTexture  = d3d;
            registerTextureName(tex);
        }

        // Animated material re-read — the per-frame twin of refreshAnimatedTexture, for shapes whose
        // NiMaterialProperty carries a NiAlphaController / NiMaterialColorController (e.matAnimated).
        //
        // Deliberately NOT a full extractMaterial: that re-resolves every texture map, re-registers
        // texture names (which crosses the produce-worker / MAIN boundary — see the registerTextureName
        // threading note) and re-derives the emissive gain from the scene's lights. None of that can
        // have changed, and doing it per frame on every enchanted item would be a real cost. This
        // touches the four material colours and nothing else.
        void refreshAnimatedMaterial(CachedGeometry& e, NI::TriBasedGeometry* geom) {
            auto* ps = reinterpret_cast<NI::PropertyState*>(geom->propertyState);
            if (!ps || !ps->material) return;
            const auto* mp = ps->material;
            e.matDiffuse[0]  = mp->diffuse.r;  e.matDiffuse[1]  = mp->diffuse.g;
            e.matDiffuse[2]  = mp->diffuse.b;  e.matDiffuse[3]  = mp->alpha;
            if (e.vColSource == 2 && vcolMWRule() && !e.isSky) {   // MW: vertex alpha, when there ARE vertex colours (extractMaterial)
                const auto* md = geom->getModelData().get();
                if (md && md->color) { e.matDiffuse[3] = 1.0f; }
            }
            e.matAmbient[0]  = mp->ambient.r;  e.matAmbient[1]  = mp->ambient.g;
            e.matAmbient[2]  = mp->ambient.b;
            e.matEmissive[0] = mp->emissive.r; e.matEmissive[1] = mp->emissive.g;
            e.matEmissive[2] = mp->emissive.b;
        }

        // Vertex layout matching MorrowindVertIn (depth/shadow VS input).
        // D3DFVF_XYZ | D3DFVF_NORMAL | D3DFVF_DIFFUSE | D3DFVF_TEX1, stride 36.
        struct DepthVertex {
            float x, y, z;    // POSITION  (12)
            float nx, ny, nz; // NORMAL    (12, model-space; depth/shadow ignore, color pass lights)
            DWORD color;       // DIFFUSE   ( 4, 0xFFFFFFFF — hasVCol=false, unused)
            float u, v;        // TEXCOORD0 ( 8, from UV set 0)
        };
        static_assert(sizeof(DepthVertex) == 36, "DepthVertex size mismatch");
        // Multi-map shapes append extra UV sets after the TEXCOORD0 of DepthVertex
        // (stride = kVBStridePos + 8*uvSetCount). uploadEntry writes them with a
        // generic byte-offset writer rather than a fixed struct, so 1..4 UV sets
        // share one code path; the depth/shadow VS read only TEXCOORD0.

        // S5b: struct SkinnedVertex (the stride-56 DX9 skinned mirror layout) lived here.
        // The wire layout the host reads is IPC::SkinnedVertexWire (ipc/geomwire.h).

        // NiUVController takeover: find an ACTIVE NiUVController that animates the UV OFFSETS
        // of this shape. The engine applies such a controller by rewriting the mesh's vertex UV
        // array every update tick (revisionID bump -> D3D9 VB rebuild + blocking geom-RPC
        // reship — the GitD night-collapse class). Instead the key track ships ONCE and the
        // Forge host scrolls (and, for animated TILING, scales) the UVs in-shader from sim time.
        // Returns nullptr when absent or when nothing animates.
        NI::UVController* findUVAnimController(NI::TriBasedGeometry* geom) {
            for (NI::TimeController* c = geom->controllers; c; c = c->nextController) {
                if ((c->flags & NI::TimeControllerFlags::Active) == 0) { continue; }
                if (!c->isOfType(NI::RTTIStaticPtr::NiUVController)) { continue; }
                auto* uvc = static_cast<NI::UVController*>(c);
                NI::UVData* d = uvc->uvData.get();
                if (!d) { return nullptr; }
                if (d->UOffsetData.numKeys < 2 && d->VOffsetData.numKeys < 2
                    && d->UTilingData.numKeys < 2 && d->VTilingData.numKeys < 2) {
                    return nullptr;   // constant offsets and tiling — nothing animates
                }
                return uvc;
            }
            return nullptr;
        }

        // Extract one NiUVData float-key track as linear (time, value) pairs. Linear keys
        // (type 1, stride 8) ship as-is; bezier keys (type 2, stride 16: t/v/forward/backward)
        // are Hermite-RESAMPLED to linear at 15 Hz over the track's own time span; TBC keys
        // (type 3, stride 20) fall back to a linear walk of their (t, v) lanes (log once —
        // base-game UV anims are linear/bezier). Unknown types clear the output.
        void extractUVTrack(const NI::UVData::KeyData& kd,
                            std::vector<std::pair<float, float>>& out) {
            out.clear();
            if (!kd.keys || kd.numKeys == 0) { return; }
            const auto* bytes = static_cast<const uint8_t*>(kd.keys);
            const uint32_t n = kd.numKeys;
            if (kd.type == 1) {                       // linear {t, v}
                out.reserve(n);
                for (uint32_t i = 0; i < n; ++i) {
                    const float* k = reinterpret_cast<const float*>(bytes + (size_t)i * 8);
                    out.emplace_back(k[0], k[1]);
                }
            } else if (kd.type == 2) {                // bezier {t, v, forward, backward}
                // TANGENT CONVENTION (2026-07-19): MW's runtime treats a key's BACKWARD tangent as
                // the OUTGOING (segment-start) slope and its FORWARD tangent as the INCOMING
                // (segment-end) slope — the OPPOSITE of niflib. Proven on ex_vivec_waterfall_01:
                // the VOffset ramp stores its real slope (-3) in key0.backward + key1.forward and
                // 0 in key0.forward + key1.backward. Feeding (a.fwd, b.bwd) into the Hermite basis
                // gave both end tangents = 0 → an ease-in/ease-out ramp (visible as a waterfall
                // that slows then speeds each loop); (a.bwd, b.fwd) reproduces MW's exact linear
                // constant-speed scroll. So the h10 (start) term takes a.bwd, the h11 (end) b.fwd.
                struct BK { float t, v, fwd, bwd; };
                auto keyAt = [&](uint32_t i) {
                    BK k; std::memcpy(&k, bytes + (size_t)i * 16, sizeof(k)); return k;
                };
                const float t0 = keyAt(0).t, t1 = keyAt(n - 1).t;
                const float span = t1 - t0;
                if (span <= 0.0f || n < 2) { out.emplace_back(t0, keyAt(0).v); return; }
                uint32_t samples = (uint32_t)(span * 15.0f) + 2u;   // ~15 Hz, ends inclusive
                if (samples > 512u) { samples = 512u; }
                out.reserve(samples);
                uint32_t seg = 0;
                for (uint32_t s = 0; s < samples; ++s) {
                    const float t = t0 + span * ((float)s / (float)(samples - 1));
                    while (seg + 2 < n && keyAt(seg + 1).t <= t) { ++seg; }
                    const BK a = keyAt(seg), b = keyAt(seg + 1);
                    const float dt = b.t - a.t;
                    const float u = dt > 0.0f ? (t - a.t) / dt : 0.0f;
                    const float u2 = u * u, u3 = u2 * u;
                    const float v = (2*u3 - 3*u2 + 1) * a.v + (-2*u3 + 3*u2) * b.v
                                  + (u3 - 2*u2 + u) * a.bwd + (u3 - u2) * b.fwd;
                    out.emplace_back(t, v);
                }
            } else if (kd.type == 3) {                // TBC {t, v, tension, bias, continuity}
                static bool warnedTBC = false;
                if (!warnedTBC) {
                    warnedTBC = true;
                    LOG::logline("-- [uvanim] TBC UV keys approximated as linear");
                }
                out.reserve(n);
                for (uint32_t i = 0; i < n; ++i) {
                    const float* k = reinterpret_cast<const float*>(bytes + (size_t)i * 20);
                    out.emplace_back(k[0], k[1]);
                }
            }
        }

        // Build the GeomUVAnimWire blob (header + U keys + V keys) shipped once with the mesh.
        // Returns false (empty out) when nothing usable — the caller then keeps the engine
        // reship path (and must NOT exclude the UV component from the content gate).
        //
        // `undoU`/`undoV` come back as the controller's CURRENT offsets and `undoSU`/`undoSV` as
        // its CURRENT tiling (1 when that axis has no tiling track), for the caller to remove from
        // the vertex UVs it uploads (see the ORIGINAL-UV rule below). The wire's baseU/baseV ship
        // as ZERO, because after that removal there is no capture-time offset left to cancel.
        bool buildUVAnimPayload(NI::UVController* uvc, uint8_t uvSetCount,
                                std::vector<uint8_t>& out, float& undoU, float& undoV,
                                float& undoSU, float& undoSV) {
            out.clear();
            NI::UVData* d = uvc->uvData.get();
            if (!d) { return false; }
            static std::vector<std::pair<float, float>> uKeys, vKeys, suKeys, svKeys;  // single-threaded walk
            extractUVTrack(d->UOffsetData, uKeys);
            extractUVTrack(d->VOffsetData, vKeys);
            extractUVTrack(d->UTilingData, suKeys);
            extractUVTrack(d->VTilingData, svKeys);
            if (uKeys.size() < 2 && vKeys.size() < 2 && suKeys.size() < 2 && svKeys.size() < 2) { return false; }
            const size_t bytes = sizeof(IPC::GeomUVAnimWire)
                               + 8u * (uKeys.size() + vKeys.size() + suKeys.size() + svKeys.size());
            if (bytes > 0xFFFFu) { return false; }   // uvAnimBytes is uint16 (never hit in practice)

            IPC::GeomUVAnimWire w = {};
            const uint8_t maxSet = uvSetCount ? (uint8_t)(uvSetCount - 1) : 0u;
            w.setIndex  = uvc->textureSet < maxSet ? (uint8_t)uvc->textureSet : maxSet;
            // TimeController cycleType bits 1-2: Loop=0 / Reverse=2 / Clamp=4 -> 0/1/2.
            w.cycleType = (uint8_t)((uvc->flags & NI::TimeControllerFlags::CycleTypeMask) >> 1);
            // CLAMP in an MW NIF does NOT mean "play once and stop" — it means "the animation
            // manager owns my time". NiTimeController::computeScaledTime measures from startTime
            // (NITimeController.h:0x1C), and MW re-start()s these controllers, which rebases it and
            // replays the window. The host has no manager: it free-runs t = sim time, so a CLAMP
            // track pins at keyMax forever. heart_akulakhan's forcefield is the repro — it scrolled
            // for 8.6s and froze while MW's looped.
            //
            // A restart is only INVISIBLE if the track is seamless: net offset a whole number of
            // texture wraps, so the last frame and the first are the same image. That is the
            // artist's own tell that a loop was intended, and it is exactly what the vanilla CLAMP
            // tracks look like (heart_akulakhan: +6.000 and +3.000 on both axes). So promote a
            // seamless CLAMP to LOOP and leave a ragged one genuinely clamped.
            //
            // Census (tools/uv-controller-census.py, 43977 NIFs, 1482 NiUVControllers): of the
            // offset-only CLAMP tracks, 48 are seamless and 3 are ragged — e/magic_area_rest.nif
            // (net -1.750) and oj/me/lightn_strike.nif (net -0.500), both transient spell VFX that
            // are re-created per cast. Those 3 keep clamping. Zero net counts as seamless: a track
            // that returns to its start value restarts most continuously of all.
            if (w.cycleType == 2) {
                auto seamless = [](const std::vector<std::pair<float, float>>& k) {
                    if (k.size() < 2) { return true; }        // no track on this axis constrains it
                    const float net = k.back().second - k.front().second;
                    return std::fabs(net - std::round(net)) < 1e-3f;
                };
                // Tiling tracks must come back to their start value too (a scale that jumps at
                // the restart is a visible pop) — net 0, not a whole number of wraps.
                auto returns = [](const std::vector<std::pair<float, float>>& k) {
                    return k.size() < 2 || std::fabs(k.back().second - k.front().second) < 1e-3f;
                };
                if (seamless(uKeys) && seamless(vKeys) && returns(suKeys) && returns(svKeys)) { w.cycleType = 0; }
            }
            w.keyCountU  = (uint16_t)uKeys.size();
            w.keyCountV  = (uint16_t)vKeys.size();
            w.keyCountSU = (uint16_t)suKeys.size();
            w.keyCountSV = (uint16_t)svKeys.size();
            w.frequency = uvc->frequency;
            w.phase     = uvc->phase;
            w.keyMin    = uvc->lowKeyFrame;
            w.keyMax    = uvc->highKeyFrame;
            // ORIGINAL-UV RULE. We used to ship the controller's current offsets as baseU/baseV and
            // let the host cancel them (eval(t) - base). That is only exact if the vertex UVs we
            // captured had EXACTLY those offsets applied — and nothing enforces that pairing. MW
            // stops rewriting an off-screen object's UV array while the controller keeps running,
            // so the two drift apart in proportion to time spent unrendered: lava tiles came back
            // from off-screen further and further out of phase, permanently.
            //
            // So hand the offsets back instead and let the caller SUBTRACT them from the uploaded
            // UVs, recovering the artist's untouched coordinates (MW writes u' = u - offU and
            // v' = v + offV, hence the asymmetry at the call site). The uploaded mesh then carries
            // no timestamp at all and the host evaluates absolutely, so a tile can sit off-screen
            // for an hour and return in phase.
            undoU = uvc->currentUOffset;
            undoV = uvc->currentVOffset;
            // An axis with no tiling track is untouched by MW (tile 1), whatever the field holds.
            undoSU = (!suKeys.empty() && uvc->currentUTiling > 1e-4f) ? uvc->currentUTiling : 1.0f;
            undoSV = (!svKeys.empty() && uvc->currentVTiling > 1e-4f) ? uvc->currentVTiling : 1.0f;
            w.baseU     = 0.0f;
            w.baseV     = 0.0f;

            out.resize(bytes);
            uint8_t* dst = out.data();
            std::memcpy(dst, &w, sizeof(w));                       dst += sizeof(w);
            if (!uKeys.empty()) {
                std::memcpy(dst, uKeys.data(), uKeys.size() * 8);  dst += uKeys.size() * 8;
            }
            if (!vKeys.empty()) {
                std::memcpy(dst, vKeys.data(), vKeys.size() * 8);  dst += vKeys.size() * 8;
            }
            if (!suKeys.empty()) {
                std::memcpy(dst, suKeys.data(), suKeys.size() * 8); dst += suKeys.size() * 8;
            }
            if (!svKeys.empty()) {
                std::memcpy(dst, svKeys.data(), svKeys.size() * 8);
            }
            return true;
        }

        void uploadEntry(CachedGeometry& e, NI::TriBasedGeometry* geom,
                         NI::TriBasedGeometryData* data, uint32_t key) {
            const auto vertexCount = static_cast<uint32_t>(data->getActiveVertexCount());
            const auto triCount    = static_cast<uint32_t>(data->getActiveTriangleCount());

            const auto* mv = data->vertex;          // model-space, always present

            // Invalid geometry — drop any stale buffers so the entry is skipped.
            if (!vertexCount || !triCount || !mv) {
                releaseEntry(e);
                return;
            }

            // Reship probe: uploadEntry only runs on first upload or a revision bump, so an
            // entry passing through here EVERY walk means an engine controller bumps
            // data->revisionID per frame — and each rebuild re-ships the part to the Forge
            // host over the blocking geom RPC (the [hb] geom= floor; seen live as one slot
            // rev++ every frame in the host log). Name the offender once so the source can
            // be fixed or rerouted to the dynamic ring.
            {
                struct ReshipStreak { uint32_t lastWalk; uint32_t streak; bool logged; };
                static std::unordered_map<uint32_t, ReshipStreak> s_reship;
                auto& rs = s_reship[key];
                rs.streak = (rs.lastWalk + 1 == g_walkSerial) ? rs.streak + 1 : 1;
                rs.lastWalk = g_walkSerial;
                if (rs.streak == 120 && !rs.logged) {
                    rs.logged = true;
                    const char* nm = geom->getName();
                    NI::Node* p1 = geom->parentNode;
                    NI::Node* p2 = p1 ? p1->parentNode : nullptr;
                    NI::Node* p3 = p2 ? p2->parentNode : nullptr;
                    LOG::logline("!! [reship] every-walk rebuild: key=%08X v=%u tri=%u rev=%u shape='%s' parents='%s' <- '%s' <- '%s'",
                                 key, vertexCount, triCount, (unsigned)data->revisionID,
                                 (nm && *nm) ? nm : "?",
                                 (p1 && p1->getName()) ? p1->getName() : "?",
                                 (p2 && p2->getName()) ? p2->getName() : "?",
                                 (p3 && p3->getName()) ? p3->getName() : "?");
                }
            }

            // UV-set count: carry as many sets as the maps actually use (the glow-mod
            // windows put base/dark on sets 0/1 and the detail map on set 2). The maps'
            // texCoordSets were captured in extractMaterial (which runs first). Bound by
            // the mesh's own set count and 4 (FFE texcoordIndex is 2-bit). Per-set blocks
            // are contiguous in textureCoords — set s starts at +s*storedVerts, sized by
            // the data's stored vertexCount. Single-UV geometry resolves to count 1.
            // Landscape excluded: terrain splats via d3dOverlay and its passes bind the
            // single-UV stride unconditionally.
            const uint16_t storedVerts = data->vertexCount;
            uint8_t maxMapUV = e.baseUV;
            if (e.d3dDark)   maxMapUV = std::max(maxMapUV, e.darkUV);
            if (e.d3dDetail) maxMapUV = std::max(maxMapUV, e.detailUV);
            if (e.d3dGlow)   maxMapUV = std::max(maxMapUV, e.glowUV);
            const uint8_t availSets = data->textureCoords
                ? static_cast<uint8_t>(std::min<unsigned>(data->textureSets, 4u)) : 1u;
            uint8_t uvSetCount = std::min<uint8_t>(static_cast<uint8_t>(maxMapUV + 1), availSets);
            if (uvSetCount < 1 || g_walkingLandscape) uvSetCount = 1;

            // NiUVController takeover: build the key-track payload BEFORE the content gate so
            // the gate can drop the UV component from its hash — the engine's per-tick UV
            // rewrite then short-circuits the ENTIRE rebuild+reship above instead of only
            // absorbing identical frames. Payload-build failure (or an unsupported controller)
            // leaves the vector empty -> no exclusion, engine reship path unchanged. Sky keeps
            // its own SK3 scroll-diff mechanism; FP and landscape have no host id stamping.
            static std::vector<uint8_t> uvAnimPayload;   // single-threaded cache walk
            uvAnimPayload.clear();
            // The controller offsets to REMOVE from the uploaded UVs (ORIGINAL-UV rule, see
            // buildUVAnimPayload). MW writes u' = u - offU but v' = v + offV, so undoing them is
            // `u + undoU` and `v - undoV` — the asymmetry is MW's, matching the negated U delta in
            // the host's uvAnimIdFor.
            float uvUndoU = 0.0f, uvUndoV = 0.0f, uvUndoSU = 1.0f, uvUndoSV = 1.0f;
            uint8_t uvAnimSet = 0;
            if (!g_walkingSky && !g_walkingFP && !g_walkingLandscape && data->textureCoords) {
                if (NI::UVController* uvc = findUVAnimController(geom)) {
                    if (buildUVAnimPayload(uvc, uvSetCount, uvAnimPayload, uvUndoU, uvUndoV, uvUndoSU, uvUndoSV)) {
                        uvAnimSet = ((const IPC::GeomUVAnimWire*)uvAnimPayload.data())->setIndex;
                    }
                }
            }
            const bool hasUVAnim = !uvAnimPayload.empty();

            // Part A upload accounting: tag WHY this part reships (new vs which array changed) so
            // the [uploads] heartbeat + host panel can break the per-frame host-geom cost down by
            // cause. Set from the content gate below; kUpTopo overrides on a size/stride change.
            int uploadCat = RenderProcess::kUpNew;

            // Content-identity gate (NightDaySwitch finding, 2026-07-17): a mod can bump
            // data->revisionID EVERY frame on hundreds of parts without changing a byte —
            // the glow-windows day/night switch does exactly that at night (235 4-vert
            // window quads, named by the [reship] probe), and each spurious bump costs a
            // D3D9 VB rebuild here AND a client-blocking geom-RPC reship. Hash the source
            // arrays; identical content ⇒ consume the revision stamp and skip everything.
            // Real animation (morph heads, sky vcol fades) hashes differently and passes
            // through unchanged, so this can never drop a genuine update.
            // 1b-0 probe (MGE_GEOM_CONTENT_PROBE): this gate's hash and the wire build below are
            // timed and reported per load next to the dedup hash ([geom-src]).
            const bool probeOn = RenderProcess::contentProbeOn();
            double gateMs = 0.0, wireMs = -1.0;
            // Skip only if the content is unchanged AND the one output a consumer still
            // wants is already produced: the host ship (if wantsGeometryCapture).
            // (S5b: a second term covered the DX9 mirror VB, which no longer exists.)
            const bool haveHost = e.hostUploaded || !RenderProcess::wantsGeometryCapture();
            const bool gateFirst = !haveHost;

            struct ContentSig { uint64_t h; uint64_t hc[5]; uint32_t lastChangeWalk; bool loggedDiff; bool valid; };
            static std::unordered_map<uint32_t, ContentSig> s_contentSig;
            // LAZY GATE (geometry dedup 1b-2, tasks/forge-geometry-dedup.md). Without the host ship
            // the skip above can never fire, so on a first sight the hash only STORED a reference
            // for the next bump — 130 ms of byte-FNV per exterior return, 37 ms of it on the return
            // frame (1b-0). Instead, mark any stored sig stale and hash nothing; the first bump
            // after the ship then has nothing to compare against, so it ships once and stores the
            // reference (one extra reship per spurious-bump mesh per load). The sig is kept, not
            // erased, so its once-per-mesh [reship-diff] latch survives loads.
            // MGE_GATE_LAZY=0 = the old eager hash (A/B arm).
            static const bool s_lazyGate = [] {
                char v[8] = {};
                const bool off = GetEnvironmentVariableA("MGE_GATE_LAZY", v, sizeof(v)) > 0 && v[0] == '0';
                LOG::logline(">> [gate] content gate on first sight: %s", off ? "EAGER (MGE_GATE_LAZY=0)" : "lazy");
                return !off;
            }();
            auto it = s_contentSig.find(key);
            if (s_lazyGate && !haveHost) {
                if (it != s_contentSig.end()) { it->second.valid = false; }
            } else {
                auto fnv = [](const void* p, size_t n, uint64_t h) {
                    const uint8_t* b = static_cast<const uint8_t*>(p);
                    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
                    return h;
                };
                constexpr uint64_t kFnvBasis = 1469598103934665603ull;
                // Per-component hashes: the combined value drives the skip; the parts tell
                // the [reship-diff] log WHICH array a per-frame animator actually rewrites
                // (pos/nrm/vcol/uv/tri) — the artist-facing answer.
                uint64_t hc[5] = { kFnvBasis, kFnvBasis, kFnvBasis, kFnvBasis, kFnvBasis };
                uint64_t h;
                const double tGate0 = probeOn ? RenderProcess::contentProbeClockMs() : 0.0;
                {
                    MGE_ZoneScopedN("GeomCache:gateHash");
                    hc[0] = fnv(mv, vertexCount * sizeof(mv[0]), hc[0]);
                    if (data->normal) hc[1] = fnv(data->normal, vertexCount * sizeof(data->normal[0]), hc[1]);
                    if (data->color)  hc[2] = fnv(data->color,  vertexCount * sizeof(data->color[0]), hc[2]);
                    if (data->textureCoords) {
                        for (uint8_t s = 0; s < uvSetCount; ++s) {
                            hc[3] = fnv(data->textureCoords + (uint32_t)s * storedVerts,
                                        vertexCount * sizeof(data->textureCoords[0]), hc[3]);
                        }
                    }
                    if (const auto* tl = data->getTriList()) hc[4] = fnv(tl, (size_t)triCount * 6u, hc[4]);
                    const uint32_t counts[3] = { vertexCount, triCount, uvSetCount };
                    h = fnv(counts, sizeof(counts), kFnvBasis);
                    // NiUVController takeover: the host animates this shape's UVs from the shipped
                    // key track, so the engine's per-tick UV rewrites must NOT read as "content
                    // changed" — exclude the UV component from the skip hash. hc[3] is still
                    // computed for the [reship-diff] component log.
                    for (int c = 0; c < 5; ++c) {
                        if (c == 3 && hasUVAnim) { continue; }
                        h = fnv(&hc[c], sizeof(hc[c]), h);
                    }
                }

                if (probeOn) { gateMs = RenderProcess::contentProbeClockMs() - tGate0; }
                const bool sigValid = (it != s_contentSig.end()) && it->second.valid;
                if (sigValid && it->second.h == h && haveHost) {
                    e.revisionID = data->revisionID;   // consume the spurious bump
                    if (probeOn) { RenderProcess::noteCaptureCostMs(false, gateMs, -1.0); }
                    return;
                }
                if (sigValid) {
                    // Part A: tag the dominant changed component for the upload breakdown. uv first
                    // (a uv change here after the takeover is the unmigrated remainder / leak), then
                    // pos (morph + particle regen), vcol, tri, normals.
                    if      (it->second.hc[3] != hc[3]) uploadCat = RenderProcess::kUpUvLeak;
                    else if (it->second.hc[0] != hc[0]) uploadCat = RenderProcess::kUpMorph;
                    else if (it->second.hc[2] != hc[2]) uploadCat = RenderProcess::kUpVcol;
                    else if (it->second.hc[4] != hc[4]) uploadCat = RenderProcess::kUpTopo;
                    else                                uploadCat = RenderProcess::kUpOther;
                    // Content really changed under a revision bump. Name the changed
                    // component(s) + the tick interval once per mesh — this is the
                    // "which animation method" answer for content authors.
                    if (!it->second.loggedDiff) {
                        it->second.loggedDiff = true;
                        char comps[24]; int off = 0;
                        static const char* kCompName[5] = { "pos", "nrm", "vcol", "uv", "tri" };
                        for (int c = 0; c < 5; ++c) {
                            if (it->second.hc[c] != hc[c]) {
                                off += std::snprintf(comps + off, sizeof(comps) - off, "%s%s",
                                                     off ? "+" : "", kCompName[c]);
                            }
                        }
                        const char* nm = geom->getName();
                        LOG::logline("!! [reship-diff] key=%08X changed=%s interval=%u walks v=%u shape='%s'",
                                     key, off ? comps : "counts", g_walkSerial - it->second.lastChangeWalk,
                                     vertexCount, (nm && *nm) ? nm : "?");
                    }
                    it->second.h = h;
                    std::memcpy(it->second.hc, hc, sizeof(hc));
                    it->second.lastChangeWalk = g_walkSerial;
                } else {
                    // No reference to compare: a first sight (eager), or the first bump after a lazy
                    // first sight — that one is a RESHIP, so it is not booked as new.
                    if (e.hostUploaded) { uploadCat = RenderProcess::kUpOther; }
                    if (it != s_contentSig.end()) {
                        it->second.h = h;
                        std::memcpy(it->second.hc, hc, sizeof(hc));
                        it->second.lastChangeWalk = g_walkSerial;
                        it->second.valid = true;
                    } else {
                        ContentSig sig = {};
                        sig.h = h;
                        std::memcpy(sig.hc, hc, sizeof(hc));
                        sig.lastChangeWalk = g_walkSerial;
                        sig.valid = true;
                        s_contentSig.emplace(key, sig);
                    }
                }
            }

            // On a size OR UV-layout change, drop both slots + IB so they repopulate
            // at the new size/stride.
            const bool sizeChanged = (e.vertexCount != vertexCount)
                || (e.triangleCount != triCount) || (e.uvSetCount != uvSetCount);
            if (sizeChanged) {
                releaseEntry(e);
                if (uploadCat != RenderProcess::kUpNew) uploadCat = RenderProcess::kUpTopo;  // realloc dominates
            }

            // S5b: the DX9 mirror VB/IB were allocated and locked here (double-buffered, one
            // slot per upload), and the per-vertex loop below wrote the interleaved
            // XYZ|NORMAL|DIFFUSE|TEXn layout into them. What that loop produces now is purely
            // CPU-side: the tight model-space AABB (world-AABB point-light selection) and the
            // sky UV/vcol baselines (SK3/SK4). The host gets its vertices via captureGeometry.

            {
                const auto* uvs = data->textureCoords;  // NI::Point2*, set-major, nullptr if no UVs
                const auto* nrm = data->normal;         // NI::Point3*, nullptr if no normals
                const auto* vcol = data->color;         // NI::PackedColor*(b,g,r,a)=D3DCOLOR, null if none
                // Tight model-space AABB over the verts (world-AABB light selection matching the
                // reactive computeBoundingBox). The per-vertex VB write (DepthVertex prefix
                // pos+normal+color+UV0, then 8 bytes per additional UV set — set s for vertex i
                // at uvs[s*storedVerts+i], set-major) is folded in only when vbBase is live.
                float mn[3] = { mv[0].x, mv[0].y, mv[0].z };
                float mx[3] = { mv[0].x, mv[0].y, mv[0].z };
                for (uint32_t i = 0; i < vertexCount; ++i) {
                    if (mv[i].x < mn[0]) mn[0] = mv[i].x; if (mv[i].x > mx[0]) mx[0] = mv[i].x;
                    if (mv[i].y < mn[1]) mn[1] = mv[i].y; if (mv[i].y > mx[1]) mx[1] = mv[i].y;
                    if (mv[i].z < mn[2]) mn[2] = mv[i].z; if (mv[i].z > mx[2]) mx[2] = mv[i].z;
                }
                e.aabbMin[0] = mn[0]; e.aabbMin[1] = mn[1]; e.aabbMin[2] = mn[2];
                e.aabbMax[0] = mx[0]; e.aabbMax[1] = mx[1]; e.aabbMax[2] = mx[2];
                // Mip streaming meter: UV density (see CachedGeometry::uvDensity). Per triangle the MAX stretch of its
                // UV mapping (largest singular value of the 2x2 Jacobian, UV per model unit along the triangle's plane):
                // the square root of the area ratio averaged a strip's two axes and read trim textures 4-9 mips coarse
                // against the GPU's own LOD (12-16 mip feedback). Degenerate 3D triangles (< 5% of the mean area) skip.
                e.uvDensity = 0.0f;
                if (uvs && triCount) {
                    if (const auto* tl = reinterpret_cast<const uint16_t*>(data->getTriList())) {
                        double sum = 0.0;
                        for (uint32_t t = 0; t < triCount; ++t) {
                            const uint16_t i0 = tl[t * 3], i1 = tl[t * 3 + 1], i2 = tl[t * 3 + 2];
                            if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount) { continue; }
                            const float ax = mv[i1].x - mv[i0].x, ay = mv[i1].y - mv[i0].y, az = mv[i1].z - mv[i0].z;
                            const float bx = mv[i2].x - mv[i0].x, by = mv[i2].y - mv[i0].y, bz = mv[i2].z - mv[i0].z;
                            const float cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
                            sum += 0.5 * std::sqrt((double)(cx * cx + cy * cy + cz * cz));
                        }
                        const float floorA = 0.05f * (float)(sum / (double)triCount);
                        float best = 0.0f;
                        for (uint32_t t = 0; t < triCount; ++t) {
                            const uint16_t i0 = tl[t * 3], i1 = tl[t * 3 + 1], i2 = tl[t * 3 + 2];
                            if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount) { continue; }
                            const float ax = mv[i1].x - mv[i0].x, ay = mv[i1].y - mv[i0].y, az = mv[i1].z - mv[i0].z;
                            const float bx = mv[i2].x - mv[i0].x, by = mv[i2].y - mv[i0].y, bz = mv[i2].z - mv[i0].z;
                            const float la = std::sqrt(ax * ax + ay * ay + az * az);
                            if (la <= 0.0f) { continue; }
                            // Plane frame: X along edge a; P = [a b] in it.
                            const float p1x = la;
                            const float p2x = (ax * bx + ay * by + az * bz) / la;
                            const float cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
                            const float p2y = std::sqrt(cx * cx + cy * cy + cz * cz) / la;   // = 2 area / |a|
                            if (0.5f * p1x * p2y < floorA || p2y <= 0.0f) { continue; }
                            // J * P = UV  ->  J = UV * P^-1, P = [[p1x, p2x], [0, p2y]].
                            const float u1 = uvs[i1].x - uvs[i0].x, v1 = uvs[i1].y - uvs[i0].y;
                            const float u2 = uvs[i2].x - uvs[i0].x, v2 = uvs[i2].y - uvs[i0].y;
                            const float j00 = u1 / p1x, j10 = v1 / p1x;
                            const float j01 = (u2 - j00 * p2x) / p2y, j11 = (v2 - j10 * p2x) / p2y;
                            // Largest singular value of J.
                            const float a2 = j00 * j00 + j10 * j10, b2 = j01 * j01 + j11 * j11, ab = j00 * j01 + j10 * j11;
                            const float tr = 0.5f * (a2 + b2), det = std::sqrt(0.25f * (a2 - b2) * (a2 - b2) + ab * ab);
                            best = std::max(best, std::sqrt(tr + det));
                        }
                        e.uvDensity = best;
                    }
                }
                // SK3 cloud scroll baseline: the UVs baked into THIS upload. The per-frame sky
                // walk diffs the live UVs against these to derive the scroll offset (sky VBs
                // never re-upload, so the baseline stays valid for the entry's lifetime).
                e.skyBaseUV[0]     = uvs ? uvs[0].x : 0.0f;
                e.skyBaseUV[1]     = uvs ? uvs[0].y : 0.0f;
                e.skyBaseUVLast[0] = uvs ? uvs[vertexCount - 1].x : 0.0f;
                e.skyBaseUVLast[1] = uvs ? uvs[vertexCount - 1].y : 0.0f;
                e.skyUVOffset[0] = 0.0f;
                e.skyUVOffset[1] = 0.0f;
                // SK4 vcol baseline: hash of the colours baked into THIS upload; the
                // per-frame sky walk re-uploads when the live colours diverge.
                e.skyVcolHash = (g_walkingSky && vcol)
                    ? hashVertexColors(vcol, vertexCount) : 0u;
            }

            // S5b: the mirror IB was rewritten here on every uploadEntry (topology can change
            // on a revision bump). The host gets its indices via captureGeometry.

            e.vertexCount        = vertexCount;
            e.triangleCount      = triCount;
            e.revisionID         = data->revisionID;
            e.isSkinned          = false;
            e.numBones           = 0;
            e.skinnedUnsupported = false;
            e.uvSetCount         = uvSetCount;
            e.hasVertexColor     = (data->color != nullptr);

            const auto& b = data->bounds;
            e.boundsCenter[0] = b.center.x;
            e.boundsCenter[1] = b.center.y;
            e.boundsCenter[2] = b.center.z;
            e.boundsRadius    = b.radius;

            // M1: ship model-space pos+normal+indices to the Forge host (non-skinned
            // opaques AND near terrain — worldLandscapeRoot patches carry model-space
            // vertex/normal/triList just like objects, and buildD3DTransform already set
            // worldTransformD3D for them above). Flat-shaded for now (texturing is the
            // next milestone, shared by objects+terrain). Re-uploads only on revision change.
            if (RenderProcess::wantsGeometryCapture()) {
                const auto* nrm = data->normal;
                const auto* capUvs = data->textureCoords;
                // Tier 2a lighting: ship the real per-vertex colour ONLY when the mesh uses
                // VertexColorProperty source 2 (ambient+diffuse / DiffAmb) — the case where MW
                // actually folds vcol into lighting. Otherwise ship white (0xFFFFFFFF) so the
                // host's universal col*(d+a) path reduces to the white-material (d+a) case.
                // (Emissive routing / non-white material constants are Tier 2b.)
                const auto* vcol = (e.hasVertexColor && e.vColSource == 2) ? data->color : nullptr;
                // W10b: strip MW's underwater tint off the sky before it goes on the wire. Placed
                // on the CAPTURE colour only — e.skyVcolHash above still hashes MW's LIVE array,
                // so the re-upload trigger keeps tracking the engine rather than our correction
                // (and the crossing itself, which moves those colours, is what re-fires it).
                if (g_walkingSky) { vcol = skyVcolUnblend(e, vcol, vertexCount); }
                // VERTEX-COLOUR SPLIT: the mesh's "unoccluded" level — the 95th percentile of each
                // vertex's brightest channel. Below it a vertex's darkness is read as baked occlusion
                // (the host dims only the indirect light by it); the level itself stays in the albedo.
                e.vcolRef = 0.0f;
                if (vcol && vertexCount) {
                    uint32_t hist[256] = {};
                    for (uint32_t i = 0; i < vertexCount; ++i) {
                        const DWORD c = *reinterpret_cast<const DWORD*>(&vcol[i]);   // B,G,R,A
                        ++hist[std::max(std::max(c & 0xFFu, (c >> 8) & 0xFFu), (c >> 16) & 0xFFu)];
                    }
                    const uint32_t want = vertexCount - vertexCount / 20u;   // 95th percentile
                    uint32_t run = 0, b = 0;
                    for (; b < 255u; ++b) { run += hist[b]; if (run >= want) { break; } }
                    e.vcolRef = (float)b / 255.0f;
                }
                const auto* triList = data->getTriList();

                // ---- UV-animated meshes: one shared UV array for every INSTANCE ------------------
                // 23 lava tiles are 23 clones of one NIF running one animation; the only thing that
                // ever differed between them was WHEN we happened to capture. Chasing that per
                // instance is the wrong shape of fix, and neither formulation of it worked: MW may
                // have advanced the controller without yet rewriting a given clone's UV array (or
                // the reverse, off-screen), so `currentUOffset` and `textureCoords` are simply not
                // guaranteed to describe the same instant — the tiles at cell load matched only
                // because the offset was still ~0 there.
                //
                // What actually matters is AGREEMENT, not absolute phase: the texture wraps and the
                // animation is a pure translation, so one shared phase error is invisible while a
                // per-instance one is glaring. So capture the UVs ONCE per distinct geometry and
                // hand the same array to every later clone. Key on the mesh WITHOUT its UVs
                // (positions + normals + triangles + counts) — clones share those exactly, and the
                // UV array is the one thing that has been contaminated.
                static std::unordered_map<uint64_t, std::vector<float>> s_uvShare;  // key -> 2*n floats
                uint64_t uvShareKey = 0;
                uint64_t geomOnlyKey = 0;   // Phase 6b: the same hash before the UV layout joins it
                if (hasUVAnim) {
                    auto fnv = [](const void* p, size_t n, uint64_t h) {
                        const uint8_t* b = static_cast<const uint8_t*>(p);
                        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
                        return h;
                    };
                    const uint32_t counts[4] = { vertexCount, triCount, uvSetCount, uvAnimSet };
                    uvShareKey = fnv(counts, sizeof(counts), 1469598103934665603ull);
                    uvShareKey = fnv(mv, vertexCount * sizeof(mv[0]), uvShareKey);
                    if (nrm)     { uvShareKey = fnv(nrm, vertexCount * sizeof(nrm[0]), uvShareKey); }
                    if (triList) { uvShareKey = fnv(triList, (size_t)triCount * 6u, uvShareKey); }
                    geomOnlyKey = uvShareKey;
                    // …and the UV LAYOUT, or two shapes that differ ONLY in their UVs collide.
                    // in_lava_1024_01 is exactly that: both layers are the same 4 verts at the same
                    // Z with the same normals and triangles, distinguished purely by UV frames
                    // rotated 90 degrees from each other — so keying on geometry alone handed the
                    // blended overlay the opaque base's UVs, and it rendered rotated.
                    //
                    // The UVs are contaminated by the controller: a TRANSLATION, plus a SCALE when
                    // tiling animates. Vertex-relative UVs (uv[i] - uv[0]) divided by the current
                    // tile are invariant to both and identical across clones. Quantised before
                    // hashing because the contamination is removed in float: (a-c)-(b-c) need not
                    // be bit-identical to a-b across different c.
                    if (capUvs) {
                        const uint32_t ab = (uint32_t)uvAnimSet * storedVerts;
                        const float u0 = capUvs[ab].x, v0 = capUvs[ab].y;
                        for (uint32_t i = 0; i < vertexCount; ++i) {
                            const int32_t q[2] = {
                                (int32_t)std::lround((capUvs[ab + i].x - u0) / uvUndoSU * 4096.0f),
                                (int32_t)std::lround((capUvs[ab + i].y - v0) / uvUndoSV * 4096.0f) };
                            uvShareKey = fnv(q, sizeof(q), uvShareKey);
                        }
                    }
                }
                // Phase 6b: a blended hero layer runs at its reference's ORIGIN phase — in MW (the clone's own
            // controller, so the F11 view agrees), on the wire (so the near draw does) and, from the same origin,
            // in the host's far copies. See IPC::heroScrollPhase for why MW's own phase cannot be used.
            //
            // A layer is recognised by GEOMETRY (geomOnlyKey), never by its UVs: an off-screen clone MW ticked
            // once without rewriting its array holds UVs that disagree with its controller, so the UV-layout key
            // (and the UVs recovered from it) came out wrong and the clone kept MW's load-time phase (12-17 probe:
            // ph 5006.64 beside its rewritten neighbours). Its UVs come from the MASTER instead — the authored array,
            // which MW never animates — and where two layers share geometry (in_lava_1024_01) the one whose
            // relative UVs match the clone's, raw or with the controller's tiling undone, is the layer.
            const std::vector<float>* heroUv = nullptr;
            if (hasUVAnim && e.blendEnable && capUvs) {
                const uint32_t ab = (uint32_t)uvAnimSet * storedVerts;
                if (g_capturingHeroProto) {
                    std::vector<float> uv((size_t)vertexCount * 2);
                    for (uint32_t i = 0; i < vertexCount; ++i) { uv[i * 2] = capUvs[ab + i].x; uv[i * 2 + 1] = capUvs[ab + i].y; }
                    auto& list = g_heroLayers[geomOnlyKey];
                    list.push_back(std::move(uv));
                    heroUv = &list.back();
                } else {
                    auto hit = g_heroLayers.find(geomOnlyKey);
                    float bestErr = 0.01f;
                    if (hit != g_heroLayers.end()) {
                        for (const std::vector<float>& a : hit->second) {
                            if (a.size() != (size_t)vertexCount * 2) { continue; }
                            float eRaw = 0.0f, eUndo = 0.0f;
                            for (uint32_t i = 1; i < vertexCount; ++i) {
                                const float cu = capUvs[ab + i].x - capUvs[ab].x, cv = capUvs[ab + i].y - capUvs[ab].y;
                                const float au = a[i * 2] - a[0], av = a[i * 2 + 1] - a[1];
                                eRaw  = std::max(eRaw,  std::max(std::fabs(cu - au), std::fabs(cv - av)));
                                eUndo = std::max(eUndo, std::max(std::fabs(cu / uvUndoSU - au), std::fabs(cv / uvUndoSV - av)));
                            }
                            const float err = std::min(eRaw, eUndo);
                            if (err < bestErr) { bestErr = err; heroUv = &a; }
                        }
                    }
                    if (heroUv) {
                        for (NI::AVObject* a = geom; a; a = a->parentNode) {
                            if (!a->getTes3Reference(false)) { continue; }
                            const float ph = IPC::heroScrollPhase(a->localTranslate.x, a->localTranslate.y);
                            if (NI::UVController* uvc = findUVAnimController(geom)) { uvc->phase = ph; }
                            reinterpret_cast<IPC::GeomUVAnimWire*>(uvAnimPayload.data())->phase = ph;
                            ++g_heroPhased;
                            break;
                        }
                    }
                }
            }
            // Resolve the UV pair to upload for vertex i: the shared array if this geometry has
                // been seen, else this capture's own UVs with the controller offset stripped out
                // (see buildUVAnimPayload) — which is then stored as the shared array.
                std::vector<float>* uvShare = nullptr;
                if (heroUv) {
                    uvShare = const_cast<std::vector<float>*>(heroUv);   // the master's authored UVs (Phase 6b)
                } else if (hasUVAnim && capUvs) {
                    auto it = s_uvShare.find(uvShareKey);
                    if (it != s_uvShare.end() && it->second.size() == (size_t)vertexCount * 2) {
                        uvShare = &it->second;
                    } else {
                        auto& v = s_uvShare[uvShareKey];
                        v.resize((size_t)vertexCount * 2);
                        const uint32_t animBase = (uint32_t)uvAnimSet * storedVerts;
                        // Invert MW's rewrite u' = (u-0.5)*tileU + 0.5 - offU,
                        //                    v' = (v-0.5)*tileV + 0.5 + offV (see GeomUVAnimWire).
                        for (uint32_t i = 0; i < vertexCount; ++i) {
                            v[i * 2 + 0] = (capUvs[animBase + i].x - 0.5f + uvUndoU) / uvUndoSU + 0.5f;
                            v[i * 2 + 1] = (capUvs[animBase + i].y - 0.5f - uvUndoV) / uvUndoSV + 0.5f;
                        }
                        // [uvanim] oracle: the r0 flame quad's authored UVs are the unit square, so
                        // a correct inversion prints corners at 0/1 whatever the capture-time phase.
                        if (uvUndoSU != 1.0f || uvUndoSV != 1.0f) {
                            static uint32_t s_tileLogged = 0;
                            if (s_tileLogged < 4) {
                                ++s_tileLogged;
                                LOG::logline(">> [uvanim] tiling undo: tile=(%.4f,%.4f) off=(%.4f,%.4f) v0 cap=(%.4f,%.4f) -> orig=(%.4f,%.4f) vLast orig=(%.4f,%.4f)",
                                             uvUndoSU, uvUndoSV, uvUndoU, uvUndoV,
                                             capUvs[animBase].x, capUvs[animBase].y, v[0], v[1],
                                             v[(vertexCount - 1) * 2], v[(vertexCount - 1) * 2 + 1]);
                            }
                        }
                        uvShare = &v;
                        if (s_uvShare.size() > 4096) { s_uvShare.clear(); uvShare = nullptr; }
                    }
                }

                // Tier 4 multi-map: a part with dark/detail/glow siblings rides the SEPARATE
                // wide vertex format (GeomVertexWireMM, 4 UV sets) + its own host pipeline.
                // Single-map parts (the 99% case) keep the lean GeomVertexWire path. Landscape
                // is excluded (uvSetCount forced to 1 above; terrain splats via d3dOverlay).
                const bool isMultiMap = !g_walkingLandscape
                    && isMultiMapTex(e);

                // Dedup 1b-1: a repeat instance of a memoised source aliases its block — no wire
                // build, no hash (g_sourceMemo). Variant = the per-instance inputs to the wire bytes.
                const bool memoOk = triList && !g_walkingSky && !g_walkingLandscape && !hasUVAnim
                    && geomMemoOn();
                const SourceKey sk{ reinterpret_cast<uint32_t>(data), 0u, vertexCount, triCount,
                    data->revisionID,
                    (uint8_t)(isMultiMap ? RenderProcess::kGeomMultiMap : RenderProcess::kGeomStatic),
                    (uint8_t)((isMultiMap ? uvSetCount : e.baseUV) | (vcol ? 0x80u : 0u)) };
                const bool memoHit = memoOk && memoAlias(sk, key);
                uint64_t capHash = 0;

                if (memoHit) {
                    // Aliased: the bytes it stood for, as a captured part books them.
                    RenderProcess::noteUpload((uint8_t)uploadCat,
                        vertexCount * (uint32_t)(isMultiMap ? sizeof(IPC::GeomVertexWireMM)
                                                            : sizeof(IPC::GeomVertexWire))
                        + triCount * 6u);
                } else if (isMultiMap && triList) {
                    static std::vector<IPC::GeomVertexWireMM> mmScratch;  // single-threaded cache walk
                    mmScratch.resize(vertexCount);
                    for (uint32_t i = 0; i < vertexCount; ++i) {
                        auto& w = mmScratch[i];
                        w.px = mv[i].x; w.py = mv[i].y; w.pz = mv[i].z;
                        if (nrm) { w.nx = nrm[i].x; w.ny = nrm[i].y; w.nz = nrm[i].z; }
                        else     { w.nx = 0.0f;    w.ny = 0.0f;    w.nz = 1.0f; }
                        w.color = vcol ? *reinterpret_cast<const DWORD*>(&vcol[i]) : 0xFFFFFFFFu;
                        // UV sets 0..3, read set-major (uvs[set*storedVerts + i]). Sets the VB
                        // doesn't carry (>= uvSetCount) duplicate set 0 — those stages are
                        // dropped client-side (cacheMapActive: uv < uvSetCount) so never read.
                        for (uint8_t s = 0; s < 4; ++s) {
                            const uint8_t src = (capUvs && s < uvSetCount) ? s : 0u;
                            if (capUvs) {
                                const auto& p = capUvs[(uint32_t)src * storedVerts + i];
                                w.uv[s][0] = p.x; w.uv[s][1] = p.y;
                                // The controller-driven set comes from the shared array, so every
                                // clone of this mesh uploads identical UVs and they stay in phase.
                                if (uvShare && s == uvAnimSet) {
                                    w.uv[s][0] = (*uvShare)[i * 2 + 0];
                                    w.uv[s][1] = (*uvShare)[i * 2 + 1];
                                }
                            } else {
                                w.uv[s][0] = 0.0f; w.uv[s][1] = 0.0f;
                            }
                        }
                    }
                    RenderProcess::captureMultiMapGeometry(key, data->revisionID,
                        reinterpret_cast<uint32_t>(data),   // object identity (recycled-key guard)
                        mmScratch.data(), vertexCount,
                        reinterpret_cast<const uint16_t*>(triList), triCount * 3u,
                        hasUVAnim ? uvAnimPayload.data() : nullptr,
                        hasUVAnim ? (uint16_t)uvAnimPayload.size() : 0u, &capHash);
                    if (memoOk) memoStore(sk, capHash, data, nullptr);
                    RenderProcess::noteUpload((uint8_t)uploadCat,
                        vertexCount * (uint32_t)sizeof(IPC::GeomVertexWireMM)
                        + triCount * 6u + (uint32_t)uvAnimPayload.size());
                } else {
                    static std::vector<IPC::GeomVertexWire> scratch;  // single-threaded cache walk
                    scratch.resize(vertexCount);
                    // Base-map UV: set e.baseUV (set-major, uvs[set*storedVerts + i]). Most static
                    // meshes use set 0; honour the captured base map's true set for correctness.
                    const uint32_t uvBase = (uint32_t)e.baseUV * storedVerts;
                    const double tWire0 = probeOn ? RenderProcess::contentProbeClockMs() : 0.0;
                    {
                        MGE_ZoneScopedN("GeomCache:wireBuild");
                        for (uint32_t i = 0; i < vertexCount; ++i) {
                            auto& w = scratch[i];
                            w.px = mv[i].x; w.py = mv[i].y; w.pz = mv[i].z;
                            if (nrm) { w.nx = nrm[i].x; w.ny = nrm[i].y; w.nz = nrm[i].z; }
                            else     { w.nx = 0.0f;    w.ny = 0.0f;    w.nz = 1.0f; }
                            if (capUvs) { w.u = capUvs[uvBase + i].x; w.v = capUvs[uvBase + i].y; }
                            else        { w.u = 0.0f;                 w.v = 0.0f; }
                            // Shared UV array (see above): this VB carries ONE set and the host's shader
                            // adds the delta to it regardless of setIndex, so take it unconditionally.
                            if (uvShare) { w.u = (*uvShare)[i * 2 + 0]; w.v = (*uvShare)[i * 2 + 1]; }
                            w.color = vcol ? *reinterpret_cast<const DWORD*>(&vcol[i]) : 0xFFFFFFFFu;
                        }
                    }
                    if (probeOn) { wireMs = RenderProcess::contentProbeClockMs() - tWire0; }
                    if (triList) {
                        // NI::Triangle is 3 packed uint16 indices (== the IB byte layout used above
                        // via memcpy(.., triCount*6)). SK1 dome: NO forced re-upload anymore. The host
                        // now colours the atmosphere dome geometrically (sky.frag vertical gradient
                        // fog->zenith from the thin per-frame skyZenith param), so its per-frame baked
                        // vertex-colour gradient is irrelevant — ship the mesh ONCE like any static
                        // (modelId,vc,rev), leaving the geometry channel idle in a static scene.
                        RenderProcess::captureGeometry(key, data->revisionID,
                            reinterpret_cast<uint32_t>(data),   // object identity (recycled-key guard)
                            scratch.data(), vertexCount,
                            reinterpret_cast<const uint16_t*>(triList), triCount * 3u,
                            false,
                            hasUVAnim ? uvAnimPayload.data() : nullptr,
                            hasUVAnim ? (uint16_t)uvAnimPayload.size() : 0u, &capHash);
                        if (memoOk) memoStore(sk, capHash, data, nullptr);
                        if (g_walkingSky) { RenderProcess::keepSkyMesh(key, scratch.data(), vertexCount, reinterpret_cast<const uint16_t*>(triList), triCount * 3u); }
                        RenderProcess::noteUpload((uint8_t)uploadCat,
                            vertexCount * (uint32_t)sizeof(IPC::GeomVertexWire)
                            + triCount * 6u + (uint32_t)uvAnimPayload.size());
                    }
                }
            }

            // Content processed + (if a consumer wanted it) shipped this revision. Marks the
            // content-identity gate's "already produced" state now that the dead DX9 mirror VB
            // no longer serves as that proxy in Forge play. Cleared by releaseEntry on invalidation.
            e.hostUploaded = true;
            if (probeOn) { RenderProcess::noteCaptureCostMs(gateFirst, gateMs, wireMs); }

            ++g_uploadedThisFrame;
        }

        void buildD3DFromTransform(float out[16], const NI::Transform& t);

        // Static skinned VB: bind-pose positions + per-vertex top-4 bone influences
        // (weights + palette indices). Built once (or on revision change); the bone
        // matrices update per frame via buildBonePalette. Sets skinnedUnsupported
        // when numBones exceeds the shader palette (kMaxBones) — no CPU fallback.
        void buildSkinnedVB(CachedGeometry& e, NI::TriBasedGeometry* geom,
                            NI::TriBasedGeometryData* data,
                            NI::SkinInstance* si, NI::SkinData* sd) {
            const auto vertexCount = static_cast<uint32_t>(data->getActiveVertexCount());
            const auto triCount    = static_cast<uint32_t>(data->getActiveTriangleCount());
            const auto* mv = data->vertex;
            if (!vertexCount || !triCount || !mv) { releaseEntry(e); return; }

            const uint32_t key      = reinterpret_cast<uint32_t>(geom);
            const uint32_t numBones = sd->numBones;

            releaseEntry(e);
            e.vertexCount        = vertexCount;
            e.triangleCount      = triCount;
            e.revisionID         = data->revisionID;
            e.isSkinned          = true;
            e.numBones           = numBones;
            e.uvSetCount         = 1;       // multi-map is non-skinned only
            e.hasVertexColor     = (data->color != nullptr);   // Phase 2: skinned VB now carries colour

            if (numBones > MGE::GeometryCache::kMaxBones) {
                // Too many bones for the VS palette — this mesh is now INVISIBLE (MW's own draw is
                // suppressed under the seam), so name every distinct offender and carry a running
                // total. The old warnOnce reported the first one and nothing else: three missing
                // creatures in a scene produced a single anonymous line, which is why a 10% hole in
                // the skinned world went unnoticed. Cheap — it fires once per mesh, at VB build.
                e.skinnedUnsupported = true;
                static unsigned skippedTotal = 0;
                ++skippedTotal;
                // Bone count is the identifier: it maps to a mesh via the NIF census in
                // tasks/lessons.md (48 = nixhound, 94 = tr_dreughqueen01, ...). Deliberately NOT
                // logging e.textureName — extractMaterial has not necessarily run for this entry
                // yet, so that pointer may not be live here.
                if (skippedTotal <= 32) {
                    LOG::logline("!! [GEOM CACHE] skinned mesh SKIPPED (INVISIBLE — MW's own draw is"
                                 " suppressed): %u bones > kMaxBones %u (%u skipped so far)",
                                 numBones, MGE::GeometryCache::kMaxBones, skippedTotal);
                }
                return;
            }
            e.skinnedUnsupported = false;

            // M-Skinning: compute the per-vertex skinned layout straight into the host wire
            // stream. Shipped once per (key,revision), re-uploaded on change; carries base-map
            // UV (per-vertex colour DiffAmb is a later fidelity tier).
            //
            // S5b: this went through an intermediate SkinnedVertex staging array, because the
            // DX9 mirror VB and the wire stream wanted different layouts and the weight sort
            // was worth doing once. With the mirror gone the staging copy has one consumer, so
            // the loop writes the wire vertex directly — and skips entirely when nothing is
            // capturing. (The skinned record loop is the dense-city CPU bottleneck; this is on
            // that path.)
            const bool wantCapture = RenderProcess::wantsGeometryCapture();
            const auto* triList = wantCapture ? data->getTriList() : nullptr;
            // Dedup 1b-1: a repeat instance of a memoised source (same data AND skin data — the
            // weights come from NiSkinData) aliases its block, skipping the inversion and the wire
            // loop below. Bone count and palette travel per draw, so they are not in the key.
            const bool memoOk = triList && !g_walkingSky && geomMemoOn();
            const SourceKey sk{ reinterpret_cast<uint32_t>(data), reinterpret_cast<uint32_t>(sd),
                vertexCount, triCount, data->revisionID, (uint8_t)RenderProcess::kGeomSkinned, 0u };
            const bool memoHit = memoOk && memoAlias(sk, key);
            const bool build = wantCapture && !memoHit;
            static std::vector<IPC::SkinnedVertexWire> skScratch;   // single-threaded cache walk
            if (build) skScratch.resize(vertexCount);

            // Invert the per-bone weight lists into each vertex's 4 heaviest influences, kept in
            // place. This was a vector<vector<Inf>> (one heap allocation per vertex, a sort per
            // vertex), ~8 ms of allocator churn per exterior return (~655 skinned parts). The
            // insertion below reproduces the old output exactly: bones arrive in ascending order,
            // and a new influence only passes STRICTLY lighter ones, so equal weights keep bone
            // order — what the old sort gave (MSVC std::sort is an insertion sort, stable, at
            // these sizes) — and the 5th+ drop the same way.
            struct Top4 { float w[4]; uint8_t b[4]; uint8_t n; };
            static std::vector<Top4> s_top;   // same single-threaded walk as skScratch
            if (build) {
                MGE_ZoneScopedN("GeomCache:skin.invert");
                s_top.assign(vertexCount, Top4{});
                for (uint32_t b = 0; b < numBones; ++b) {
                    const auto& bd = sd->boneData[b];
                    if (!bd.weights) continue;
                    for (uint32_t k = 0; k < bd.weightCount; ++k) {
                        const uint32_t vi = bd.weights[k].index;
                        if (vi >= vertexCount) continue;
                        const float wt = bd.weights[k].weight;
                        Top4& t = s_top[vi];
                        int j = t.n < 4 ? t.n : 4;            // insertion point, from the end
                        while (j > 0 && t.w[j - 1] < wt) --j;
                        if (j >= 4) continue;                 // lighter than (or tied with) all 4 kept
                        const int last = t.n < 4 ? t.n : 3;   // shift [j, last) right, dropping a 5th
                        for (int m = last; m > j; --m) { t.w[m] = t.w[m - 1]; t.b[m] = t.b[m - 1]; }
                        t.w[j] = wt;
                        t.b[j] = static_cast<uint8_t>(b);
                        if (t.n < 4) ++t.n;
                    }
                }
            }

            if (build) {
                MGE_ZoneScopedN("GeomCache:skin.wire");
                const auto* uvs = data->textureCoords;
                const auto* nrm = data->normal;         // bind-pose model-space normals
                for (uint32_t i = 0; i < vertexCount; ++i) {
                    const Top4& t = s_top[i];
                    float w[4] = {0,0,0,0};
                    uint8_t idx[4] = {0,0,0,0};
                    float sum = 0.0f;
                    for (int j = 0; j < t.n; ++j) { w[j] = t.w[j]; idx[j] = t.b[j]; sum += t.w[j]; }
                    if (sum > 1e-6f) { for (int j = 0; j < 4; ++j) w[j] /= sum; }
                    else             { w[0] = 1.0f; }

                    auto& sw = skScratch[i];
                    sw.px = mv[i].x; sw.py = mv[i].y; sw.pz = mv[i].z;
                    // Bind-pose normals; the host skins them by the bone palette (same as
                    // position). Up if the mesh has none.
                    if (nrm) { sw.nx = nrm[i].x; sw.ny = nrm[i].y; sw.nz = nrm[i].z; }
                    else     { sw.nx = 0.0f; sw.ny = 0.0f; sw.nz = 1.0f; }
                    sw.w0 = w[0]; sw.w1 = w[1]; sw.w2 = w[2]; sw.w3 = w[3];
                    sw.indices = static_cast<DWORD>(idx[0])
                               | (static_cast<DWORD>(idx[1]) << 8)
                               | (static_cast<DWORD>(idx[2]) << 16)
                               | (static_cast<DWORD>(idx[3]) << 24);
                    sw.u = uvs ? uvs[i].x : 0.0f;   // base-map UV for the host
                    sw.v = uvs ? uvs[i].y : 0.0f;
                }
            }

            const auto& b = data->bounds;
            e.boundsCenter[0] = b.center.x;
            e.boundsCenter[1] = b.center.y;
            e.boundsCenter[2] = b.center.z;
            e.boundsRadius    = b.radius;

            // Ship the captured skinned VB to the Forge host (one part, SKINNED flag +
            // numBones). The per-frame bone palette ships separately from buildDrawList.
            if (triList) {
                MGE_ZoneScopedN("GeomCache:skin.ship");
                if (!memoHit) {
                    uint64_t capHash = 0;
                    RenderProcess::captureSkinnedGeometry(key, data->revisionID,
                        reinterpret_cast<uint32_t>(data),   // object identity (recycled-key guard)
                        skScratch.data(), vertexCount,
                        reinterpret_cast<const uint16_t*>(triList), triCount * 3u, numBones,
                        &capHash);
                    if (memoOk) memoStore(sk, capHash, data, static_cast<NI::Object*>(sd));
                }
                // Part A: skinned reships are the known NPC/creature cost.
                RenderProcess::noteUpload(RenderProcess::kUpSkin,
                    vertexCount * (uint32_t)sizeof(IPC::SkinnedVertexWire) + triCount * 6u);
            }

            e.hostUploaded = true;   // consistent with uploadEntry (cleared by releaseEntry)

            ++g_uploadedThisFrame;
        }

        // Per-frame: fill bonePalette with each bone's model->world matrix
        // (D3D row-vector form, pos*M = world). Cheap: numBones matrices, no
        // per-vertex work. Assumes numBones <= kMaxBones (guarded at VB build).
        void buildD3DTransform(float out[16], const NI::TriBasedGeometry* geom);

        // FP3: what this node moves with, by the nearest skeleton bone above it: 0 the body, 1 the left arm, 2 the right, 3 the head. -1 = no bone above it.
        int boneKind(const NI::AVObject* av) {
            for (int guard = 0; av && guard < 64; ++guard, av = av->parentNode) {
                const char* n = av->name;
                if (!n) { continue; }
                if (_stricmp(n, "Weapon Bone") == 0) { return 2; }
                if (_stricmp(n, "Shield Bone") == 0) { return 1; }
                if (_strnicmp(n, "Bip01 ", 6) != 0) { continue; }
                n += 6;
                const int side = n[0] == 'L' ? 1 : 2;
                if ((n[0] == 'L' || n[0] == 'R') && n[1] == ' ') { n += 2; }
                for (const char* up : { "Clavicle", "UpperArm", "Forearm", "Hand", "Finger" }) {
                    if (_strnicmp(n, up, std::strlen(up)) == 0) { return side; }
                }
                return _strnicmp(n, "Neck", 4) == 0 || _strnicmp(n, "Head", 4) == 0 ? 3 : 0;
            }
            return -1;
        }
        // Hidden: a part with no other bone. A robe or a cuirass has both kinds: seen, its arm bones marked.
        void stampOffView(CachedGeometry& e, const NI::TriBasedGeometry* geom, const NI::SkinInstance* si, const NI::SkinData* sd) {
            e.offViewFrame = g_frame;
            e.offViewArmBones[0] = e.offViewArmBones[1] = 0;
            e.offViewArms = 0;
            std::memset(e.offViewSideBones, 0, sizeof e.offViewSideBones);
            if (!si || !sd) {
                const int k = boneKind(geom);
                e.offViewSeen = k == 0;
                if (k == 1 || k == 2) { e.offViewArms = (uint8_t)k; }
                return;
            }
            e.offViewSeen = false;
            for (uint32_t b = 0; b < sd->numBones && b < 128u; ++b) {
                const int k = boneKind(si->bones[b]);
                if (k == 1 || k == 2) { e.offViewArms |= (uint8_t)k; e.offViewSideBones[k - 1][b >> 6] |= 1ull << (b & 63u); }
                if (k > 0) { e.offViewArmBones[b >> 6] |= 1ull << (b & 63u); }
                else { e.offViewSeen = true; }
            }
        }

        void buildBonePalette(CachedGeometry& e, const NI::TriBasedGeometry* geom,
                              NI::SkinInstance* si, NI::SkinData* sd) {
            const uint32_t numBones = sd->numBones;
            e.bonePalette.resize(numBones * 16);
            e.bonePaletteT.resize(numBones * 3);
            bool partHadNullBone = false;
            for (uint32_t b = 0; b < numBones; ++b) {
                float* m = &e.bonePalette[b * 16];
                double* t = &e.bonePaletteT[b * 3];
                NI::AVObject* boneNode = si->bones[b];
                if (!boneNode) {
                    // Phase 0: a null bone influence. Fall back to the geometry's own
                    // world transform (keeps influenced verts attached to the object)
                    // instead of identity, which parked them at the model/cell origin
                    // and stretched origin->NPC triangles into the depth buffer. The
                    // diagnostic counters stay on permanently to catch any recurrence.
                    ++g_nullBoneHitsInterval;
                    if (!partHadNullBone) {
                        partHadNullBone = true;
                        ++g_nullBonePartsInterval;
                        if (e.textureName) g_nullBoneSampleTex = e.textureName;
                    }
                    buildD3DTransform(m, geom);
                    ExactPos::worldT(geom, t);
                    continue;
                }
                // Compose: apply bone offset, then bone world (matches CPU-skin math).
                const NI::Transform composed = boneNode->worldTransform * sd->boneData[b].transform;
                buildD3DFromTransform(m, composed);
                ExactPos::composeBone(boneNode, sd->boneData[b].transform, t);
            }
            e.numBones = numBones;
        }

        // Build a D3D9 row-major matrix (pos*M form) from an NI::Transform.
        void buildD3DFromTransform(float out[16], const NI::Transform& t) {
            const float s = t.scale;
            const auto& R = t.rotation;
            const auto& T = t.translation;
            out[0]  = s * R.m0.x; out[1]  = s * R.m1.x; out[2]  = s * R.m2.x; out[3]  = 0;
            out[4]  = s * R.m0.y; out[5]  = s * R.m1.y; out[6]  = s * R.m2.y; out[7]  = 0;
            out[8]  = s * R.m0.z; out[9]  = s * R.m1.z; out[10] = s * R.m2.z; out[11] = 0;
            out[12] = T.x;        out[13] = T.y;         out[14] = T.z;         out[15] = 1;
        }

        void buildD3DTransform(float out[16], const NI::TriBasedGeometry* geom) {
            buildD3DFromTransform(out, geom->worldTransform);
        }

        // GRAVITY BILLBOARD FACING, built here rather than read off the scene graph.
        //
        // MW turns a NiBillboardNode toward the camera when it DISPLAYS the node. The host owns
        // these leaves, so MW never displays them, and turning the node ourselves (rotateToCamera
        // in the classify traversal) did not survive to the capture: 293 of 420 CAP staircase
        // flames shipped in the node's axis-aligned REST pose, a back face from the player's side,
        // culled single-sided — the "missing flames" that all reappeared in menus.
        //
        // The r0 candle flame is a gravity billboard: an NiLookAtController keeps the quad's model
        // Y on world up and the billboard yaws its model Z toward the eye (read off the flames that
        // did draw: Y=(0,0,1), Z = horizontal flame->eye). That is a pure function of position and
        // eye, so compute it: no controllers, no scene-graph writes, no ordering against MW. Tilted
        // candles too — keeping Y on world up is the look-at's whole job. Applied only when the
        // captured up row is already near vertical; any other billboard kind keeps the scene
        // graph's rotation. Scale (row length) is preserved.
        bool applyBillboardFacing(float m[16]) {
            const float s = std::sqrt(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
            if (!(s > 1e-6f) || std::fabs(m[6]) < 0.9f * s) return false;  // not a gravity billboard
            float zx = DistantLand::eyePos.x - m[12], zy = DistantLand::eyePos.y - m[13];
            const float zl = std::sqrt(zx * zx + zy * zy);
            if (!(zl > 1e-3f)) return true;                                 // eye straight above
            zx /= zl; zy /= zl;
            const float up = (m[6] > 0.0f) ? 1.0f : -1.0f;                 // keep the captured up sign
            // Rows (D3DX row-major): X = Y x Z, Y = world up, Z = horizontal toward the eye.
            m[0] = -up * zy * s; m[1] = up * zx * s; m[2]  = 0.0f;
            m[4] = 0.0f;         m[5] = 0.0f;        m[6]  = up * s;
            m[8] = zx * s;       m[9] = zy * s;      m[10] = 0.0f;
            return true;
        }

        // FULL CAMERA FACING — every billboard the gravity case above does not take (glowplanets save 12-17: the
        // nb_vehk statue's planet halos, VP_Halo_Green quads under NiBillboardNode "Halo", each on a planet its own
        // keyframes spin, so the captured up row is anywhere). Shipped in the node's REST pose they were edge-on or
        // back faces: Route C submitted 22 triangles and shaded 0 pixels. MW's AlwaysFaceCamera turns the NODE so
        // its model X/Y/Z are the camera's right/up/toward-eye (the sun fix's basis, renderprocess SK2); the shape
        // keeps its own local transform under it. So: the node's world translation and scale, that basis, then the
        // shape's local on top — p * L * N in row-vector form. Camera = MW's main render camera.
        void applyCameraFacing(float m[16], const NI::TriBasedGeometry* geom) {
            const NI::Node* bb = geom->parentNode;
            if (!bb) { return; }
            float pos[3], dir[3], up[3], right[3], cd[5];
            if (!MWBridge::get()->getRenderCameraState(0, pos, dir, up, right, cd)) { return; }
            const float ns = bb->worldTransform.scale;
            float N[16] = { ns * right[0], ns * right[1], ns * right[2], 0.0f,
                            ns * up[0],    ns * up[1],    ns * up[2],    0.0f,
                            -ns * dir[0],  -ns * dir[1],  -ns * dir[2],  0.0f,
                            bb->worldTransform.translation.x, bb->worldTransform.translation.y,
                            bb->worldTransform.translation.z, 1.0f };
            NI::Transform lt;
            if (geom->localRotation) { lt.rotation = *geom->localRotation; }
            lt.translation = geom->localTranslate;
            lt.scale = geom->localScale;
            float L[16];
            buildD3DFromTransform(L, lt);
            for (int r = 0; r < 4; ++r) {
                for (int c2 = 0; c2 < 4; ++c2) {
                    m[r * 4 + c2] = L[r * 4 + 0] * N[0 * 4 + c2] + L[r * 4 + 1] * N[1 * 4 + c2]
                                  + L[r * 4 + 2] * N[2 * 4 + c2] + L[r * 4 + 3] * N[3 * 4 + c2];
                }
            }
        }
        void faceBillboard(float m[16], const NI::TriBasedGeometry* geom) {
            if (!applyBillboardFacing(m)) { applyCameraFacing(m, geom); }
        }

        // The one way an entry's pose is taken: the float D3D matrix AND its exact double
        // translation together, so the emitters can never pair a translation with a stale twin.
        void captureWorld(CachedGeometry& e, const NI::TriBasedGeometry* geom) {
            buildD3DTransform(e.worldTransformD3D, geom);
            if (e.billboard) faceBillboard(e.worldTransformD3D, geom);
            ExactPos::worldT(geom, e.worldT);
        }

        // FP particle billboarding (see tasks/forge-fp-particles.md). MW's particle renderer
        // expands each live particle into a camera-facing quad at draw time; under FP
        // suppression that never runs and visitGeometry captured only particle centers. Rebuild
        // the quads here against the ARM camera. P0 = build into g_fpPart* + log (confirm vertex
        // space / sizes); P1 ships them as FP captured-alpha geometry.
        void buildFPParticleQuads() {
            g_fpPartVerts.clear();
            g_fpPartIndices.clear();
            g_fpPartRecs.clear();
            if (g_fpParticleSystems.empty()) return;

            // Arm camera basis (which=1): right/up billboard the quads to face the FP view.
            float pos[3], dir[3], up[3], right[3], cd[5];
            if (!MWBridge::get()->getRenderCameraState(1, pos, dir, up, right, cd)) return;

            // Under FP suppression the arm subtree's Update traversal is skipped, so the particle
            // SIMULATION (NiParticleSystemController) is frozen — positions AND per-particle sizes
            // stall until an F11 seam cycle lets a real arm render tick it. Drive it ourselves with
            // MW's app clock (same clock the engine ticks controllers with). Gated to suppression so
            // we never double-tick with MW (when the seam is off, MW ticks it and we don't capture).
            const bool tickSim = RenderProcess::wantsFPSuppression();
            const float simTime = tickSim ? MWBridge::get()->simulationTime() : 0.0f;

            for (NI::Particles* p : g_fpParticleSystems) {
                if (!p) continue;

                // Locate the NiParticleSystemController (on the NiParticles or its parent): tick it
                // (un-freeze the sim) and read initialSize — the base particle size in world units
                // that the per-particle sizes[] fraction ([0,1] grow/fade) scales.
                NI::ParticleSystemController* psc = nullptr;
                auto findPSC = [&](NI::ObjectNET* o) {
                    if (!o) return;
                    for (NI::TimeController* c = o->controllers.get(); c && !psc; c = c->nextController.get()) {
                        if (c->isInstanceOfType(NI::RTTIStaticPtr::NiParticleSystemController))
                            psc = static_cast<NI::ParticleSystemController*>(c);
                    }
                };
                findPSC(p);
                if (!psc) findPSC(p->parentNode);
                if (psc && tickSim) psc->update(simTime);
                const float initSize = (psc && psc->initialSize > 0.0f) ? psc->initialSize : 1.0f;

                auto* pd = p->getModelData().get();
                if (!pd || !pd->vertex) continue;
                const unsigned active = pd->activeCount;
                if (active == 0) continue;

                // Per-system material: base-map GPU texture + NiAlphaProperty blend. Default to
                // additive (SRC_ALPHA/ONE) — the torch-flame case — when no alpha prop is present.
                IDirect3DTexture9* tex = nullptr;
                std::uint32_t srcB = (std::uint32_t)D3DBLEND_SRCALPHA, dstB = (std::uint32_t)D3DBLEND_ONE;
                float matEmis[3] = { 0.0f, 0.0f, 0.0f };   // flame NIF glow; smoke NIF = 0
                if (auto* ps = reinterpret_cast<NI::PropertyState*>(p->propertyState)) {
                    if (ps->texture) {
                        const auto* bm = ps->texture->getBaseMap();
                        if (bm && bm->texture) tex = getDX9Texture(bm->texture.get());
                    }
                    if (ps->alpha) {
                        const unsigned f = ps->alpha->flags;
                        srcB = (std::uint32_t)niBlendToD3D((f & NI::AlphaProperty::SRC_BLEND_MASK)  >> NI::AlphaProperty::SRC_BLEND_POS);
                        dstB = (std::uint32_t)niBlendToD3D((f & NI::AlphaProperty::DEST_BLEND_MASK) >> NI::AlphaProperty::DEST_BLEND_POS);
                    }
                    // Material emissive: the torch-flame NIF sets emissive=(1,1,1) so the world
                    // captured path lights it to solid white (matE forwarded from the NiMaterial);
                    // the smoke NIF has none. Forward it so the FP flame matches (vColSource=2:
                    // lit = Color*(d+a) + MatEmissive). See renderprocess [cap-diag] proof.
                    if (ps->material) {
                        matEmis[0] = ps->material->emissive.r;
                        matEmis[1] = ps->material->emissive.g;
                        matEmis[2] = ps->material->emissive.b;
                    }
                }

                const NI::Point3*      verts = pd->vertex;
                const NI::PackedColor*  cols = pd->color;   // may be null → opaque white
                const float*           sizes = pd->sizes;   // may be null → radius fallback
                const NI::Transform&      wt = p->worldTransform;
                const float                s = wt.scale;
                const NI::Matrix33&        R = wt.rotation;
                const NI::Point3&          T = wt.translation;

                FPParticleRec rec{};
                rec.vertexBase = (std::uint32_t)g_fpPartVerts.size();
                rec.indexBase  = (std::uint32_t)g_fpPartIndices.size();
                rec.texture    = tex;
                rec.srcBlend   = srcB;
                rec.destBlend  = dstB;
                rec.matEmissive[0] = matEmis[0]; rec.matEmissive[1] = matEmis[1]; rec.matEmissive[2] = matEmis[2];
                // Self-illuminated flame (emissive ~ 1): MW's FFP clamp pins the lit vertex colour to
                // white, so the flame renders as pure albedo regardless of the per-particle colour.
                // Force the vertex RGB to white here (keeping per-particle ALPHA for the fade); the
                // client routes these through vColSource=1 → lit = Color.rgb = white → c = albedo,
                // immune to world point lights (exactly as MW renders a torch flame under any light).
                const bool emissiveSat = (matEmis[0] > 0.5f || matEmis[1] > 0.5f || matEmis[2] > 0.5f);

                for (unsigned i = 0; i < active; ++i) {
                    const NI::Point3& v = verts[i];
                    // world = scale * (R · v) + T  (row-major rows m0/m1/m2 — matches buildD3DFromTransform)
                    const float wx = s * (v.x * R.m0.x + v.y * R.m0.y + v.z * R.m0.z) + T.x;
                    const float wy = s * (v.x * R.m1.x + v.y * R.m1.y + v.z * R.m1.z) + T.y;
                    const float wz = s * (v.x * R.m2.x + v.y * R.m2.y + v.z * R.m2.z) + T.z;
                    // MW's particle quad half-extent = per-particle grow/fade fraction × the
                    // controller's base initialSize (world units), scaled by the node transform.
                    const float half = (sizes ? sizes[i] : 1.0f) * initSize * s;
                    std::uint32_t col = 0xFFFFFFFFu;
                    if (cols) std::memcpy(&col, &cols[i], sizeof(std::uint32_t));  // B,G,R,A == D3DCOLOR
                    if (emissiveSat) col |= 0x00FFFFFFu;   // force RGB white, keep A (flame fade)

                    // Camera-facing quad: center ± half*right ± half*up. Indices are rebased to
                    // 0 at rec.vertexBase (the host adds vertexBase back), matching the captured path.
                    const std::uint16_t base = (std::uint16_t)(g_fpPartVerts.size() - rec.vertexBase);
                    const float uvx[4] = { 0.f, 1.f, 1.f, 0.f };
                    const float uvy[4] = { 0.f, 0.f, 1.f, 1.f };
                    const float sx[4]  = { -1.f, 1.f, 1.f, -1.f };
                    const float sy[4]  = {  1.f, 1.f,-1.f, -1.f };
                    for (int k = 0; k < 4; ++k) {
                        IPC::GeomVertexWire gv{};
                        gv.px = wx + half * (sx[k] * right[0] + sy[k] * up[0]);
                        gv.py = wy + half * (sx[k] * right[1] + sy[k] * up[1]);
                        gv.pz = wz + half * (sx[k] * right[2] + sy[k] * up[2]);
                        // MW's particle renderer writes this exact CONSTANT normal to every
                        // billboard vertex (proven by renderprocess [nrm-diag] on world torches);
                        // it makes ndl constant per frame so the lit flame (vColSource=2) matches
                        // the world path and never swings colour with the camera.
                        gv.nx = 0.3f; gv.ny = 0.3f; gv.nz = 0.3f;
                        gv.u = uvx[k]; gv.v = uvy[k];
                        gv.color = col;
                        g_fpPartVerts.push_back(gv);
                    }
                    const std::uint16_t idx[6] = { base, (std::uint16_t)(base+1), (std::uint16_t)(base+2),
                                                   base, (std::uint16_t)(base+2), (std::uint16_t)(base+3) };
                    g_fpPartIndices.insert(g_fpPartIndices.end(), idx, idx + 6);
                }

                rec.vertexCount = (std::uint32_t)g_fpPartVerts.size() - rec.vertexBase;
                rec.indexCount  = (std::uint32_t)g_fpPartIndices.size() - rec.indexBase;
                if (rec.indexCount) g_fpPartRecs.push_back(rec);
            }

            static unsigned s_hb = 0;
            if ((s_hb++ % 600) == 0 && !g_fpPartRecs.empty()) {
                LOG::logline(">> [fp part] systems=%u quads=%u",
                             (unsigned)g_fpPartRecs.size(), (unsigned)(g_fpPartIndices.size() / 6));
            }
        }

        // Sign of the upper-left 3x3 determinant of a row-major affine matrix.
        // Negative => the transform mirrors (reflects) the mesh, flipping clip-space
        // triangle winding. Left-side body parts / armor reuse the right mesh via a
        // negative-scale node, so they hit this. The depth/shadow cache must cull the
        // OPPOSITE face for these, else it records the inner surface (SSAO shows
        // "inside-out" left limbs). Sign is layout-invariant (det A == det Aᵀ).
        bool isMirroredMatrix(const float m[16]) {
            const float det = m[0] * (m[5] * m[10] - m[6] * m[9])
                            - m[1] * (m[4] * m[10] - m[6] * m[8])
                            + m[2] * (m[4] * m[9]  - m[5] * m[8]);
            return det < 0.0f;
        }

        // Pick the transform that maps this part's mesh into world space: the bone
        // palette root for skinned parts (the limb's bones share the reflection sign),
        // the geometry's world transform otherwise.
        bool computeMirrored(const CachedGeometry& e) {
            const float* m = (e.isSkinned && e.numBones > 0 && !e.skinnedUnsupported)
                             ? e.bonePalette.data() : e.worldTransformD3D;
            return isMirroredMatrix(m);
        }

        // C4d shadow-caster category: does the owning TES3 reference say this part MOVES?
        // Resolved through the node's TES3 extra data (SharedSE getTes3Reference walks the
        // parent chain — a held weapon has no reference of its own, so the search lands on
        // the wielding NPC → live; the same weapon placed on a table IS its own Misc/Weapon
        // reference → not live). MGE consumes only SharedSE, where TES3::Reference is
        // opaque, so the two fields are read at the MWSE-documented offsets
        // (MWSE/TES3Reference.h: baseObject @ 0x28; MWSE/TES3Object.h: objectType @ 0x4).
        // Live types: Activator (silt strider idles, steam machinery), Door, NPC/Creature
        // (+ clones). Everything else — statics, clutter, containers, light fixtures —
        // stays on the cached static shadow path. Called ONCE per entry at capture.
        // C4d/Deliverable-A: LIVE record categories split by whether they are a DEFINITE mover or
        // only an AMBIGUOUS "live" record that may in fact be static. NPC/Creature (+clones) animate
        // their skeletons every frame — always dynamic. Activators AND Doors are ambiguous: a door's
        // swing is an ENGINE-applied 90° transform rotation (no controller — the game hardcodes it
        // for any non-teleport door; scripted rotate/playgroup likewise mutate the transform, and no
        // vanilla door actually scripts one). So a door has no active transform controller →
        // hasTransformAnim=false → it takes the STATIC path: shut/teleport doors stay cached, while a
        // swinging door's panel center arcs far past the host move-eps and re-renders via the
        // caster-moved epoch bump that same frame. Same story as a still hammock / fixed lantern.
        //
        // searchParents=false answers only at the node that OWNS the reference (the object root).
        // The deep walk uses that form: it asks the question at every node it descends, and the
        // climbing form would re-walk the parent chain from each of a static's inner nodes to get
        // the same "None" it already had. The owning node is the only place the answer differs.
        enum class LiveKind { None, Mover, Ambiguous };
        LiveKind referenceLiveKind(const NI::ObjectNET* obj, bool searchParents = true) {
            const void* ref = obj->getTes3Reference(searchParents);
            if (!ref) return LiveKind::None;
            const void* base = *reinterpret_cast<void* const*>(
                static_cast<const char*>(ref) + 0x28);
            if (!base) return LiveKind::None;
            const uint32_t t = *reinterpret_cast<const uint32_t*>(
                static_cast<const char*>(base) + 0x4);
            if (t == '_CPN' /*NPC*/ || t == 'CCPN' /*NPCClone*/
             || t == 'AERC' /*Creature*/ || t == 'CERC' /*CreatureClone*/) { return LiveKind::Mover; }
            if (t == 'ITCA' /*Activator*/ || t == 'ROOD' /*Door*/) { return LiveKind::Ambiguous; }
            return LiveKind::None;
        }

        // CLUTTER vs the ROOM'S SHELL, for the probe GI wall map (geomwire.h kDrawClutter; user 2026-11-14: "we need to remove clutter
        // without removing walls. we should have enough to identify them"). The base record's type (+0x4, as referenceLiveKind) names
        // items, containers and lights outright; a STAT is furniture when its ID (PhysicalObject::objectID, +0x2C, MWSE TES3Object.h)
        // says so ("furn": vanilla furn_*, TR / OAAB *_furn_*). Kit statics, doors and activators stay shell. Each ID is logged once
        // ([wallclass]) so the split can be audited.
        // A STAT whose ID names a plant ("flora") sets *flora (kDrawFlora; the host decides whether it is clutter: pgiWallClutter 2).
        bool referenceIsClutter(const NI::ObjectNET* obj, bool* flora = nullptr) {
            if (flora) { *flora = false; }
            const void* ref = obj->getTes3Reference(true);
            if (!ref) return false;
            const void* base = *reinterpret_cast<void* const*>(static_cast<const char*>(ref) + 0x28);
            if (!base) return false;
            const uint32_t t = *reinterpret_cast<const uint32_t*>(static_cast<const char*>(base) + 0x4);
            bool clutter = false;
            switch (t) {
                case 'CSIM': case 'TNOC': case 'HGIL': case 'KOOB': case 'HCLA': case 'APPA': case 'OMRA': case 'TOLC':
                case 'RGNI': case 'KCOL': case 'BORP': case 'APER': case 'PAEW': case 'OMMA':
                    clutter = true; break;
                default: break;
            }
            if (t != 'TATS' && !clutter) { return false; }
            const char* id = *reinterpret_cast<const char* const*>(static_cast<const char*>(base) + 0x2C);
            char low[64] = {};
            if (id) { for (int i = 0; i < 63 && id[i]; ++i) { low[i] = (char)((id[i] >= 'A' && id[i] <= 'Z') ? id[i] + 32 : id[i]); } }
            const bool isFlora = (t == 'TATS') && std::strstr(low, "flora") != nullptr;
            if (t == 'TATS') { clutter = std::strstr(low, "furn") != nullptr; }
            if (flora) { *flora = isFlora; }
            static std::unordered_set<std::string> s_logged;
            if (s_logged.size() < 2000 && s_logged.insert(std::string(low)).second) {
                const char tc[5] = { (char)(t >> 24), (char)(t >> 16), (char)(t >> 8), (char)t, 0 };
                LOG::logline("-- [wallclass] %s %s %s", clutter ? "clutter" : isFlora ? "flora  " : "shell  ", tc, low);
            }
            return clutter;
        }

        // A reference node of one of MW's editor-marker objects ("CLONE TravelMarker", or the bare
        // id). See the deep walk's EDITOR MARKERS refusal.
        static bool isEditorMarkerNode(const char* name) {
            if (!name) return false;
            if (_strnicmp(name, "CLONE ", 6) == 0) name += 6;
            static const char* const kIds[] = { "TravelMarker", "NorthMarker", "DoorMarker",
                                                "PrisonMarker", "TempleMarker", "DivineMarker" };
            for (const char* id : kIds) {
                if (_stricmp(name, id) == 0) return true;
            }
            return false;
        }

        // Is this node inside a DISABLED reference? MW has no separate "hidden" flag: disabling a
        // reference IS app-culling its scene node, and the node stays parented under the cell root
        // (TES3Reference.cpp:474 — disable() = sceneNode->setAppCulled(true), enable() clears it).
        // So appCulled is overloaded: "MW is not drawing this right now" and "this object is not in
        // the world at all" look identical from the graph. A normal walk never has to tell them
        // apart — it stops at appCulled either way — but bypassCullDeep exists precisely to walk
        // THROUGH app-cull, and it must not walk through this one. Quest props parked out of sight
        // (the airborne TR flying chair, waiting for its script to enable it) would otherwise be
        // captured, uploaded, and drawn by the host forever: MW draws nothing, the host draws a
        // ghost, and eviction never disagrees because the node is still perfectly reachable.
        // objectFlags @ 0x8, Disabled = bit 11 (MWSE/TES3Object.h:220, :102), read at the documented
        // offset like referenceLiveKind above (SharedSE keeps TES3::Reference opaque).
        //
        // searchParents=false is for callers that are ALREADY climbing the chain themselves (the
        // eviction sweep): getTes3Reference's own parent search is an unvalidated pointer climb, and
        // the sweep's whole safety argument rests on vtable-validating every hop. Asking each hop
        // about its OWN reference gives the same answer — the node MW app-culls to disable a
        // reference is exactly the node that owns it — without a second, unchecked traversal.
        bool referenceDisabled(const NI::ObjectNET* obj, bool searchParents = true) {
            const void* ref = obj->getTes3Reference(searchParents);
            if (!ref) return false;
            const uint32_t flags = *reinterpret_cast<const uint32_t*>(
                static_cast<const char*>(ref) + 0x8);
            return (flags & 0x800u) != 0;
        }

        // How many shapes would the deep walk have captured under this subtree? Bounds the
        // collateral of the refusal above: "12 subtrees skipped" says nothing about whether the
        // rule is too broad, but "12 subtrees, 47 shapes" does — and it is directly comparable to
        // the residency numbers in the [postload-walk] receipt. Mirrors walk()'s own filters
        // (collision containers hold no render geometry) so the count means the same thing the
        // capture would have. Only ever called on a refused subtree, a handful per cell transition.
        // Does this subtree hold anything that RENDERS? The NiCollisionSwitch question: the node type
        // is used for both invisible collision proxies (which must stay pruned — they draw as white
        // boxes) and for walk-through-but-visible geometry (which must not). Nothing about the node
        // says which, so ask the geometry: a shape with a base texture, or one carrying an enabled
        // stencil (a portal mask is deliberately textureless, or wears stencilerror.dds), is content.
        //
        // Reads the shape's OWN texturing property rather than the accumulated propertyState, which
        // is the conservative direction here: propertyState is only valid after an engine update
        // traversal, and this runs on subtrees the engine has app-culled and may not have updated.
        // Only ever called on an NiCollisionSwitch under the deep walk — 323 NIFs in 40,095 have one
        // at all — so the recursion is off every hot path.
        bool holdsRenderGeometry(const NI::AVObject* av) {
            if (!av) return false;
            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom)) {
                for (const auto* n = &av->propertyNode; n && n->data; n = n->next) {
                    const NI::Property* p = n->data;
                    if (p->isInstanceOfType(NI::RTTIStaticPtr::NiTexturingProperty)) return true;
                    if (p->isInstanceOfType(NI::RTTIStaticPtr::NiStencilProperty)
                        && static_cast<const NI::StencilProperty*>(p)->enabled) return true;
                }
                return false;
            }
            if (!av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) return false;
            const auto* node = static_cast<const NI::Node*>(av);
            const auto count = node->children.getEndIndex();
            for (size_t i = 0; i < count; ++i) {
                if (holdsRenderGeometry(node->children.at(i).get())) return true;
            }
            return false;
        }

        uint32_t countCapturableShapes(const NI::AVObject* av) {
            if (!av) return 0;
            // Mirrors walk()'s prune EXACTLY, including the NiCollisionSwitch narrowing — the count
            // is only meaningful as "what the capture would have taken", so the two must not drift.
            if (av->isInstanceOfType(NI::RTTIStaticPtr::RootCollisionNode)) return 0;
            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiCollisionSwitch)
                && !holdsRenderGeometry(av)) return 0;
            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom)) return 1;
            if (!av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) return 0;
            const auto* node = static_cast<const NI::Node*>(av);
            uint32_t n = 0;
            const auto count = node->children.getEndIndex();
            for (size_t i = 0; i < count; ++i) n += countCapturableShapes(node->children.at(i).get());
            return n;
        }

        // Deliverable A source-mover: does this node — or an ancestor within its OWN object
        // hierarchy — carry an ACTIVE transform-animating controller? referenceLiveKind is a
        // coarse TES3 record-TYPE flag (every Activator/Door is "live"), but the shadow atlas
        // debug view (F12 12) showed most of those never move: a fixed hammock, a still lantern
        // whose only controller flips its flame texture. NI's controller taxonomy is closed —
        // exactly four controllers mutate a node's TRANSFORM (Keyframe / Path / LookAt / Roll);
        // UV/Flip/Vis/Alpha/Material/Color/Morpher/Particle controllers never touch it. So a node
        // driven by an ACTIVE transform controller genuinely moves (→ dynamic shadow tile); a
        // fixture with only a flame-texture controller reads as static (→ cached tile). Walks up
        // to the node owning the TES3 reference (object root); parents above it are shared
        // cell/world scene nodes. Called ONCE per entry at capture, like referenceLiveKind.
        //
        // A SEQUENCE-DRIVEN part counts too (spikes save, 2026-12-06): an activator whose .kf groups play through a
        // NiKeyframeManager on its object root holds its keyframe controllers INACTIVE (flags 0x4: clamp, Active clear)
        // until the manager plays the group, which is after capture. The reactor's rods read as still, and their slide
        // changed the probe-GI wall map's list hash every few frames: ~300 rebuilds a run, each ~39 ms of 'reflect'
        // (the 53-85 ms spikes). So an inactive transform controller counts when the root carries an active manager.
        bool hasTransformAnim(const NI::ObjectNET* obj) {
            bool idleTransform = false;   // a transform controller seen, not active (yet)
            bool rootPlayer = false;      // an active NiKeyframeManager on the object root
            for (const NI::ObjectNET* node = obj; node; ) {
                bool atRoot = false;
                for (const NI::ExtraData* ed = node->extraData; ed; ed = ed->next) {
                    if (ed->isOfType(NI::RTTIStaticPtr::TES3ObjectExtraData)) { atRoot = true; break; }
                }
                for (const NI::TimeController* c = node->controllers; c; c = c->nextController) {
                    const bool active = (c->flags & NI::TimeControllerFlags::Active) != 0;
                    if (c->isInstanceOfType(NI::RTTIStaticPtr::NiKeyframeController)
                     || c->isInstanceOfType(NI::RTTIStaticPtr::NiPathController)
                     || c->isInstanceOfType(NI::RTTIStaticPtr::NiLookAtController)
                     || c->isInstanceOfType(NI::RTTIStaticPtr::NiRollController)) {
                        if (active) { return true; }
                        idleTransform = true;
                    }
                    else if (atRoot && active && c->isInstanceOfType(NI::RTTIStaticPtr::NiKeyframeManager)) {
                        rootPlayer = true;
                    }
                }
                if (rootPlayer && idleTransform) { return true; }   // the root's sequence player will switch them on
                // Stop once the node owning the TES3 reference (object root) is checked — parents
                // above it are shared cell/world nodes not specific to this reference.
                if (atRoot) break;
                if (!node->isInstanceOfType(NI::RTTIStaticPtr::NiAVObject)) break;
                node = static_cast<const NI::AVObject*>(node)->parentNode;
            }
            return false;
        }

        // Engine-informed liveness guard for a stored raw node pointer. A cached leaf keeps a
        // strong ref on ITSELF but NOT on its ancestors, so once MW frees a detached subtree our
        // stored pointer dangles into stale heap and the next deref reads dead memory. Validate
        // against the real NI node-subtype vtables (MWSE-provided addresses in
        // NI::VirtualTableAddress — no disassembly): a freed slot no longer matches any node
        // vtable, so it reads as GONE instead of being chased.
        //
        // Used by BOTH the eviction parent-climb (where it was introduced, 2026-07-20) and the
        // switch-variant pass — one list, so a node type accepted by one is accepted by the other.
        bool isLiveNodeVT(const NI::Node* n) {
            if (!n) return false;
            namespace VA = NI::VirtualTableAddress;
            switch (reinterpret_cast<std::uintptr_t>(n->vTable.asNode)) {
                case VA::NiNode:            case VA::NiBillboardNode:  case VA::BSMirroredNode:
                case VA::NiSwitchNode:      case VA::NiBSAnimationNode: case VA::NiBSParticleNode:
                case VA::NiBSPNode:         case VA::NiFltAnimationNode: case VA::NiLODNode:
                case VA::NiSortAdjustNode:  case VA::AvoidNode:        case VA::RootCollisionNode:
                // MW parents the INTERIOR cell scene under a node carrying the
                // NiBSAnimationManager vtable (every interior chain's 2nd hop — [rescue-diag]
                // 2026-07-21). Rejecting it read the whole interior as freed → mass age-evict
                // → the interior 360° re-capture trickle. NiCollisionSwitch is a common
                // in-mesh node with the same silent-miss failure mode.
                case VA::NiBSAnimationManager: case VA::NiCollisionSwitch:
                    return true;
                default:
                    return false;   // dangling/freed parent, or a node type outside the family
            }
        }

        // THE parent climb — "is this chain still hanging off a live root, and is anything on it
        // hiding the shape?". Extracted so the eviction sweep (parentVerdict) and the Forge feed's
        // offscreen re-emit gate (attachedNow) ask the SAME question of the SAME graph: the two act
        // on the answer at very different cadences (once per 30-frame sweep vs every frame), and a
        // second, separately-maintained copy of these rules is exactly how one of them ends up
        // drawing what the other has already condemned.
        //
        // Verdict: 0 alive / 1 gone / 2 unknown (depth cap — refuse to guess).
        // `p` is the FIRST parent (caller has already handled a null parent, which is an outright
        // detach); every hop after that is vtable-validated before it is dereferenced.
        struct ClimbCounters { unsigned maxDepth = 0, vtBad = 0, disabled = 0, depthCap = 0; };
        int climbParents(NI::Node* p, NI::Node* armRoot, ClimbCounters& cc) {
            for (int depth = 0; depth < kMaxParentDepth; ++depth) {
                if (p == g_objRoot || p == g_pickRoot || p == g_landRoot || (armRoot && p == armRoot)) {
                    if ((unsigned)depth > cc.maxDepth) cc.maxDepth = (unsigned)depth;
                    return 0;
                }
                // Engine-informed guard: a real parent is a live node subtype. A dangling/freed
                // parent fails the vtable check ⇒ the subtree was unlinked and released ⇒ gone.
                if (!isLiveNodeVT(p)) { ++cc.vtBad; return 1; }
                // DISABLED reference (console/script `disable`, quest props). Reachability alone can
                // never retire these: MW hides a reference by app-culling its scene node and leaving
                // it perfectly parented, so the chain stays intact. Ask the reference itself, at the
                // hop that owns it. Order matters: the known-root test above runs FIRST, so MGE's own
                // root app-culls (MW-ONLY-UI suppression, the FP1b arm root) are never examined; and
                // this runs AFTER the vtable guard, so the deref is safe. Testing the Disabled BIT,
                // not app-cull, is what keeps the inactive-POV player body (app-culled but very much
                // enabled) out of it.
                if (p->getAppCulled() && referenceDisabled(p, /*searchParents=*/false)) {
                    ++cc.disabled;
                    return 1;
                }
                NI::Node* next = p->parentNode;
                // Chain ended without reaching a known root: the whole subtree was unlinked (MW
                // removes an object's ROOT node, so the shape keeps a non-null parent that is itself
                // detached). This is the case a plain !parent test would miss.
                if (!next) return 1;
                p = next;
            }
            ++cc.depthCap;
            return 2;
        }

        // Capture-time switch binding. Climb to the nearest NiSwitchNode ancestor and record BOTH
        // the switch and the index of the child we came up through, so a later frame can ask "is
        // this shape's branch still the displayed one?" without re-walking.
        //
        // Why this is needed at all: walk() descends a switch's ACTIVE child only, so a full walk
        // never captures an inactive variant. But ensureLive()'s first-sight capture is driven by
        // the engine classify feed, which hands us leaves directly, with no switch context — and
        // under the Forge seam that lazy path is how nearly everything gets cached (the per-frame
        // refresh walk is skipped, see W3 live-read). So the variant that was active when the
        // player first looked at it gets captured, and nothing ever retires it: it stays parented,
        // so the eviction sweep's chain climb keeps voting ALIVE forever.
        //
        // Bounded by kMaxParentDepth like every other climb here. Called once per entry at capture,
        // alongside referenceLiveKind/hasTransformAnim.
        void bindSwitchOwner(CachedGeometry& e, NI::AVObject* geom) {
            e.switchOwner = nullptr;
            e.switchChild = -1;
            NI::AVObject* child = geom;
            NI::Node* p = geom->parentNode;
            for (int depth = 0; p && depth < kMaxParentDepth; ++depth) {
                if (p->isInstanceOfType(NI::RTTIStaticPtr::NiSwitchNode)) {
                    const auto count = p->children.getEndIndex();
                    for (size_t i = 0; i < count; ++i) {
                        if (p->children.at(i).get() == child) {
                            e.switchOwner = p;
                            e.switchChild = static_cast<int>(i);
                            return;
                        }
                    }
                    return;     // switch found but our chain isn't among its children — leave unbound
                }
                child = p;
                p = p->parentNode;
            }
        }

        // Capture-time NiVisController binding — the visibility twin of bindSwitchOwner, and needed
        // for the same reason: the flag lives on an ancestor the cache stops visiting the moment it
        // is set, so nothing downstream can notice. Record the nearest owner (the shape itself
        // counts — a controller may target the NiTriShape directly) so a later frame can ask "has
        // your owner been hidden?" without re-walking. Bounded by kMaxParentDepth like every other
        // climb here; called once per entry at capture, alongside bindSwitchOwner.
        // FOG-MAP binding (see CachedGeometry::fogMap). A dynamic effect in a node's effect list reaches that
        // node's whole subtree, so the nearest ancestor carrying a NIF NiTextureEffect wins. The game's shared
        // enchant effect is excluded: it has its own top-down path (stampEnchantGlow).
        std::vector<NI::Pointer<NI::TextureEffect>> g_fogMapPins;
        void bindFogMap(CachedGeometry& e, NI::AVObject* geom) {
            e.fogMap = nullptr;
            NI::TextureEffect* enchant = MGE::WorldControllerView::enchantedItemEffect();
            NI::Node* p = geom->parentNode;
            for (int depth = 0; p && depth < kMaxParentDepth; ++depth) {
                for (const NI::DynamicEffectLinkedList* l = &p->effectList; l && l->data; l = l->next) {
                    NI::DynamicEffect* fx = l->data;
                    if (fx == enchant || !fx->isInstanceOfType(NI::RTTIStaticPtr::NiTextureEffect)) continue;
                    auto* te = static_cast<NI::TextureEffect*>(fx);
                    // The NIF's texture type and coordinate generation sit in the fields SharedSE leaves unnamed,
                    // read off a live effect (fog save 2026-12-06): 0x10C filtering, 0x110 clamp, 0x114 type,
                    // 0x118 coordinate generation — the reactor's (2, 0, 3, 0) against the NIF's TRILERP / CLAMP /
                    // FOG_MAP / WORLD_PARALLEL, and the bronze bars' environment maps (2, 3, 2, 2). Fog maps that
                    // project world-parallel only: the others are environment maps (a different overlay).
                    if (te->unknown_0x114 != 3 || te->unknown_0x118 != 0) continue;
                    static std::unordered_set<const void*> s_logged;
                    if (s_logged.size() < 16 && s_logged.insert(te).second) {
                        LOG::logline(">> [fogmap] bound %s (clamp %d) above shape '%s'",
                                     (te->sourceTexture && te->sourceTexture->fileName) ? te->sourceTexture->fileName : "-",
                                     te->unknown_0x110, geom->name ? geom->name : "");
                    }
                    bool pinned = false;
                    for (const auto& q : g_fogMapPins) { if (q.get() == te) { pinned = true; break; } }
                    if (!pinned) { g_fogMapPins.emplace_back(te); }
                    e.fogMap = te;
                    return;
                }
                if (p->getTes3Reference(false)) break;   // the object root: nodes above are shared cell nodes
                p = p->parentNode;
            }
        }

        void bindVisOwner(CachedGeometry& e, NI::AVObject* geom) {
            e.visOwner = nullptr;
            if (hasController(geom, NI::RTTIStaticPtr::NiVisController)) {
                e.visOwner = geom;      // pinned by g_geomRefs — the one owner needing no vtable guard
                return;
            }
            NI::Node* p = geom->parentNode;
            for (int depth = 0; p && depth < kMaxParentDepth; ++depth) {
                if (hasController(p, NI::RTTIStaticPtr::NiVisController)) {
                    e.visOwner = p;
                    return;
                }
                p = p->parentNode;
            }
        }

        // Capture-time PORTAL-OBJECT binding — the grouping key for the stencil "fake hole" portals
        // (see CachedGeometry::portalOwner). Every shape of one PLACED object resolves to the same
        // TES3 reference, so the reference pointer IS the object identity; nothing here has to climb
        // or guess, and the answer is immune to how the artist nested the mesh — which matters,
        // because the family nests every way there is (see the field comment).
        //
        // Null when the shape has no reference (sky, landscape, first-person arms). That is the
        // fail-SAFE direction: a roled shape that cannot name its object simply never becomes a
        // portal, and renders exactly as it does today. The alternative — falling back to the
        // topmost ancestor — would resolve to the CELL ROOT and quietly enrol every shape in the
        // cell as a portal member.
        //
        // Identity only. The pointer is never dereferenced, so unlike switchOwner/visOwner it needs
        // no vtable guard; purgeAll clears it so a recycled address cannot join two objects.
        void bindPortalOwner(CachedGeometry& e, NI::AVObject* geom) {
            e.portalOwner = geom->getTes3Reference(/*searchParents=*/true);
        }

        // Offscreen shadow-caster PRE-DISTANCE predicate — a byte-for-byte mirror of the filter in
        // renderprocess.cpp buildGeometryDrawLists' offscreen re-emit loop, MINUS the per-frame parts
        // (distance, visible-set, suppressedFrame, want-flags), which the consumer keeps. It reads only
        // capture-time classification fields, so membership changes only when those are (re)computed.
        // Keep in exact sync with that loop; a mesh that is a candidate there MUST be a candidate here.
        bool isMoverCandidate(const CachedGeometry& e) {
            if (e.isSky || e.isFP) return false;
            const bool isMM = !e.isLandscape && !e.blendEnable && hasBaseTex(e)
                              && isMultiMapTex(e);
            if (e.isSkinned) {
                return !(e.skinnedUnsupported || e.numBones == 0);
            }
            if (isMM) {
                return true;
            }
            if (e.isLive && !e.blendEnable && !e.isLandscape) {
                if (!hasBaseTex(e) && e.isPickRoot) return false;   // collision proxies only
                return true;
            }
            return false;
        }

        // Add/drop the key from every derived membership set (mover / sky / FP) to match the
        // entry's current classification. Called wherever classification fields are (re)computed.
        // The mover rule is unchanged from updateMoverMembership; sky/FP membership is the raw
        // classification bit — the consumers keep their own per-frame filters (freshness, slot).
        void updateDerivedMembership(uint32_t key, const CachedGeometry& e) {
            if (isMoverCandidate(e)) g_moverCandidates.insert(key);
            else                     g_moverCandidates.erase(key);
            if (e.isSky) g_skyKeys.insert(key);
            else         g_skyKeys.erase(key);
            if (e.isFP)  g_fpKeys.insert(key);
            else         g_fpKeys.erase(key);
            if (e.switchOwner) g_switchKeys.insert(key);
            else               g_switchKeys.erase(key);
            if (e.visOwner) g_visKeys.insert(key);
            else            g_visKeys.erase(key);
            // Portal roles are re-derived by extractMaterial, so membership is refreshed with it.
            if (e.stencilRole) g_portalRoleKeys.insert(key);
            else               g_portalRoleKeys.erase(key);
        }

        void refaceBillboardImpl(NI::BillboardNode* bb, NI::Camera* cam) {
            const NI::Point3& wt = bb->worldTransform.translation;
            // Guard the erect-mod up-∞ LookUpTarget (z≈3.4e38): never re-face or
            // recompute a node whose world position is non-finite / astronomical.
            if (!(std::isfinite(wt.x) && std::isfinite(wt.y) &&
                  std::isfinite(wt.z) && std::fabs(wt.z) < 1.0e30f)) {
                return;
            }
            // Match the engine's order: recompute the billboard's own world
            // from its parent FIRST (the parent carries the erect-mod
            // NiLookAtController "gravity" → a vertical world up), THEN
            // rotateToCamera. RotateAboutUp mode preserves the world up, so
            // feeding it the fresh parent-derived up is what keeps the flame
            // vertical. Without this it yawed around a stale up (flame tilted
            // until an F11 seam cycle let a real engine render re-seed it).
            // bUpdateChildren=false — children are re-derived below.
            bb->update(0.0f, false, false);
            bb->rotateToCamera(cam);
            // Re-derive children off the freshly-rotated billboard world
            // (child.world = billboard.world * child.local). update() on the
            // CHILDREN only — calling it on the billboard itself would rebuild
            // its world from parent*local and clobber the facing just set.
            const auto count = bb->children.getEndIndex();
            for (size_t i = 0; i < count; ++i) {
                if (NI::AVObject* child = bb->children.at(i).get())
                    child->update(0.0f, false, true);
            }
        }

        void visitGeometry(NI::TriBasedGeometry* geom, bool inCharacter) {
            auto* data = geom->getModelData().get();
            if (!data) return;

            const uint32_t key = reinterpret_cast<uint32_t>(geom);

            // Skin state: a valid SkinInstance with SkinData + bone array.
            NI::SkinInstance* si = geom->skinInstance.get();
            NI::SkinData*     sd = si ? si->skinData.get() : nullptr;
            const bool sk = (si && sd && si->bones);

            ++g_visitedThisFrame;

            auto it = g_cache.find(key);
            if (it != g_cache.end() && it->second.dataPtr != data) {
                // Recycled NiTriShape address (or a live setModelData swap): the entry
                // describes a different mesh — drop it and rebuild through the fresh path.
                emisUngroup(key, it->second);  // leave the fixture group before the entry dies
                releaseEntry(it->second);
                g_cache.erase(it);
                g_geomRefs.erase(key);   // key leaving the cache → drop the engine ref
                it = g_cache.end();
            }
            if (it == g_cache.end()) {
                // Post-load window budget (armed only around the window walk). Gates FIRST SIGHT
                // only — the refresh path above is correctness and is never throttled. A turned-away
                // key is simply not cached yet, so nothing references it and nothing can evict it;
                // the next window frame's walk meets it again. Same carry-over contract as
                // ensureLive's g_captureBudget, applied to the walk instead of the classify set.
                if (g_windowCaptureBudget == 0) {
                    ++g_windowCaptureDeferred;
                    return;
                }
                if (g_windowCaptureBudget > 0) --g_windowCaptureBudget;
                MGE_ZoneScopedN("GeomCache:capture");   // first sight only: separates capture from traversal
                // A PARKED key seen again is live outside the parked exterior: the 3rd-person player
                // (WorldObjectRoot, no cell) is parked on the way in and re-captured inside under the
                // same shape addresses. Two copies of one key broke the way out: purgeAll queued this
                // copy's key, restoreParked put the parked copy back, and the drain then released the
                // shared slot under it — a "captured" entry with no slot, never re-shipped (the body
                // gone after an exit). Keep one copy: drop the parked one. Not an eviction — the
                // slot it held is this capture's (g_keySlot), and g_geomRefs takes the pin below.
                if (!g_parked.empty()) {
                    auto pit = g_parked.find(key);
                    if (pit != g_parked.end()) {
                        g_parked.erase(pit);
                        g_parkedRefs.erase(key);
                        ++g_parkResighted;
                    }
                }
                auto& e = g_cache[key];
                ++g_captureTotal;   // the ONE first-sight insertion point (walk + ensureLive)
                // Take the engine reference the moment the key enters the cache. `geom` is provably
                // alive here (we are dereferencing it), and holding this ref is what makes every LATER
                // deref of this key safe — including ensureLive()'s, on an offscreen key, frames after
                // the engine dropped the object. Released only where the key leaves the cache.
                g_geomRefs[key] = geom;
                e.numBones = 0; e.skinnedUnsupported = false;
                e.dataPtr = data;
                e.billboard = geom->parentNode
                           && geom->parentNode->isInstanceOfType(NI::RTTIStaticPtr::NiBillboardNode);
                if (!g_capturingHeroProto && !g_heroLiveData.empty()) { heroAlignLiveClone(geom, data); }   // Phase 7
                // Material first: uploadEntry reads the captured map UV sets (baseUV/
                // darkUV/detailUV/glowUV, set here) to size the VB's UV-set count.
                { MGE_ZoneScopedN("GeomCache:cap.material"); extractMaterial(e, geom); }
                if (sk) {
                    MGE_ZoneScopedN("GeomCache:cap.skinned");
                    buildSkinnedVB(e, geom, data, si, sd);          // static
                    if (!e.skinnedUnsupported) buildBonePalette(e, geom, si, sd);
                } else {
                    MGE_ZoneScopedN("GeomCache:cap.upload");
                    uploadEntry(e, geom, data, key);
                }
                { MGE_ZoneScopedN("GeomCache:cap.world"); captureWorld(e, geom); }  // bounds center
                e.dynamicHint = (sk || inCharacter) ? 4 : 0;
                e.lastFrame = g_frame;
                if (g_walkingOffViewBody) { stampOffView(e, geom, si, sd); g_offViewBodyKeys.push_back(key); }
                e.homeInteriorCell = g_captureInteriorCell;         // cell-grid eviction home tag
                e.isLandscape = g_walkingLandscape;
                e.isPickRoot = g_walkingPick;
                // C4d: inCharacter is the cheap verdict (full-walk path); the reference
                // walk is authoritative and also covers the ensureLive lazy-capture path
                // (which passes inCharacter=false) — an NPC's equipment resolves to the
                // NPC reference either way. Sky/landscape never have a TES3 reference.
                // Deliverable A: classify the LIVE category, then decide `animated` = does this part
                // actually MOVE. Character parts (inCharacter — incl. MW's RIGID hair/neck/limbs
                // attached to animated bones) and definite-mover records (NPC/Creature/Door) are
                // movers by construction → animated. Only an Activator is ambiguous, so ONLY it pays
                // the transform-controller walk (silt strider animates → dyn; still hammock → static).
                {
                MGE_ZoneScopedN("GeomCache:cap.classify");
                const LiveKind kind = (g_walkingSky || g_walkingLandscape)
                                      ? LiveKind::None
                                      : (inCharacter ? LiveKind::Mover : referenceLiveKind(geom));
                e.isLive   = (kind != LiveKind::None);
                e.isActorPart = (kind == LiveKind::Mover);
                {
                    bool flora = false;
                    e.isClutter = (kind == LiveKind::None) && !g_walkingSky && !g_walkingLandscape && referenceIsClutter(geom, &flora);
                    e.isFlora = (kind == LiveKind::None) && !g_walkingSky && !g_walkingLandscape && flora;
                    if (kind == LiveKind::None && !g_walkingSky && !g_walkingLandscape) {
                        const NI::AVObject* p = geom;
                        for (int up = 0; p && up < 32 && !p->getTes3Reference(false); ++up) { p = p->parentNode; }
                        if (p && p->getTes3Reference(false)) { e.refKey = IPC::refOriginKey(p->localTranslate.x, p->localTranslate.y, p->localTranslate.z); }
                    }
                }
                e.animated = (kind == LiveKind::Mover)
                          || (kind == LiveKind::Ambiguous && hasTransformAnim(geom));
                }
                e.isSky = g_walkingSky;
                e.isFP = g_walkingFP;
                if (g_walkingSky) e.skyOrder = g_skyVisitCounter++;  // SK2 back-to-front key
                // NiSwitchNode variant binding (day/night window glow). Sky is exempt: the sky walk
                // has its own visibility rules and carries no switch variants.
                {
                MGE_ZoneScopedN("GeomCache:cap.bind");
                if (!g_walkingSky) bindSwitchOwner(e, geom);
                // NiVisController binding (animated hide/show). Sky is exempt for the same reason
                // as the switch binding: the sky walk has its own visibility rules.
                if (!g_walkingSky) bindVisOwner(e, geom);
                if (!g_walkingSky) bindFogMap(e, geom);
                // Portal-object identity (stencil "fake hole" grouping key). Sky is exempt for the
                // same reason as the two bindings above, and carries no TES3 reference anyway.
                if (!g_walkingSky) bindPortalOwner(e, geom);
                e.mirrored = computeMirrored(e);                    // winding flip for depth/shadow
                }
            } else {
                auto& e = it->second;
                e.lastFrame = g_frame;
                if (g_walkingOffViewBody) { stampOffView(e, geom, si, sd); g_offViewBodyKeys.push_back(key); }
                e.homeInteriorCell = g_captureInteriorCell;         // cell-grid eviction home tag
                e.isLandscape = g_walkingLandscape;
                e.isPickRoot = g_walkingPick;
                e.isSky = g_walkingSky;
                e.isFP = g_walkingFP;
                if (g_walkingSky) e.skyOrder = g_skyVisitCounter++;  // SK2 back-to-front key
                bool transformChanged = true;   // skinned/inCharacter paths always re-derive
                if (sk) {
                    // Static skinned VB: rebuild only on revision / skin-state change.
                    if (data->revisionID != e.revisionID || !e.isSkinned) {
                        extractMaterial(e, geom);
                        buildSkinnedVB(e, geom, data, si, sd);
                    }
                    if (!e.skinnedUnsupported) buildBonePalette(e, geom, si, sd);  // per frame
                    captureWorld(e, geom);                                   // bounds center
                    e.dynamicHint = 4;
                } else {
                    // Non-skinned upload decision:
                    //  - Sky (dome + SK2): the host consumes only STATIC vertex data — it colours the
                    //    dome geometrically (skyZenith gradient; baked vcol ignored) and the SK2 shapes'
                    //    orbit + weather/night fade ride SkyDrawWire per-frame (world transform +
                    //    matColor/matAlpha), NOT the VB. MW bumps the sky's revisionID EVERY frame
                    //    (atmosphere gradient / star fade), but the VB never meaningfully changes, so
                    //    re-uploading it is a pure per-frame IPC tax (~0.85ms blocking round-trip for a
                    //    ~5KB blob). Refresh only the cheap CPU-side MATERIAL that buildSkyDrawList reads
                    //    (e.matColor/e.matAlpha) and skip the VB re-upload — the mesh shipped once on
                    //    first capture (new-entry branch).
                    //  - Everything else: re-extract + re-upload on revision/skin change.
                    if (g_walkingSky) {
                        extractMaterial(e, geom);
                        // SK4 live vertex colour: MW rebakes sky vcols in place (cloud weather/
                        // time-of-day tint, star fade) but the VB + wire capture shipped once, so
                        // vcol-routed shapes froze at capture-time colours (the "F11 off/on
                        // catches up" bug — the toggle evicts + recaptures). Hash the live vcols
                        // of vColSource==2 shapes (the only ones whose real vcol ships — see the
                        // Tier 2a rule in uploadEntry) and re-run the full upload on change,
                        // which re-bakes the VB, re-ships the wire capture, and re-bases the
                        // SK3 UV baselines (offset correctly returns 0 for the fresh bake).
                        if (e.hasVertexColor && e.vColSource == 2 && data->color) {
                            const uint32_t liveHash = hashVertexColors(
                                data->color, (uint32_t)data->getActiveVertexCount());
                            if (liveHash != e.skyVcolHash) {
                                static uint32_t s_sk4Logged = 0;
                                if (s_sk4Logged < 8) {
                                    ++s_sk4Logged;
                                    LOG::logline(">> [sk4] sky vcol changed: key=%08X tex=%s vc=%u — re-upload",
                                                 key, e.textureName ? e.textureName : "(none)",
                                                 (unsigned)data->getActiveVertexCount());
                                }
                                uploadEntry(e, geom, data, key);
                            }
                        }
                        // SK3 cloud scroll: MW rebakes the cloud shape's UVs every frame (the
                        // per-frame sky revisionID bump), but the VB shipped once — derive the
                        // uniform scroll offset from vertex 0 instead; buildSkyDrawList ships it
                        // and sky.vert adds it back. One-shot uniformity check: the last vertex
                        // must have moved by the same delta (MW shifts the whole set together).
                        if (const auto* uvs = data->textureCoords) {
                            e.skyUVOffset[0] = uvs[0].x - e.skyBaseUV[0];
                            e.skyUVOffset[1] = uvs[0].y - e.skyBaseUV[1];
                            static bool s_sk3Checked = false;
                            if (!s_sk3Checked
                                && (std::fabs(e.skyUVOffset[0]) > 0.01f || std::fabs(e.skyUVOffset[1]) > 0.01f)) {
                                s_sk3Checked = true;
                                const uint32_t last = data->getActiveVertexCount()
                                    ? (uint32_t)data->getActiveVertexCount() - 1u : 0u;
                                const float dxL = uvs[last].x - e.skyBaseUVLast[0];
                                const float dyL = uvs[last].y - e.skyBaseUVLast[1];
                                LOG::logline(">> [sk3] cloud UV scroll live: v0 offset=(%.4f,%.4f) vLast delta=(%.4f,%.4f)%s",
                                             e.skyUVOffset[0], e.skyUVOffset[1], dxL, dyL,
                                             (std::fabs(dxL - e.skyUVOffset[0]) > 0.001f
                                              || std::fabs(dyL - e.skyUVOffset[1]) > 0.001f)
                                                 ? "  !! NON-UNIFORM — offset transport is wrong for this shape" : "");
                            }
                        }
                    } else if ((data->revisionID != e.revisionID) || e.isSkinned) {
                        extractMaterial(e, geom);
                        uploadEntry(e, geom, data, key);
                    } else if (e.texAnimated) {
                        // Flip book: the bound texture can differ from last frame's with no
                        // revisionID movement at all (see refreshAnimatedTexture).
                        refreshAnimatedTexture(e, geom);
                    } else if (e.d3dTexture == nullptr && e.textureName != nullptr) {
                        // UNRESOLVED-TEXTURE RETRY. getDX9Texture returns null while MW has not yet
                        // uploaded the NiSourceTexture (rendererData null) — the texture streams in
                        // lazily, on MW's schedule. A STATIC shape (a roof, a wall) never bumps
                        // revisionID, so without this the entry captured mid-stream keeps
                        // d3dTexture=null for the rest of the session and the host draws it
                        // untextured/white. Hoisting the walk to BeginScene(0) widened exactly this
                        // race, which is why it shows on this branch.
                        //
                        // textureName != nullptr is what separates "should have a texture, didn't
                        // resolve" from "legitimately textureless" (both null) — the latter is a real
                        // class we must NOT churn on (see the textureless-visual-drop regression), and
                        // it never enters this branch. Self-limiting: an entry retries only until its
                        // texture lands, so the steady-state cost is zero. Material only — the VB is
                        // unaffected by texture residency, so no re-upload and no wire traffic.
                        extractMaterial(e, geom);
                    }
                    // OWN-LIGHT RETRY: a LIGH fixture's glowing shape captured before its light
                    // reached the snapshot (see computeEmissiveGain). Gain only — the material and
                    // VB are already right; emissiveForDraw reads the new gain on the next list.
                    // Self-limiting: the budget runs out, or the light is found and zeroes it.
                    if (e.emisOwnRetry > 0) {
                        computeEmissiveGain(e, geom);
                    }
                    // Transform (orbit for sky) + dynamic hint, shared by sky and opaque.
                    if (inCharacter) {
                        captureWorld(e, geom);
                        e.dynamicHint = 4;
                    } else {
                        float newTransform[16];
                        buildD3DTransform(newTransform, geom);
                        if (e.billboard) faceBillboard(newTransform, geom);
                        if (memcmp(newTransform, e.worldTransformD3D, sizeof(newTransform)) != 0) {
                            e.dynamicHint = 4;
                            e.lastMoveFrame = g_frame;
                            memcpy(e.worldTransformD3D, newTransform, sizeof(newTransform));
                            ExactPos::worldT(geom, e.worldT);   // captureWorld's twin, on change only
                        } else {
                            transformChanged = false;   // mirrored can't have flipped
                            if (e.dynamicHint > 0) {
                                --e.dynamicHint;
                            }
                        }
                    }
                }
                // Animated material (NiAlphaController / NiMaterialColorController). Placed OUTSIDE
                // the skinned/non-skinned split because both kinds carry them — the census's own
                // examples are creature meshes (spriggan_summon, were_morph) — and outside the
                // else-if chains inside them because a shape can be flip-book AND alpha-animated,
                // which magic VFX routinely are. Idempotent after a re-extract, so order is free.
                if (e.matAnimated) refreshAnimatedMaterial(e, geom);
                // Winding flip for depth/shadow. The sign is a pure function of the
                // world/bone transform, so recompute only when that changed (skinned
                // and inCharacter paths re-derive every frame; the static path's
                // memcmp above proves it identical).
                if (transformChanged) {
                    e.mirrored = computeMirrored(e);
                }
            }
            // Derived membership (mover / sky / FP sets): the entry (new or refreshed) is now
            // fully classified. Covers full-walk capture/refresh AND ensureLive's first-sight
            // lazy capture (which routes through here). The ensureLive REFRESH path re-checks
            // separately on reclassify.
            auto mit = g_cache.find(key);
            if (mit != g_cache.end()) updateDerivedMembership(key, mit->second);
        }

        // Morrowind's legacy fake-shadow geometry: an untextured, fully OPAQUE box that ships
        // inside a fixture's own mesh (light_de_lantern_10 has `Tri ShadowBox`; the working
        // light_de_lantern_08 has none — that is the entire difference between them). Captured, it
        // becomes a host shadow caster that ENCLOSES the fixture's own light and cages it. And
        // because its material emissive is (0,0,0) it can never be `emissiveHot`, so not one of the
        // five emissive-carve knobs can reach it — which is exactly why that panel read as a row of
        // settings with no effect. It is decoration for an engine feature we replaced; drop it.
        //
        // THE MATCH MUST BE EXACT-OR-NUMERIC, NEVER A PREFIX. A census of the three vanilla BSAs
        // turns up two unrelated families sharing the word: the legacy geometry (`Tri Shadow` x64,
        // `Tri ShadowBox` x55, `ShadowBox02..04`, `Tri Shadow01`) and CREATURES that are simply
        // called Shadow — `Tri Shadow_Wolf`, `Tri ShadowGuar`, `Tri Shadowrat`,
        // `Tri ShadowBoneWalker`, `Tri Shadowbody/neck/mandible02`, `Shadow_Goblin2Head`,
        // `ShadowL2_01`, `ShadowR3S0`. A `strncmp(name, "Shadow", 6)` would delete the shadow wolf.
        // So: strip NetImmerse's "Tri " shape prefix, require "shadow" (+ optional "box"), then
        // allow only digits before the terminator.
        //
        // The prefix strip LOOPS. A shape inside an already-"Tri "-named node inherits the prefix
        // twice — the 25 `td/*anim_death*.nif` blobs are literally `Tri Tri Shadow` under a node
        // called `Tri Shadow`. That used to be caught by the wrapper NODE's prune, so one strip was
        // enough; now that the node prune no longer takes the subtree with it (see walk()), the
        // shape name has to answer for itself. Widening the strip can only add names of the form
        // "Tri "*"shadow[box][digits]", which are the same family.
        static bool isLegacyShadowGeometry(const char* name) {
            if (!name) { return false; }
            const char* n = name;
            while (_strnicmp(n, "Tri ", 4) == 0) { n += 4; }   // shapes carry it, wrapping nodes may too
            if (_strnicmp(n, "shadow", 6) != 0) { return false; }
            n += 6;
            if (_strnicmp(n, "box", 3) == 0) { n += 3; }
            while (*n >= '0' && *n <= '9') { ++n; }
            return *n == '\0';
        }

        // bypassCull skips the entry's own app-cull check. Used for a NiSwitchNode's
        // active child: switchIndex already selected it, and a menu-frame cull pass may
        // have transiently app-culled it; the cache frustum-culls later anyway.
        void walk(NI::AVObject* av, bool inCharacter = false, bool bypassCull = false,
                  bool bypassCullDeep = false) {
            if (!av) return;
            // Resumable window walk: the budget is spent, so stop traversing (the next frame resumes
            // at this cell root). Counted as one deferral, which holds the window open.
            if (g_winStopAtBudget && g_windowCaptureBudget == 0) {
                if (!g_winStopped) { g_winStopped = true; ++g_windowCaptureDeferred; }
                return;
            }
            const bool culled = av->getAppCulled();
            if (culled && !bypassCull && !bypassCullDeep) return;
            // A bypass is in effect and this node is app-culled — so ask WHY it is culled before
            // un-hiding it. MW encodes "reference disabled" as app-cull on the reference's scene
            // node (see referenceDisabled), which is not the off-screen case the bypass is for: a
            // disabled object is not in the world, and capturing it hands the host a ghost that MW
            // itself never draws. Only pay the reference lookup on nodes that are actually culled —
            // a handful per deep walk, and zero on the normal path, which never gets here.
            if (culled && bypassCullDeep && referenceDisabled(av)) {
                ++g_deepDisabledSkips;
                const uint32_t shapes = countCapturableShapes(av);
                g_deepDisabledShapes += shapes;
                // Name every refusal on the window's FIRST frame only (a dozen lines per cell
                // transition, never on the hot path). This is the over-skip check: the names must
                // be quest props, and the shape total must stay small next to the receipt's
                // capture count. Without it "skipped 12" is unfalsifiable.
                if (g_postLoadFramesUsed == 0) {
                    const char* nm = av->getName();
                    LOG::logline(">> [disabled-skip] '%s' shapes=%u at (%.0f,%.0f,%.0f)",
                                 nm ? nm : "(unnamed)", shapes,
                                 av->worldBoundOrigin.x, av->worldBoundOrigin.y,
                                 av->worldBoundOrigin.z);
                }
                return;
            }
            // EDITOR MARKERS (TravelMarker, NorthMarker, DoorMarker, PrisonMarker, TempleMarker,
            // DivineMarker): Construction Set aids MW app-culls on the reference node, so in game they
            // look exactly like an off-screen fixture to the deep walk, which un-hid them. 2026-12-07,
            // Narsis Guild of Mages: Commons: an untextured `marker_travel` (r 128) parked at the world
            // ORIGIN entered the interior whole-cell list, stretched the probe-volume fit 16 km tall
            // (voxel 80 -> 896 u) and left the room with no probe GI at all. Identified by the ref's
            // object ID, as the engines do (OpenMW isHiddenMarker + its default-statics table): the
            // reference node is named "CLONE <id>". The NIFs carry no "MRK" data (checked). Culled
            // only, so the console's "tm" (which un-culls markers) still behaves as MW does.
            if (culled && bypassCullDeep && isEditorMarkerNode(av->getName())) {
                return;
            }
            // bypassCullDeep un-hides app-culled subtrees to reach off-screen fixtures (post-purge
            // capture), but MW app-culls COLLISION geometry (RootCollisionNode / NiCollisionSwitch)
            // PERMANENTLY — not for being off-screen. Un-hiding it captures textureless collision
            // meshes that then draw as white boxes. These node types never hold render geometry, so
            // skip their whole subtree. Only under bypassCullDeep: a normal walk never reaches them
            // (app-cull stops it at the check above), so this adds no cost to the common path.
            //
            // ⚠ THE TWO NODE TYPES ARE NOT THE SAME CLAIM. `RootCollisionNode` wraps the invisible
            // collision hull and nothing else — pruning its subtree is exactly right. But
            // `NiCollisionSwitch` exists to hold geometry that RENDERS AND DOES NOT COLLIDE, which
            // is precisely what a quad you can walk over needs; comGravePit parks its portal
            // `stencilMask` under one. Taking both wholesale was the ShadowBox fallacy again (a node
            // TYPE, like a node NAME, is not a promise about what is inside it): the deep walk
            // dropped the mask while an ordinary walk kept it, so the portal worked or not depending
            // on WHICH WALK happened to register the mesh first.
            //
            // The original white-box evidence is real, though, so this narrows rather than reverts.
            // Censused over the install: of 931 NiCollisionSwitch subtrees, 652 hold untextured
            // geometry only (the white boxes) and 279 hold textured or stencil-roled render
            // geometry. So descend only into the second kind — the collision proxies stay pruned.
            if (bypassCullDeep && av->isInstanceOfType(NI::RTTIStaticPtr::RootCollisionNode)) {
                return;
            }
            if (bypassCullDeep && av->isInstanceOfType(NI::RTTIStaticPtr::NiCollisionSwitch)
                && !holdsRenderGeometry(av)) {
                return;
            }

            // Legacy fake-shadow geometry — see isLegacyShadowGeometry. Pruned on EVERY walk, not
            // just the deep one: the whole point is that it must never reach the host, neither as a
            // draw nor as the shadow caster that cages its own fixture's light.
            //
            // ⚠ A SHAPE BY THIS NAME IS THE BLOB. A NODE BY THIS NAME IS ONLY A WRAPPER, and a
            // wrapper is not a promise about what is inside it. Returning here used to take the
            // whole subtree, which deleted every mesh whose author parked real geometry under a
            // node they happened to call `ShadowBox`. Censused with tools/nif-shadowbox-census.py
            // over 47,415 NIFs: 1,535 shadow-named nodes, of which the subtree prune was doing real
            // work in exactly ONE mesh and real damage in NINE —
            //   * 8 silverware candle replacers (L/[LI]ight_Com_Candle_02/03/08/09/10/14/15/16.nif)
            //     hang their ENTIRE metal body, `Base` -> `Tri Base 0..4`, under `ShadowBox`. That
            //     is the reported "silver part missing in first person": 35 shapes deleted, the
            //     additive `Reflection` copy left behind (it lives under `BoneOffset`), so the
            //     candle kept a metal-coloured ghost and lost its body.
            //   * 25 td/*anim_death*.nif blobs are `Tri Tri Shadow` — now caught by the shape test
            //     itself (the looped "Tri " strip above).
            //   * x32/l/wr_light_wall02.nif's `Shadowbox` holds `Box001`, a blob the name test
            //     cannot see. It is APP_CULLED, so the ordinary walk already stops above; only the
            //     deep walk bypasses that, which is precisely where the node prune is kept.
            // Zero over-prune sites in the vanilla BSAs — this is a modded-mesh class, and it will
            // keep arriving, because nothing stops an author from naming a node anything.
            if (isLegacyShadowGeometry(av->getName())
                && (bypassCullDeep || av->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom))) {
                return;
            }

            // W1.5 active-cell gate: skip anything whose world bound lies entirely
            // beyond the gate sphere — a NiNode prunes its whole subtree (per-cell
            // containers at the roots' direct children), a leaf prunes itself (cell
            // bounds are ~half-a-diagonal fat, so a kept edge cell still has a far
            // half worth trimming). Distance-only (not frustum) so panning never
            // churns capture. The sky walk is exempt — sky shapes ride orbit
            // transforms unrelated to eye distance.
            // HORIZONTAL distance (2026-10-21): height changes in seconds (levitation, a fall, a
            // descent onto a town) and MW's grid does not move with it. Measured in 3D, a save
            // 13667 u above Old Ebonheart left the whole town outside the gate; flying down, it
            // entered MW's view all at once and trickled in through the first-sight budget, whole
            // buildings missing (DL had already yielded them) for a second or more.
            if (g_gateThisFrame && !g_walkingSky && !g_walkingFP) {
                const float dx = av->worldBoundOrigin.x - g_gateEye[0];
                const float dy = av->worldBoundOrigin.y - g_gateEye[1];
                const float reach = g_gateRadius + av->worldBoundRadius;
                if (dx * dx + dy * dy > reach * reach) {
                    ++g_gateSkipsThisFrame;
                    return;
                }
            }

            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom)) {
                // NiParticles ARE NiTriBasedGeom in MW's RTTI, so they land here — but
                // visitGeometry would capture only the particle CENTERS as a degenerate mesh
                // (the billboarded quads are generated by MW's particle renderer at draw time).
                // In the FP walk, collect them for client-side billboarding instead of shipping
                // the useless point-mesh. World particles keep the captureAlphaDraw path.
                if (g_walkingFP && av->isInstanceOfType(NI::RTTIStaticPtr::NiParticles)) {
                    auto* pgeom = static_cast<NI::Particles*>(av);
                    // Register the base-map texture HERE: the FP walk intercepts particles before
                    // the NiGeometry branch (and they aren't cached → no extractMaterial), so
                    // without this the reverse map never learns the flame texture and the host
                    // draws it white/pale until a 3rd-person world render registers it for us.
                    if (auto* ps = reinterpret_cast<NI::PropertyState*>(pgeom->propertyState)) {
                        if (ps->texture) {
                            const auto* bm = ps->texture->getBaseMap();
                            if (bm && bm->texture) registerTextureName(bm->texture.get());
                        }
                    }
                    g_fpParticleSystems.push_back(pgeom);
                    return;
                }
                visitGeometry(static_cast<NI::TriBasedGeometry*>(av), inCharacter);
                return;
            }

            // AT3 captured-alpha: NiParticles (chimney smoke, candle/camp flames) derive from
            // NiGeometry but NOT NiTriBasedGeom, so visitGeometry never sees them and their GPU
            // texture never lands in g_textureNameMap. Register the base-map name here (leaf,
            // registration-only — no capture; MW still simulates + billboards the particles) so
            // the client's captureAlphaDraw can resolve rs.texture -> a bindless slot.
            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiGeometry)) {
                auto* geom = static_cast<NI::Geometry*>(av);
                auto* ps = reinterpret_cast<NI::PropertyState*>(geom->propertyState);
                if (ps && ps->texture) {
                    const auto* baseMap = ps->texture->getBaseMap();
                    if (baseMap && baseMap->texture) {
                        registerTextureName(baseMap->texture.get());
                    }
                }
                return;
            }

            // NiSwitchNode (e.g. "Glow in the Dark"'s NightDaySwitch): only the child
            // at switchIndex is displayed. Walk that child EXPLICITLY rather than
            // iterating all children and trusting per-child app-cull — in menu frames
            // the engine's cull pass can leave the inactive (day) variant un-culled and
            // the active (night) one culled, so the generic NiNode path below would
            // capture the wrong variant (day window showing while a menu is open).
            // switchIndex < 0 means no active child. Bypass the active child's own
            // app-cull so a transient menu cull can't drop it.
            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiSwitchNode)) {
                auto* sw = static_cast<NI::SwitchNode*>(av);
                const int idx = sw->switchIndex;
                if (idx >= 0 && (size_t)idx < sw->children.getEndIndex()) {
                    walk(sw->children.at(idx).get(), inCharacter, true);
                }
                return;
            }

            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
                auto* node = static_cast<NI::Node*>(av);
                const auto count = node->children.getEndIndex();

                // FP1c "gravity" tick: the erect mod hangs a NiLookAtController on the candle-
                // flame parent (NiBSAnimationNode) that aims it at an up-∞ target → the flame
                // stays world-vertical. That controller is a scene-graph node controller, only
                // ticked by the arm-scene Update traversal — which FP suppression (armRoot
                // appCulled) skips, so it stays frozen (flame tilted) until an F11 seam cycle
                // lets one real render re-seed it. Drive it ourselves here: tick the look-at
                // (writes node LOCAL rotation), then refresh the node world so the billboard
                // child below reads a vertical parent up. FP-walk-only; idempotent (static
                // target). Runs at the controller-owning node, one recursion level above the
                // NiBillboardNode handled below.
                if (g_walkingFP) {
                    for (NI::TimeController* c = node->controllers.get(); c;
                         c = c->nextController.get()) {
                        if (c->isInstanceOfType(NI::RTTIStaticPtr::NiLookAtController)) {
                            c->update(0.0f);
                            node->update(0.0f, false, false);
                            break;
                        }
                    }
                }

                // FP1c billboard re-face: MW re-orients NiBillboardNode quads (held candle
                // flame, enchant glow) toward the camera during the arm cull/render pass —
                // which FP suppression skips, so the quad's WORLD rotation goes stale
                // (edge-on → invisible even though the alpha part still captures & draws).
                // During the FP walk only, re-face the billboard against the arm camera and
                // re-derive its children's world transforms so visitGeometry (below) reads
                // the corrected orientation.
                //
                // WORLD billboards need the SAME re-face, and NOT because of suppression — it is
                // a walk-ORDER problem that predates it. This walk runs at BeginScene(0); MW's
                // world cull pass, where NiBillboardNode re-faces itself, runs later in scene 0.
                // The host draws from what we capture here, so we were always shipping the
                // PREVIOUS frame's facing — invisible while still, plainly wrong as soon as the
                // camera moves (flames edge-on / not tracking). Proven at suppression level 1,
                // where MW still traverses objRoot and re-faces normally, and they were stale
                // anyway. First person never showed it because FP1c above already re-faces.
                //
                // So: gate on the host owning the world, not on the suppression level. Doing it
                // early is harmless when MW re-faces again later — the computation is the same
                // one, we just need our capture to see the result rather than precede it.
                const bool refaceWorldBillboards =
                    !g_walkingFP && !g_walkingSky && RenderProcess::forgeOwnsFrame();
                if ((g_walkingFP || refaceWorldBillboards) &&
                    node->isInstanceOfType(NI::RTTIStaticPtr::NiBillboardNode)) {
                    NI::Camera* faceCam = g_walkingFP ? MWBridge::get()->getArmCamera()
                                                      : MWBridge::get()->getWorldCamera();
                    if (NI::Camera* armCam = faceCam) {
                        refaceBillboardImpl(static_cast<NI::BillboardNode*>(node), armCam);
                    }
                }

                // If not already flagged, check whether any direct child is a skinned
                // mesh — if so, the whole subtree is a character (NPC/creature) and all
                // non-skinned geometry within it (bone-attached equipment, head, etc.)
                // must be treated as dynamic regardless of per-frame transform delta.
                // The O(children) RTTI scan runs once per node; the verdict is cached
                // (g_charNodeVerdict, cleared at each eviction sweep — see declaration).
                bool isCharNode = inCharacter;
                if (!isCharNode) {
                    const uint32_t nodeKey = reinterpret_cast<uint32_t>(node);
                    auto vit = g_charNodeVerdict.find(nodeKey);
                    if (vit != g_charNodeVerdict.end()) {
                        isCharNode = vit->second;
                    } else {
                        for (size_t i = 0; i < count; ++i) {
                            NI::AVObject* child = node->children.at(i).get();
                            if (!child) continue;
                            if (child->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom)) {
                                if (static_cast<NI::TriBasedGeometry*>(child)->skinInstance.get()) {
                                    isCharNode = true;
                                    break;
                                }
                            }
                        }
                        g_charNodeVerdict.emplace(nodeKey, isCharNode);
                    }
                }
                // Deep capture is for STATIC off-screen shadow casters only (furniture + clutter).
                // A character/NPC subtree — skinned body, bone-attached gear, and its textureless
                // collision — is DYNAMIC: the normal visible/skinned path captures it correctly when
                // it is on screen. Deep-walking it off-screen instead captures skinned parts with no
                // valid bone palette (the NPC hasn't been updated) and un-hides app-culled collision,
                // both of which render white (the reported "white collision on NPCs"). Skip the whole
                // character subtree in the deep pass; ordinary and FP walks never set bypassCullDeep.
                //
                // ⚠ isCharNode ALONE DOES NOT FIND THE CHARACTER. It asks whether a DIRECT child is
                // skinned, which is the right question for "does this node's geometry animate" and
                // the wrong one for "is this a character": a creature wraps its skinned body in a
                // node of its own, so the verdict is false at the reference root and only turns true
                // several levels down — after the walk has already descended everywhere else in the
                // mesh. goblin01.nif's root has NINE children and every one is an NiNode; five of
                // them are `GoblinHead01..05`, morph-target head shapes the artist shipped
                // APP_CULLED, which is exactly the flag bypassCullDeep exists to walk through. MW
                // never draws them. The host drew all five, stacked at the bind-pose head position
                // above the goblin's real (bone-driven) head — the reported "double heads".
                //
                // The flag cannot distinguish "the engine culled this off-screen leaf" (what the
                // deep walk is for) from "the artist shipped this hidden" (6701 shapes across 1956
                // vanilla+mod NIFs — tools/nif-hidden-census.py). So don't try: ask the engine what
                // the reference IS. An NPC or creature is never a static off-screen shadow caster,
                // which is the entire premise of the deep pass, and the normal visible/skinned path
                // already captures it correctly. Non-climbing: the answer only differs at the node
                // that owns the reference, and returning here means we never descend past it.
                if (bypassCullDeep
                    && (isCharNode
                        || referenceLiveKind(node, /*searchParents=*/false) == LiveKind::Mover)) {
                    return;
                }
                // bypassCull is TOP-ONLY (children keep their engine cull state — the FP walk
                // depends on that to select the sheathed/drawn weapon variant), so it is NOT
                // propagated. bypassCullDeep IS propagated: the fixture shadow-capture below needs
                // the WHOLE subtree, because the engine app-culls an off-screen fixture at the LEAF
                // mesh, not just its root (a top-only bypass would descend into an appCulled mesh
                // child and skip it at ~1786). Default false, so ordinary and FP walks are unchanged.
                for (size_t i = 0; i < count; ++i)
                    walk(node->children.at(i), isCharNode, false, bypassCullDeep);
            }
        }

    // ---- Reflection moon support (scene-graph-sourced) -----------------------------
    // The engine records a moon in recordSky only when it draws it for the MAIN camera,
    // so a moon up but outside the main frustum (looking away/down) never reaches the
    // water reflection that way. These helpers materialize the moon billboards straight
    // from the live scene graph, gated by the engine's own appCulled, so the reflection
    // can draw them frustum-independently.

    // Per-moon-shape D3D9 geometry keyed on NiGeometry*. Created once; vertex data is
    // refreshed each call (4 verts — negligible) so phase/fade/orientation updates track.
    // D3DPOOL_MANAGED so the buffers survive device reset without an explicit release.
    struct MoonGeom {
        IDirect3DVertexBuffer9* vb;
        IDirect3DIndexBuffer9*  ib;
        uint32_t vertCount, triCount;
    };
    std::unordered_map<uint32_t, MoonGeom> g_moonGeom;

    // NiAlphaProperty blend-function index (Gamebryo order) -> D3DBLEND.
    D3DBLEND niBlendToD3D(unsigned int ni) {
        switch (ni) {
            case 0:  return D3DBLEND_ONE;
            case 1:  return D3DBLEND_ZERO;
            case 2:  return D3DBLEND_SRCCOLOR;
            case 3:  return D3DBLEND_INVSRCCOLOR;
            case 4:  return D3DBLEND_DESTCOLOR;
            case 5:  return D3DBLEND_INVDESTCOLOR;
            case 6:  return D3DBLEND_SRCALPHA;
            case 7:  return D3DBLEND_INVSRCALPHA;
            case 8:  return D3DBLEND_DESTALPHA;
            case 9:  return D3DBLEND_INVDESTALPHA;
            case 10: return D3DBLEND_SRCALPHASAT;
            default: return D3DBLEND_ONE;
        }
    }

    // (Re)create + refresh the DepthVertex-layout VB/IB for one moon shape. Returns
    // false (shape skipped) on degenerate geometry or allocation failure.
    bool materializeMoonShape(NI::TriBasedGeometry* geom, MGE::GeometryCache::MoonShapeDraw& out) {
        auto* data = static_cast<NI::TriBasedGeometryData*>(geom->getModelData().get());
        if (!data) return false;
        const uint32_t vc  = static_cast<uint32_t>(data->getActiveVertexCount());
        const uint32_t tc  = static_cast<uint32_t>(data->getActiveTriangleCount());
        const auto*    mv  = data->vertex;
        const auto*    tri = data->getTriList();
        if (!vc || !tc || !mv || !tri) return false;

        const uint32_t key = reinterpret_cast<uint32_t>(geom);
        auto& g = g_moonGeom[key];

        if (!g.vb || g.vertCount != vc) {
            if (g.vb) { g.vb->Release(); g.vb = nullptr; }
            if (FAILED(g_device->CreateVertexBuffer(vc * MGE::GeometryCache::kVBStride, 0,
                    MGE::GeometryCache::kVBFVF, D3DPOOL_MANAGED, &g.vb, nullptr)))
                return false;
        }
        if (!g.ib || g.triCount != tc) {
            if (g.ib) { g.ib->Release(); g.ib = nullptr; }
            if (FAILED(g_device->CreateIndexBuffer(tc * 6, 0, D3DFMT_INDEX16,
                    D3DPOOL_MANAGED, &g.ib, nullptr)))
                return false;
        }
        g.vertCount = vc;
        g.triCount  = tc;

        const auto* nrm = data->normal;
        const auto* col = data->color;
        const auto* uv  = data->textureCoords;   // set 0 (moons are single-UV)
        void* vbData = nullptr;
        if (FAILED(g.vb->Lock(0, 0, &vbData, 0))) return false;
        auto* dst = static_cast<DepthVertex*>(vbData);
        for (uint32_t i = 0; i < vc; ++i) {
            dst[i].x = mv[i].x; dst[i].y = mv[i].y; dst[i].z = mv[i].z;
            if (nrm) { dst[i].nx = nrm[i].x; dst[i].ny = nrm[i].y; dst[i].nz = nrm[i].z; }
            else     { dst[i].nx = 0.0f;     dst[i].ny = 0.0f;     dst[i].nz = 1.0f; }
            dst[i].color = col ? *reinterpret_cast<const DWORD*>(&col[i]) : 0xFFFFFFFFu;
            if (uv) { dst[i].u = uv[i].x; dst[i].v = uv[i].y; }
            else    { dst[i].u = 0.0f;    dst[i].v = 0.0f; }
        }
        g.vb->Unlock();

        void* ibData = nullptr;
        if (SUCCEEDED(g.ib->Lock(0, 0, &ibData, 0))) {
            memcpy(ibData, tri, tc * 6);
            g.ib->Unlock();
        }

        out.vb        = g.vb;
        out.ib        = g.ib;
        out.vertCount = vc;
        out.triCount  = tc;
        buildD3DTransform(out.worldTransform, geom);
        return true;
    }

    // Recursively collect up to 2 drawable moon shapes under av, respecting per-node
    // appCulled (a full moon has no dark-side cutout, so its Shadow Node is culled).
    void collectMoonShapes(NI::AVObject* av, MGE::GeometryCache::MoonShapeDraw* out, int& count) {
        if (!av || count >= 2) return;
        if (av->getAppCulled()) return;

        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom)) {
            auto* geom = static_cast<NI::TriBasedGeometry*>(av);
            MGE::GeometryCache::MoonShapeDraw d = {};
            if (!materializeMoonShape(geom, d)) return;

            d.texture   = nullptr;
            d.srcBlend  = D3DBLEND_SRCALPHA;
            d.destBlend = D3DBLEND_INVSRCALPHA;
            auto* ps = reinterpret_cast<NI::PropertyState*>(geom->propertyState);
            if (ps) {
                if (ps->texture) {
                    auto* baseMap = ps->texture->getBaseMap();
                    if (baseMap && baseMap->texture) {
                        auto* tex = baseMap->texture.get();
                        if (tex->isInstanceOfType(NI::RTTIStaticPtr::NiSourceTexture))
                            d.texture = getDX9Texture(tex);
                    }
                }
                if (ps->alpha) {
                    const unsigned short f = ps->alpha->flags;
                    d.srcBlend  = static_cast<unsigned char>(niBlendToD3D(
                        (f & NI::AlphaProperty::SRC_BLEND_MASK)  >> NI::AlphaProperty::SRC_BLEND_POS));
                    d.destBlend = static_cast<unsigned char>(niBlendToD3D(
                        (f & NI::AlphaProperty::DEST_BLEND_MASK) >> NI::AlphaProperty::DEST_BLEND_POS));
                }
            }
            if (!d.texture) return;   // no base map -> nothing to draw
            // The dark-side cutout lives under the moon root's 'Shadow Node'; the lit disc
            // under 'Moon Node'. Discriminate by that parent name — robust, since the disc
            // can share the cutout's alpha-blend mode (blend alone is ambiguous).
            d.isMoonShadow = false;
            if (av->parentNode) {
                const char* pn = av->parentNode->getName();
                if (pn && std::strcmp(pn, "Shadow Node") == 0) d.isMoonShadow = true;
            }
            out[count++] = d;
            return;
        }

        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
            auto* node = static_cast<NI::Node*>(av);
            const auto n = node->children.getEndIndex();
            for (size_t i = 0; i < n && count < 2; ++i)
                collectMoonShapes(node->children.at(i).get(), out, count);
        }
    }

    int buildMoonDrawListImpl(NI::Node* root, MGE::GeometryCache::MoonShapeDraw out[2]) {
        if (!g_device || !root) return 0;
        if (root->getAppCulled()) return 0;   // moon is down / hidden by phase
        int count = 0;
        collectMoonShapes(root, out, count);
        // Draw the dark-side cutout before the disc.
        if (count == 2 && !out[0].isMoonShadow && out[1].isMoonShadow) {
            MGE::GeometryCache::MoonShapeDraw t = out[0]; out[0] = out[1]; out[1] = t;
        }
        return count;
    }

    }

    void init(IDirect3DDevice9* device) {
        // DEVICE RE-CREATION (resolution / display-mode change: MW releases its device and calls
        // CreateDevice again, re-running DistantLand::init). Cached entries hold MW texture
        // pointers owned by the DEAD device; using one is an access violation inside D3DX9 —
        // observed as the depth pre-pass's CEffect::SetTexture on a stale texture after a
        // resolution change with the composite off. The cache must never outlive its device.
        // (S5b: entries also held D3D9 vertex/index buffers of their own, and a skinned vertex
        // declaration was created here. All of that went with the mirror.)
        if (g_device && g_device != device) {
            releaseParked("device re-created");
            purgeAll();
            LOG::logline(">> [gc] device re-created — geometry cache purged (stale D3D9 resources dropped)");
        }
        g_onProxyTextureDestroyed = &onTextureDestroyed;   // the host-mirrors-Morrowind feed
        g_device = device;
    }

    static float g_skyRootAt[3] = {};
    static bool  g_skyRootKnown = false;
    bool skyRootAt(float out[3]) {
        for (int i = 0; i < 3; ++i) { out[i] = g_skyRootAt[i]; }
        return g_skyRootKnown;
    }

    // ---- SK0: sky-takeover diagnostic (scene-graph inspect, NO capture) ----------
    // The sky is a proper NiNode subtree "skyRoot" — a sibling of worldRoot under the
    // World Scene Graph Root (the node that parents the cell roots + the camera root).
    // Reach it by climbing worldObjectRoot to the topmost ancestor and finding the
    // "skyRoot" child by name. SK0 only LOGS the subtree (name / cull / verts / blend /
    // alpha-test / texture) so we can confirm what the real walk would capture before
    // any host draw. No g_cache writes, no side effects. Gated + throttled by the caller.
    static NI::Node* findSkyRoot(void* dataHandler) {
        // The weather controller's OWN pointer first (sgSkyRoot, MWSE offset 0x4C; enginecull uses it
        // too). The name search below assumed skyRoot is a direct child of the World Scene Graph Root,
        // and a mod may re-parent it: tauer's animated-dialogue wraps it in "skyAnimator" at the first
        // dialogue and keeps the wrapper, so the sky walk found nothing from then on — no clouds, no
        // sun (user 2026-11-18, "I can't see the sun ... clouds are also missing").
        if (NI::Node* sky = MGE::WorldControllerView::sgSkyRoot()) {
            if (sky->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) { return sky; }
        }
        NI::AVObject* n = MGE::DataHandlerView::worldObjectRoot(dataHandler);
        if (!n) return nullptr;
        while (n->parentNode) n = n->parentNode;          // climb to World Scene Graph Root
        if (!n->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) return nullptr;
        auto* root = static_cast<NI::Node*>(n);
        const auto count = root->children.getEndIndex();
        for (size_t i = 0; i < count; ++i) {
            NI::AVObject* c = root->children.at(i).get();
            if (!c) continue;
            const char* nm = c->getName();
            if (nm && std::strcmp(nm, "skyRoot") == 0
                   && c->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
                return static_cast<NI::Node*>(c);
            }
        }
        return nullptr;
    }

    static void dumpSkyNode(NI::AVObject* av, int depth) {
        if (!av) return;
        const char* nm     = av->getName();
        const bool  culled = av->getAppCulled();
        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom)) {
            auto* geom = static_cast<NI::TriBasedGeometry*>(av);
            auto* data = geom->getModelData().get();
            const uint32_t vc = data ? static_cast<uint32_t>(data->getActiveVertexCount()) : 0u;
            bool blend = false, atest = false; const char* texName = nullptr;
            int vcolSrc = -1;   // -1 = no VertexColorProperty
            auto* ps = reinterpret_cast<NI::PropertyState*>(geom->propertyState);
            if (ps) {
                if (ps->alpha) {
                    blend = (ps->alpha->flags & NI::AlphaProperty::ALPHA_MASK) != 0;
                    atest = (ps->alpha->flags & NI::AlphaProperty::TEST_ENABLE_MASK) != 0;
                }
                if (ps->texture) {
                    auto* baseMap = ps->texture->getBaseMap();
                    if (baseMap && baseMap->texture) {
                        auto* tex = baseMap->texture.get();
                        if (tex->isInstanceOfType(NI::RTTIStaticPtr::NiSourceTexture))
                            texName = static_cast<NI::SourceTexture*>(tex)->fileName;
                    }
                }
                if (ps->vertexColor) {
                    vcolSrc = static_cast<int>(ps->vertexColor->source);
                }
            }
            // SK4 diag: live vertex-0 colour (D3DCOLOR) — tracks MW's in-place sky vcol
            // rebake (cloud tint / star fade) across successive dumps.
            const uint32_t vcol0 = (data && data->color)
                ? *reinterpret_cast<const uint32_t*>(&data->color[0]) : 0u;
            LOG::logline("[SKY] %*sGEOM '%s' culled=%d verts=%u blend=%d atest=%d vcolsrc=%d vcol0=%08X tex=%s",
                depth * 2, "", nm ? nm : "(null)", culled ? 1 : 0, vc,
                blend ? 1 : 0, atest ? 1 : 0, vcolSrc, vcol0, texName ? texName : "(none)");
            return;
        }
        // [sky-lit] diag: the sky subtree's own NiAmbientLight — the FFP modulation
        // vanilla applies to lit amb+diff-vcol sky shapes (out = vcol · ambient).
        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiAmbientLight)) {
            auto* li = static_cast<NI::Light*>(av);
            LOG::logline("[SKY] %*sLIGHT '%s' culled=%d dimmer=%.3f amb=(%.3f,%.3f,%.3f) diff=(%.3f,%.3f,%.3f)",
                depth * 2, "", nm ? nm : "(null)", culled ? 1 : 0, li->dimmer,
                li->ambient.r, li->ambient.g, li->ambient.b,
                li->diffuse.r, li->diffuse.g, li->diffuse.b);
            return;
        }
        LOG::logline("[SKY] %*sNODE '%s' culled=%d", depth * 2, "", nm ? nm : "(null)", culled ? 1 : 0);
        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
            auto* node = static_cast<NI::Node*>(av);
            const auto count = node->children.getEndIndex();
            for (size_t i = 0; i < count; ++i)
                dumpSkyNode(node->children.at(i).get(), depth + 1);
        }
    }

    // ---- W10: weather / sky-state probe ------------------------------------------
    // THE QUESTION: when the eye submerges, WHAT dims the sky? MW runs one global weather
    // state, and the reported symptom survives F11 — the DX9 baseline dims too — so the dim
    // is an INPUT, not anything the host does with it. Two candidates, and they are derived
    // separately by the engine, which is the only reason logging them together decides
    // anything:
    //   (a) WeatherController::currentSkyColor / currentFogColor — the controller's own state;
    //   (b) the sky meshes' per-vertex colours, which MW rebakes in place every frame and SK4
    //       re-ships to the host on every hash change.
    // If BOTH move, the dim is at the controller and cancelling it there fixes everything
    // downstream. If only (b) moves, MW applies underwaterCol during the vertex bake, below
    // the controller — and the fix is to hold the last above-water vertex colours instead,
    // because the blend is w=0.85 and inverting it would amplify 8-bit vcols by 6.7x.
    //
    // ⚠ Deliberately NOT comparing a value against its own source. That is the mistake that
    // burned two probes in this feature already ([[feedback_interpolated_difference_trap]]);
    // skyZenith is currentSkyColor, so those two agreeing would prove nothing whatsoever.
    //
    // Secondary, and the reason the counters are in here: rain/snow particle counts and the
    // thunder flash are live engine state. If they keep moving while submerged then MW never
    // stopped simulating weather underwater and only the presentation changed — which is what
    // a takeover has to reproduce.
    struct SkyVcolStat { uint32_t verts; uint32_t first; float mean[3]; };

    static SkyVcolStat skyVcolStat(void* triShape) {
        SkyVcolStat s{ 0u, 0u, { -1.0f, -1.0f, -1.0f } };
        if (!triShape) return s;
        auto* av = static_cast<NI::AVObject*>(triShape);
        if (!av->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom)) return s;
        auto* data = static_cast<NI::TriBasedGeometry*>(av)->getModelData().get();
        if (!data || !data->color) return s;
        const uint32_t n = static_cast<uint32_t>(data->getActiveVertexCount());
        if (n == 0) return s;
        // The MEAN, not vertex 0: the atmosphere dome is a vertical gradient, so one vertex
        // measures whichever band it happens to sit in and would move with time of day for
        // reasons unrelated to water. vcol0 is kept alongside only so this lines up with the
        // existing SK4 diag above.
        const auto* p = reinterpret_cast<const uint8_t*>(data->color);   // PackedColor (b,g,r,a)
        double acc[3] = {};
        for (uint32_t i = 0; i < n; ++i) {
            acc[0] += p[4 * i + 2];
            acc[1] += p[4 * i + 1];
            acc[2] += p[4 * i + 0];
        }
        s.verts = n;
        s.first = *reinterpret_cast<const uint32_t*>(data->color);
        for (int c = 0; c < 3; ++c) { s.mean[c] = float(acc[c] / (255.0 * n)); }
        return s;
    }

    // The THIRD candidate, and the one that would be missed by looking only at colours: the sky
    // subtree carries its own NiAmbientLight, and vanilla's fixed function modulates the lit
    // vcol sky shapes by it (out = vcol · ambient). If MW dims THAT underwater, the vertex
    // colours never move and the rendered sky still darkens — a case the two colour lanes above
    // would both call "unchanged". Returns the first one found; the sky has exactly one.
    static NI::Light* findSkyLight(NI::AVObject* av) {
        if (!av) return nullptr;
        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiAmbientLight)) {
            return static_cast<NI::Light*>(av);
        }
        if (!av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) return nullptr;
        auto* node = static_cast<NI::Node*>(av);
        const auto count = node->children.getEndIndex();
        for (size_t i = 0; i < count; ++i) {
            if (NI::Light* l = findSkyLight(node->children.at(i).get())) return l;
        }
        return nullptr;
    }

    static void logWeatherProbe(uint64_t frame, void* dataHandler) {
        MWBridge* mwb = MWBridge::get();
        if (!mwb || !mwb->IsLoaded()) return;

        // MGE's OWN predicate — the same one that swaps the fog range (distantland.cpp) and
        // sets waterParams[7], so the log says exactly what the renderer believes.
        const bool under = mwb->CellHasWater() && mwb->IsUnderwater(DistantLand::eyePos.z);

        static bool     s_wasUnder  = false;
        static uint64_t s_lastFrame = 0;
        static int      s_lastWthr  = -2;
        const bool edge = (under != s_wasUnder);
        if (!edge && (frame - s_lastFrame) < 20) return;   // ~8 Hz at 165 fps, plus every crossing
        s_wasUnder  = under;
        s_lastFrame = frame;

        MWBridge::WeatherState w;
        if (!mwb->getWeatherState(w)) {
            LOG::logline("[wthr] %s under=%d  no live weather (no sky in this cell)",
                         edge ? "EDGE" : "    ", under ? 1 : 0);
            s_lastWthr = -2;
            return;
        }
        const SkyVcolStat atm = skyVcolStat(w.triAtmosphere);
        const SkyVcolStat cld = skyVcolStat(w.triCloudsCurrent);
        NI::Light* skyLit = findSkyLight(findSkyRoot(dataHandler));

        LOG::logline("[wthr] %s under=%d w=%d->%d t=%.2f | sky=(%.3f %.3f %.3f) fog=(%.3f %.3f %.3f)"
                     " | atm n=%u vcol0=%08X mean=(%.3f %.3f %.3f) | cld mean=(%.3f %.3f %.3f)"
                     " | skyAmb=(%.3f %.3f %.3f) dim=%.2f"
                     " | rain=%d snow=%d flash=%.3f uwSnd=%d glare=%.2f occl=%d",
                     edge ? "EDGE" : "    ", under ? 1 : 0,
                     w.curWeather, w.nextWeather, w.transition,
                     w.skyCol.r, w.skyCol.g, w.skyCol.b,
                     w.fogCol.r, w.fogCol.g, w.fogCol.b,
                     atm.verts, atm.first, atm.mean[0], atm.mean[1], atm.mean[2],
                     cld.mean[0], cld.mean[1], cld.mean[2],
                     skyLit ? skyLit->ambient.r : -1.0f,
                     skyLit ? skyLit->ambient.g : -1.0f,
                     skyLit ? skyLit->ambient.b : -1.0f,
                     skyLit ? skyLit->dimmer : -1.0f,
                     w.rainParticles, w.snowParticles, w.thunderFlash,
                     w.uwSoundState ? 1 : 0, w.sunglareVis, w.sunOccluded ? 1 : 0);

        // The slow-moving half: constant across a dive, so it only prints when it can have
        // changed. This is also the input set a GENERATED sky would consume — sun angle plus
        // cloud coverage, with every authored colour demoted to an optional tint.
        if (edge || w.curWeather != s_lastWthr) {
            s_lastWthr = w.curWeather;
            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
            mwb->GetSunDir(sx, sy, sz);
            LOG::logline("[wthr]      inputs: sun=(%.3f %.3f %.3f) clouds=%.2f%% spd=%.2f tex='%s'"
                         " | landFog day=%.2f night=%.2f wind=%.2f"
                         " | uwCol=(%.3f %.3f %.3f) uwWeight=%.2f uwFog=[%.1f %.1f %.1f %.1f %.1f]",
                         sx, sy, sz, w.cloudsMaxPercent, w.cloudsSpeed,
                         w.cloudTexture ? w.cloudTexture : "(none)",
                         w.landFogDay, w.landFogNight, w.windSpeed,
                         w.uwCol.r, w.uwCol.g, w.uwCol.b, w.uwWeight,
                         w.uwFog[0], w.uwFog[1], w.uwFog[2], w.uwFog[3], w.uwFog[4]);
        }
    }

    // R0 — MW's ripple pool, logged as `[ripl]`. See MWBridge::getRippleState.
    //
    // THE QUESTION THIS ANSWERS, and it is one that cannot be answered by reading code we are
    // allowed to read: does MW spawn ripples for NPCs and creatures, or only for the player?
    // createRipple's callers are inside the engine, so the only honest way to find out is to watch
    // the pool and ask where the entries ARE. A ripple 800 units away while the player stands still
    // was not made by the player. `far=` counts exactly those, so one swim past a slaughterfish
    // settles it — no disassembly involved (Prime Directive 6).
    //
    // The distance reference is the EYE, not the player reference. In first person they are the
    // same point, and in third person the offset is ~150 units, which is well inside the `far`
    // threshold. It also happens to be the reference a ripple SIM would use, since the field has to
    // be anchored on the camera.
    static void logRippleProbe(uint64_t frame) {
        MWBridge* mwb = MWBridge::get();
        if (!mwb || !mwb->IsLoaded()) return;

        static uint64_t s_lastFrame = 0;
        static bool     s_loggedCfg = false;
        static int      s_lastCount = -1;

        MWBridge::RippleState st;
        MWBridge::RippleSource src[128];
        if (!mwb->getRippleState(st, src, 128)) return;

        if (!s_loggedCfg && st.poolSize > 0) {
            s_loggedCfg = true;
            LOG::logline("[ripl] pool=%d life=%.2fs scale=%.2f..%.2f alphas=(%.2f %.2f %.2f)"
                         " rot=%.2f tex='%s' node=%p",
                         st.poolSize, st.lifetime, st.scaleBegin, st.scaleEnd,
                         st.alphas[0], st.alphas[1], st.alphas[2], st.rotSpeed,
                         st.rippleTexture ? st.rippleTexture : "(none)", st.rippleNode);
        }

        // Print on the same ~8 Hz cadence as [wthr], but ALSO on the 0 -> nonzero edge so the
        // first ripple of a splash is never the one that gets skipped.
        const bool edge = (st.activeInPool > 0) != (s_lastCount > 0);
        if (!edge && (frame - s_lastFrame) < 20) return;
        s_lastFrame = frame;
        s_lastCount = st.activeInPool;
        if (st.activeInPool == 0 && !edge) return;

        const float ex = DistantLand::eyePos.x, ey = DistantLand::eyePos.y;
        int   farCount = 0;
        float dMax = 0.0f;
        for (int i = 0; i < st.count; ++i) {
            const float dx = src[i].x - ex, dy = src[i].y - ey;
            const float d = std::sqrt(dx * dx + dy * dy);
            if (d > dMax) dMax = d;
            if (d > 300.0f) farCount++;
        }
        const float px = mwb->PlayerPositionX(), py = mwb->PlayerPositionY();
        int nearPC = 0;
        for (int i = 0; i < st.count; ++i) {
            const float dx = src[i].x - px, dy = src[i].y - py;
            if (dx * dx + dy * dy < 200.0f * 200.0f) nearPC++;
        }
        LOG::logline("[ripl] active=%d read=%d far=%d nearPC=%d dMax=%.0f  eye=(%.0f %.0f) pc=(%.0f %.0f)",
                     st.activeInPool, st.count, farCount, nearPC, dMax, ex, ey, px, py);
        // The first few in full: the sim needs to know what an impulse actually looks like
        // (how fast scale grows against age), and a summary cannot show that.
        const int show = (st.count < 6) ? st.count : 6;
        for (int i = 0; i < show; ++i) {
            const float dx = src[i].x - ex, dy = src[i].y - ey;
            LOG::logline("[ripl]   #%d slot=%d at=(%.0f %.0f) d=%.0f age=%.2f scale=%.2f",
                         i, src[i].slot, src[i].x, src[i].y, std::sqrt(dx * dx + dy * dy),
                         src[i].age, src[i].scale);
        }
    }

    static double gcNowMs();   // defined below; the birth probe needs a real clock, not a frame count

    // ---- R2 wake probe: BIRTH events -------------------------------------------------------
    // THE QUESTION IS THE CADENCE, not the count. A wake is the superposition of ring wavefronts
    // from a CONTINUOUS train of impulses along the track; a sparse train is a row of separate
    // rings. OpenMW hit exactly this and left the finding in a comment
    // (ripplesimulation.cpp:170): its GPU sim emits EVERY FRAME, while its legacy decal path —
    // the one reproducing vanilla — emits once per 1.5 s or per 10 units moved, and mixing them
    // up gives "many smaller ripples around actor instead of a smooth wake". Whether MW's own
    // cadence can carry a wake is therefore the ONE measurement that decides the R2 design, and
    // a periodic snapshot cannot make it: it samples the population, not the spawn rate.
    //
    // So this logs BIRTHS. A birth is a pool slot going inactive->active, or its age running
    // BACKWARDS (MW recycles a live slot straight into a new ripple, which a snapshot reads as
    // the same ripple mysteriously getting younger).
    //
    // Attribution WITHOUT identity: the pool records no owner, so each birth is paired with the
    // most recent earlier birth within kSameActor units and reported as (dt, ds) against it.
    // Consecutive impulses from one swimmer are metres apart while two actors are typically much
    // further, so proximity recovers the per-actor track well enough to read a cadence off it.
    // Ambiguity here is visible in the log rather than hidden: an unpaired birth prints dt=- .
    static void logRippleBirths(double nowMs) {
        MWBridge* mwb = MWBridge::get();
        if (!mwb || !mwb->IsLoaded()) return;

        MWBridge::RippleState st;
        MWBridge::RippleSource src[128];
        if (!mwb->getRippleState(st, src, 128)) return;

        constexpr int   kMaxSlots   = 256;
        constexpr float kSameActor  = 150.0f;   // units; pairs a birth with its own track
        constexpr int   kTrackDepth = 16;       // recent births kept for pairing

        static bool   s_act[kMaxSlots] = {};
        static float  s_age[kMaxSlots] = {};
        static bool   s_seen[kMaxSlots];
        static struct { float x, y; double t; } s_recent[kTrackDepth] = {};
        static int    s_recentN = 0;
        static int    s_births  = 0;
        static double s_windowStart = 0.0;

        for (int i = 0; i < kMaxSlots; ++i) s_seen[i] = false;

        for (int i = 0; i < st.count; ++i) {
            const int slot = src[i].slot;
            if (slot < 0 || slot >= kMaxSlots) continue;
            s_seen[slot] = true;
            // 0.02 of normalised age is well under one frame of a 3 s life (~0.011 at 60 Hz),
            // so this cannot fire on ordinary ageing, only on a genuine reset.
            const bool born = !s_act[slot] || (src[i].age + 0.02f < s_age[slot]);
            s_act[slot] = true;
            s_age[slot] = src[i].age;
            if (!born) continue;

            ++s_births;
            int   best = -1;
            float bestD2 = kSameActor * kSameActor;
            for (int k = 0; k < s_recentN; ++k) {
                const float dx = src[i].x - s_recent[k].x, dy = src[i].y - s_recent[k].y;
                const float d2 = dx * dx + dy * dy;
                if (d2 < bestD2) { bestD2 = d2; best = k; }
            }
            const float pcx = mwb->PlayerPositionX(), pcy = mwb->PlayerPositionY();
            const float pdx = src[i].x - pcx, pdy = src[i].y - pcy;
            const float dPC = std::sqrt(pdx * pdx + pdy * pdy);
            if (best >= 0) {
                LOG::logline("[ripl+] slot=%2d at=(%.0f %.0f) dPC=%.0f  dt=%.3fs ds=%.1f v=%.0f",
                             slot, src[i].x, src[i].y, dPC,
                             (nowMs - s_recent[best].t) * 0.001,
                             std::sqrt(bestD2),
                             (nowMs > s_recent[best].t)
                                 ? std::sqrt(bestD2) / (float)((nowMs - s_recent[best].t) * 0.001) : 0.0f);
            } else {
                LOG::logline("[ripl+] slot=%2d at=(%.0f %.0f) dPC=%.0f  dt=-      ds=-    (new track)",
                             slot, src[i].x, src[i].y, dPC);
            }
            // Ring buffer of recent births, newest first — pairing wants the LATEST match.
            for (int k = (s_recentN < kTrackDepth ? s_recentN : kTrackDepth - 1); k > 0; --k) {
                s_recent[k] = s_recent[k - 1];
            }
            s_recent[0].x = src[i].x; s_recent[0].y = src[i].y; s_recent[0].t = nowMs;
            if (s_recentN < kTrackDepth) ++s_recentN;
        }
        for (int i = 0; i < kMaxSlots; ++i) { if (!s_seen[i]) s_act[i] = false; }

        if (s_windowStart <= 0.0) s_windowStart = nowMs;
        if (nowMs - s_windowStart >= 2000.0) {
            const double secs = (nowMs - s_windowStart) * 0.001;
            // The FULL state, not just the count. A whole session of "pool 0/75" says only that
            // nothing spawned; it cannot distinguish "no actor was in water" from "the engine has
            // stopped generating ripples because we took the water away from it" — and the second
            // is a live suspicion, since this session app-culls rippleNode whenever the host owns
            // the frame. Every field that could gate creation is printed here so ONE run decides:
            //   waterShown / psEnab  MW's own view of whether it is drawing water at all
            //   nodeCulled           OUR suppression, observed rather than assumed
            //   forgeOwns            the gate that drives it (F11 flips this — the A/B)
            //   pcZ vs waterZ        whether the player is ACTUALLY in water this run
            const bool culled = st.rippleNode
                              && static_cast<NI::AVObject*>(st.rippleNode)->getAppCulled();
            // THE DECISIVE COUNT. Everything above is an offset we believe; this is the scene
            // graph answering directly. MW parents each ripple decal under rippleNode, so if the
            // engine is making ripples at all this is non-zero — no layout assumption involved.
            //   kids > 0, active == 0  -> our Ripple struct read is wrong
            //   kids == 0              -> nothing is being parented here, and the splashes that
            //                             are visibly on screen belong to some OTHER system
            int kids = 0, kidsLive = 0;
            if (st.rippleNode) {
                auto* rn = static_cast<NI::AVObject*>(st.rippleNode);
                if (rn->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
                    auto* node = static_cast<NI::Node*>(rn);
                    const auto cnt = node->children.getEndIndex();
                    for (size_t k = 0; k < cnt; ++k) {
                        NI::AVObject* c = node->children.at(k).get();
                        if (!c) continue;
                        ++kids;
                        if (!c->getAppCulled()) ++kidsLive;
                    }
                }
            }
            const float pz = mwb->PlayerPositionZ();
            const float wz = mwb->CellHasWater() ? mwb->WaterLevel() : -99999.0f;
            // live= is the independent scene-graph count and MUST now equal active=. They are
            // derived the same way on purpose for this run: if they ever disagree, the pool and
            // rippleNode's child list have diverged and the pool is no longer the whole story.
            LOG::logline("[ripl=] %.1f births/s over %.1fs  active=%d/%d shapes=%d live=%d legacy=%d"
                         "  nodeCulled=%d forgeOwns=%d  pcZ=%.0f waterZ=%.0f %s%s",
                         s_births / secs, secs, st.activeInPool, st.poolSize, st.poolShapes,
                         kidsLive, st.legacyIsActive,
                         culled ? 1 : 0, RenderProcess::forgeOwnsFrame() ? 1 : 0,
                         pz, wz, (wz > -99998.0f && pz < wz) ? "PC-IN-WATER " : "",
                         (kids != st.poolShapes) ? " << KIDS != SHAPES" : "");
            s_births = 0;
            s_windowStart = nowMs;
        }
    }

    // QPC millisecond clock for the [gc] heartbeat (same pattern as renderprocess's nowMs).
    static double gcNowMs() {
        static LARGE_INTEGER freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
        LARGE_INTEGER c; QueryPerformanceCounter(&c);
        return 1000.0 * (double)c.QuadPart / (double)freq.QuadPart;
    }

    // Raw-offset walk over the active mobile actors: fn(animData, headGeometry) for
    // every actor that has a head. MGE only pulls SharedSE, so the TES3 structs are
    // read by raw x86 offset, all validated against the MWSE headers:
    //   WorldController*        @ 0x7C67DC          (TES3WorldController.cpp:565)
    //   ->mobManager            +0x5C               (TES3WorldController.h:326)
    //   ->processManager        +0x24               (TES3MobManager.h:82)
    //   plannerCount / planners +0x58 / +0x5C[500]  (TES3MobManager.h:19-20)
    //   AIPlanner->mobileActor  +0x4                (TES3AIData.h:9)
    //   MobileActor vtbl getAnimationAttachment @ byte 0xCC (TES3MobileObject.h:167)
    //   AnimationData: headGeometry 0x2E8, headMorphTiming 0x2F4
    //   (TES3AnimationData.h:43-50)
    // MW FILLS THE LIST ANEW ONLY WHEN IT SIMULATES. A game paused in the first frame after a load (a message box, our "press a key")
    // still lists the actors of the save before, freed: a crash (12-23), and so does the first picture after the pause. So after a loading
    // bar: not before the simulation's own clock (it stands still in menus) has moved twice.
    static bool g_actorListStale = false;
    template <typename Fn>
    static void forEachActorHead(Fn&& fn) {
        if (g_actorListStale) {
            static float s_clock = 0.0f;
            static int s_moves = 0;
            auto* mwBridge = MWBridge::get();
            const float clock = mwBridge->simulationTime();
            if (mwBridge->isLoadingBar() || mwBridge->IsMenu()) { s_moves = 0; }
            else if (clock != s_clock) { ++s_moves; }
            s_clock = clock;
            if (s_moves < 2) { return; }
            s_moves = 0;
            g_actorListStale = false;
        }
        const char* wc = *(const char* const*)0x7C67DC;
        if (!wc) return;
        const char* mobMgr = *(const char* const*)(wc + 0x5C);
        if (!mobMgr) return;
        const char* procMgr = *(const char* const*)(mobMgr + 0x24);
        if (!procMgr) return;
        const uint32_t plannerCount = *(const uint32_t*)(procMgr + 0x58);
        const char* const* planners = (const char* const*)(procMgr + 0x5C);
        const uint32_t n = plannerCount > 500u ? 500u : plannerCount;
        for (uint32_t i = 0; i < n; ++i) {
            const char* planner = planners[i];
            if (!planner) continue;
            const char* actor = *(const char* const*)(planner + 0x4);
            if (!actor) continue;
            using GetAnim = const char* (__thiscall*)(const void*);
            const void* const* vtbl = *(const void* const* const*)actor;
            const char* anim = ((GetAnim)vtbl[0xCC / 4])(actor);
            if (!anim) continue;
            auto* head = *(NI::Geometry* const*)(anim + 0x2E8);
            if (!head) continue;
            fn(anim, head);
        }
    }

    // Forge lip/blink fix: MW applies the head morph (talk mouth-flap + blink) to
    // data->vertex only from ITS OWN display of the head — which the msoc owned-display
    // skip suppresses under Forge takeover, freezing every face at rest pose while the
    // per-actor clocks keep advancing. AnimationData::headMorphTiming is already mapped
    // into the morpher's talk/blink key windows, so drive the apply ourselves each
    // frame: update(timing) evaluates the morph weights at that time, onPreDisplay()
    // writes the blended verts. Both calls are required — update alone never touches
    // verts. The clock MUST be headMorphTiming, not the global sim timestamp (~3.7M),
    // which evaluates outside the key range and zeroes the weights.
    // Runs before the walks/ensureLive so the same frame's capture sees moved verts.
    //
    // ⚠ EVALUATE ONLY WHEN MW's TIMING MOVED. A dialogue mod (Animated Dialogue) holds MW's clock and
    // drives the same morpher itself — target:update{controllers, time = its own lip/blink phase} —
    // relying on MW's display to write the verts. Re-evaluating at MW's frozen headMorphTiming here
    // overwrote those weights every frame, so the lips moved in MW and not in the host (in-game,
    // 2026-10-03). When the timing has not moved, the controller already holds the right weights —
    // our own from the last time it did, or whoever drove it since — so only APPLY them. Same
    // weights, same verts in play and behind an ordinary menu; a mod's weights reach the mesh.
    static void driveHeadMorphs() {
        static std::unordered_map<const void*, float> s_lastTiming;   // head -> timing last evaluated at
        if (s_lastTiming.size() > 4096) { s_lastTiming.clear(); }    // heads come and go; re-evaluates once
        forEachActorHead([](const char* anim, NI::Geometry* head) {
            const float timing = *(const float*)(anim + 0x2F4);
            auto it = s_lastTiming.find(head);
            const bool evaluate = (it == s_lastTiming.end()) || (it->second != timing);
            if (evaluate) { s_lastTiming[head] = timing; }
            for (NI::TimeController* c = head->controllers; c; c = c->nextController) {
                if (!c->isOfType(NI::RTTIStaticPtr::NiGeomMorpherController)) continue;
                if (evaluate) { c->vTable.asController->update(c, timing); }
                c->vTable.asController->onPreDisplay(c);
            }
        });
    }

    static NI::AVObject* findNodeNamed(NI::AVObject* av, const char* name, int depth = 0);

    // The full per-frame refresh walk (objects + pick + landscape) over this frame's
    // stored roots. On live-draw-build frames this is skipped in onFrameReady and only
    // runs on demand (ensureFullWalk) when a frame has no classify result to drive
    // ensureLive. Accumulates its own [gc] phase timings; stamps g_walkRanFrame.
    static void runRefreshWalks() {
        const double t0 = gcNowMs();
        {
            MGE_ZoneScopedN("GeomCache:walkObjects");
            walk(g_objRoot);
        }
        const double tObj = gcNowMs();
        {
            MGE_ZoneScopedN("GeomCache:walkPickObjects");
            g_walkingPick = true;
            walk(g_pickRoot);
            g_walkingPick = false;
        }
        const double tPick = gcNowMs();
        {
            MGE_ZoneScopedN("GeomCache:walkLandscape");
            g_walkingLandscape = true;
            walk(g_landRoot);
            g_walkingLandscape = false;
        }
        g_gcAccum.obj  += tObj - t0;
        g_gcAccum.pick += tPick - tObj;
        g_gcAccum.land += gcNowMs() - tPick;
        g_walkRanFrame = g_frame;
    }

    // The crossing window's walk (armCrossingWalk): only the loaded cells OUTSIDE the old centre's
    // 3x3. The rest of the grid was resident before the crossing and nothing about it changed, so
    // re-walking it every window frame was pure traversal (~2 ms a frame, ~5 on the first).
    //
    // A cell root is walked exactly as the full walk reaches it — same gate, pick roots tagged — but
    // the full walk passes through the WORLD root first, and world suppression (MW-ONLY-UI) app-culls
    // that root. So a culled world root stops its cells here too. If a new cell's root does not hang
    // directly off its world root, this frame cannot claim to cover what the full walk would reach,
    // so it takes the full walk instead (counted in the receipt).
    //
    // MGE_WALK_RESUME=0: every window frame takes the full walk, as before the resumable walk.
    static bool walkResumeOn() {
        if (g_walkResume < 0) {
            char e[16];
            g_walkResume = 1;
            if (GetEnvironmentVariableA("MGE_WALK_RESUME", e, sizeof(e)) > 0) {
                g_walkResume = std::strtoul(e, nullptr, 10) != 0 ? 1 : 0;
            }
            LOG::logline(">> [postload-walk] resumable window walk %s (MGE_WALK_RESUME=0 = full walk "
                         "every window frame)", g_walkResume ? "ON" : "OFF");
        }
        return g_walkResume != 0;
    }

    // A world root's children as window units, after the checks walk() applies to the ROOT itself
    // before it descends: app-cull (bypassed by the deep walk) and the active-cell gate. The world
    // roots carry no reference, no collision or shadow name and no skinned child, so walk()'s other
    // root-level branches cannot fire on them.
    static void appendRootChildren(NI::Node* root, uint8_t kind, bool deep) {
        if (!root) return;
        if (root->getAppCulled() && !deep) return;
        if (g_gateThisFrame) {
            const float dx = root->worldBoundOrigin.x - g_gateEye[0];
            const float dy = root->worldBoundOrigin.y - g_gateEye[1];
            const float reach = g_gateRadius + root->worldBoundRadius;
            if (dx * dx + dy * dy > reach * reach) {   // horizontal, as walk()'s gate
                ++g_gateSkipsThisFrame;
                return;
            }
        }
        const auto count = root->children.getEndIndex();
        for (size_t i = 0; i < count; ++i) {
            if (NI::AVObject* c = root->children.at(i).get()) g_winUnits.push_back({ c, kind });
        }
    }

    // The resumable window walk over g_winUnits: start at the cursor, skip finished roots, stop when
    // the budget is spent. Returns true only for a COMPLETE walk (every unit walked this frame, no
    // stop), the one case that may stamp g_walkRanFrame.
    //
    // A cell root freed and re-allocated at the same address inside one window would read as done;
    // the cost is that cell's off-screen shapes arriving through ensureLive on sight, as in steady
    // play, instead of through the window.
    static bool walkWindowUnits(bool deep) {
        const size_t n = g_winUnits.size();
        size_t start = 0;
        if (g_winCursor) {
            for (size_t i = 0; i < n; ++i) {
                if (g_winUnits[i].root == g_winCursor) { start = i; break; }
            }
            g_winCursor = nullptr;
        }
        bool skipped = false;
        g_winStopped = false;
        g_winStopAtBudget = true;
        const uint32_t visitStart = g_visitedThisFrame;
        bool walkedAny = false;
        for (size_t k = 0; k < n; ++k) {
            const WinUnit& u = g_winUnits[(start + k) % n];
            if (g_winDone.count(u.root)) { skipped = true; continue; }
            // Visit budget, checked only BETWEEN roots so a root larger than the budget still
            // finishes. A restored exterior captures ~nothing, so the capture budget never stops it,
            // and its first frame would refresh all ~12k cached shapes at once (8-9 ms on main).
            if (walkedAny && g_visitedThisFrame - visitStart >= kWindowVisitBudget) {
                g_winStopped = true;
                ++g_windowCaptureDeferred;   // holds the window open, like a capture deferral
                g_winCursor = u.root;
                break;
            }
            walkedAny = true;
            g_walkingPick = (u.kind == 1);
            g_walkingLandscape = (u.kind == 2);
            walk(u.root, false, false, deep);
            g_walkingPick = false;
            g_walkingLandscape = false;
            ++g_winUnitsWalked;
            if (g_winStopped) { g_winCursor = u.root; break; }
            g_winDone.insert(u.root);
        }
        // A trailing frame with no new root re-walks ONE finished root, round-robin. MW attaches some
        // shapes to a cell root after the window has already finished it (the old window re-walked
        // every root every frame and caught them; without this the reload + 360 harness settled ~10
        // entries short). One root is ~1/30 of the grid, and the 30 trailing frames cover every root
        // about once.
        if (!walkedAny && !g_winStopped && n) {
            const WinUnit& u = g_winUnits[g_winRecheck++ % n];
            g_walkingPick = (u.kind == 1);
            g_walkingLandscape = (u.kind == 2);
            walk(u.root, false, false, deep);
            g_walkingPick = false;
            g_walkingLandscape = false;
            ++g_winUnitsWalked;
            if (g_winStopped) --g_winRecheck;   // a capture burst: the same root again next frame
        }
        g_winStopAtBudget = false;
        if (g_winStopped) g_winDeferFrame = g_frame;
        return !g_winStopped && !skipped;
    }

    // Deliberately does NOT stamp g_walkRanFrame: it says nothing about the old cells, so the
    // eviction sweep must not read it as the authoritative "unvisited == gone" walk.
    static void walkCrossingCells(void* dh) {
        NI::Node* newStatic[DataHandlerView::EXT_CELL_DATA_COUNT] = {};
        NI::Node* newPick[DataHandlerView::EXT_CELL_DATA_COUNT] = {};
        NI::Node* allRoots[2 * DataHandlerView::EXT_CELL_DATA_COUNT] = {};
        uint32_t n = 0, nAll = 0;
        bool direct = true;
        for (size_t i = 0; i < DataHandlerView::EXT_CELL_DATA_COUNT; ++i) {
            void* ecd = DataHandlerView::exteriorCellData(dh, i);
            if (!DataHandlerView::exteriorCellLoaded(ecd)) continue;
            void* cell = DataHandlerView::exteriorCellRecord(ecd);
            if (!cell) continue;
            NI::Node* s = DataHandlerView::cellStaticObjectsRoot(cell);
            NI::Node* p = DataHandlerView::cellPickObjectsRoot(cell);
            allRoots[nAll++] = s;
            allRoots[nAll++] = p;
            const int dx = DataHandlerView::cellExteriorGridX(cell) - g_scopeOldGX;
            const int dy = DataHandlerView::cellExteriorGridY(cell) - g_scopeOldGY;
            if (dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1) continue;   // resident before the crossing
            if ((s && s->parentNode != g_objRoot) || (p && p->parentNode != g_pickRoot)) direct = false;
            newStatic[n] = s;
            newPick[n] = p;
            ++n;
        }
        // Evidence for the scope (receipt, first window frame): world-root children that are no 3x3
        // cell's root. Nonzero means something else hangs there too (ring cells, loose objects) that
        // the full walk visited and this one does not.
        if (g_postLoadFramesUsed == 0) {
            uint32_t extra = 0;
            for (NI::Node* world : { g_objRoot, g_pickRoot }) {
                if (!world) continue;
                const auto count = world->children.getEndIndex();
                for (size_t c = 0; c < count; ++c) {
                    NI::AVObject* child = world->children.at(c).get();
                    if (!child) continue;
                    bool isCell = false;
                    for (uint32_t k = 0; k < nAll && !isCell; ++k) isCell = (allRoots[k] == child);
                    if (!isCell) ++extra;
                }
            }
            g_scopedRootExtra = extra;
        }
        g_scopedCellsLast = n;
        if (!direct) {
            ++g_scopedFullFallback;
            ensureFullWalk();
            return;
        }
        const double t0 = gcNowMs();
        const bool objCulled = g_objRoot->getAppCulled();
        const bool pickCulled = !g_pickRoot || g_pickRoot->getAppCulled();
        if (walkResumeOn()) {
            // Same cells, as resumable units (see walkWindowUnits). The landscape root's children
            // join as units too: they finish on the first frame and cost nothing after.
            g_winUnits.clear();
            for (uint32_t k = 0; k < n; ++k) {
                if (!objCulled && newStatic[k]) g_winUnits.push_back({ newStatic[k], 0 });
                if (!pickCulled && newPick[k])  g_winUnits.push_back({ newPick[k], 1 });
            }
            appendRootChildren(g_landRoot, 2, /*deep=*/false);
            walkWindowUnits(/*deep=*/false);
            g_gcAccum.obj += gcNowMs() - t0;
            return;
        }
        for (uint32_t k = 0; k < n; ++k) {
            if (!objCulled) walk(newStatic[k]);
            if (!pickCulled) {
                g_walkingPick = true;
                walk(newPick[k]);
                g_walkingPick = false;
            }
        }
        const double tObj = gcNowMs();
        // The landscape root in full: it is cheap (~0.1 ms) and its per-cell layout is not needed.
        g_walkingLandscape = true;
        walk(g_landRoot);
        g_walkingLandscape = false;
        g_gcAccum.obj  += tObj - t0;
        g_gcAccum.land += gcNowMs() - tObj;
    }

    // Enchanted-item glow: recursive stamp over a live subtree the enchant effect is attached to.
    // Twin of stampSuppressed — same "touch only entries that already exist, deref nothing but the
    // child arrays" contract — writing enchantGlow instead of suppressedFrame, and recording each
    // key so next frame's pass can clear it again.
    static uint32_t stampEnchantGlow(NI::AVObject* av, const float tint[3]) {
        if (!av) return 0;
        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom)) {
            const uint32_t key = reinterpret_cast<uint32_t>(av);
            auto it = g_cache.find(key);
            if (it == g_cache.end()) return 0;
            it->second.enchantGlow = true;
            it->second.enchantTint[0] = tint[0];
            it->second.enchantTint[1] = tint[1];
            it->second.enchantTint[2] = tint[2];
            g_glowKeys.insert(key);

            // (The gloss/material tint probe that lived here is gone: it answered its question and
            // the answer is recorded in enchantcolor.h — the colour is NOT on the shape. Every one
            // of 25 enchanted shapes reported dif=(1,1,1), emis=(0,0,0), an empty GLOSS slot and the
            // ARTIST's own ambient, which is what sent the search to device state and then to the
            // TES3 enchantment.)
            return 1;
        }
        uint32_t n = 0;
        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
            auto* node = static_cast<NI::Node*>(av);
            const auto count = node->children.getEndIndex();
            for (size_t i = 0; i < count; ++i) {
                n += stampEnchantGlow(node->children.at(i).get(), tint);
            }
        }
        return n;
    }

    // Rebuild the enchant-glow stamps for this frame from MW's own state, and pick up the caustic
    // frame the engine has advanced to. Called once per frame from onFrameReady.
    //
    // Top-down from the ONE effect, not bottom-up from each shape, because the question "does the
    // glow reach me?" has no capture-time answer: equipping, dropping or picking up an item changes
    // it, and none of those touch NiGeometryData, so the revisionID gate that re-extracts materials
    // would never fire. (That is the capture-once trap that froze the dwemer crystal's alpha fade —
    // see CachedGeometry::matAnimated.) Driven from the effect it costs literally nothing on the
    // entries that do not glow: they are never visited.
    //
    // affectedNodes is the effect's back-pointer list, and the engine registers EVERY node in each
    // affected subtree, not just the attachment point. Descending from all of them would re-walk
    // the same geometry once per level of nesting, so only the FOREST ROOTS descend: a node whose
    // own parent is also in the list is already covered by that parent's descent.
    static void refreshEnchantGlow() {
        for (uint32_t key : g_glowKeys) {
            auto it = g_cache.find(key);
            if (it != g_cache.end()) it->second.enchantGlow = false;
        }
        g_glowKeys.clear();
        g_enchantGlowTex = nullptr;

        NI::TextureEffect* fx = MGE::WorldControllerView::enchantedItemEffect();
        if (!fx || !fx->enabled) return;
        if (auto* src = fx->sourceTexture.get()) {
            g_enchantGlowTex = src->fileName;
            registerTextureName(src);   // so an engine-drawn glow DIP can still name its texture
        }

        // Collect the whole caustic book ONCE per book allocation. The effect only ever exposes the
        // frame it is showing this instant, so a client that resolves from sourceTexture alone
        // first-sights all 32 frames one at a time as the animation advances — each one a fresh
        // bindless slot with its own queued DDS upload, and each sampling an unpopulated slot until
        // that upload lands. That is exactly the few-second flicker at load, ending the moment the
        // last frame becomes resident. MW hands us the entire book, so take it in one go — the same
        // reasoning registerFlipBookOf applies to NiFlipController.
        NI::SourceTexture** book = MGE::WorldControllerView::enchantedItemEffectTextures();
        static NI::SourceTexture** s_lastBook = nullptr;
        if (book && book != s_lastBook) {
            s_lastBook = book;
            g_enchantBook.clear();
            for (size_t i = 0; i < MGE::WorldControllerView::kEnchantedItemEffectFrames; ++i) {
                NI::SourceTexture* st = book[i];
                if (!st || !st->fileName) continue;
                g_enchantBook.push_back(st->fileName);
                registerTextureName(st);
            }
            ++g_enchantBookGen;
            LOG::logline(">> [enchant] caustic book collected: %u/%u frames (warms the bindless "
                         "residency up front; without this each frame first-sights as it plays)",
                         (unsigned)g_enchantBook.size(),
                         (unsigned)MGE::WorldControllerView::kEnchantedItemEffectFrames);
        }

        static std::unordered_set<const void*> s_fxNodes;
        s_fxNodes.clear();
        for (const auto* n = &fx->affectedNodes; n && n->data; n = n->next) {
            s_fxNodes.insert(n->data);
        }
        uint32_t roots = 0, stamped = 0;
        for (const auto* n = &fx->affectedNodes; n && n->data; n = n->next) {
            const NI::Node* parent = n->data->parentNode;
            if (parent && s_fxNodes.count(parent)) continue;   // an ancestor's descent covers this
            ++roots;

            // PER-ITEM TINT. Each attachment root owns its own TES3 reference — measured, not
            // assumed: 'CLONE icicle' -> WEAP 'icicle', 'CLONE thief_ring' -> CLOT 'thief_ring',
            // seven for seven. That is what makes this a plain read instead of a detour of
            // applyEnchantEffect: the reference gives the base object, and the object's virtual
            // getEnchantment gives the enchantment whose first effect carries the colour.
            //
            // baseObject @0x28 is the same MWSE-documented offset referenceLiveKind uses.
            // White is the deliberate fallback for an unresolvable item (no reference, no
            // enchantment, or an effect with no MGEF record): the glow stays untinted rather than
            // vanishing, so a miss degrades to the previous look instead of to a black item.
            //
            // MEMOIZED per attachment root, because an item's enchantment cannot change while it is
            // attached — so this is a once-per-item cost, not a per-frame one. It matters only
            // because nothing on the GPU consumes enchantTint yet (the per-draw palette was
            // deliberately not built): re-deriving a value no shader reads, every frame, is exactly
            // the kind of cost that has no business being in the frame loop. Keyed on the root node
            // and cleared with the rest of the glow state on purge.
            float tint[3] = { 1.0f, 1.0f, 1.0f };
            {
                auto memo = g_glowTint.find(n->data);
                if (memo != g_glowTint.end()) {
                    tint[0] = memo->second[0]; tint[1] = memo->second[1]; tint[2] = memo->second[2];
                } else {
                    if (const void* ref = n->data->getTes3Reference(/*searchParents=*/false)) {
                        if (const void* base = *reinterpret_cast<void* const*>(
                                static_cast<const char*>(ref) + 0x28)) {
                            MGE::EnchantColor::colorForObject(base, tint);
                        }
                    }
                    g_glowTint.emplace(n->data, std::array<float, 3>{ tint[0], tint[1], tint[2] });
                }
            }
            stamped += stampEnchantGlow(n->data, tint);

            if (Configuration.LogDistantPipeline) {
                static std::unordered_set<const void*> s_rootProbed;
                if (s_rootProbed.size() < 24 && s_rootProbed.insert(n->data).second) {
                    LOG::logline(">> [enchant-item] root '%s' tint=(%.3f,%.3f,%.3f)",
                                 n->data->name ? n->data->name : "(unnamed)",
                                 tint[0], tint[1], tint[2]);
                }
            }
        }

        // One line per CHANGE of shape: how many distinct items the shared effect is attached to and
        // how many cached shapes that reached. If the tint really is per item, each root here is one
        // item — which is the hook a per-item colour would hang off.
        if (Configuration.LogDistantPipeline) {
            static uint32_t s_lastRoots = 0xFFFFFFFFu, s_lastStamped = 0xFFFFFFFFu;
            if (roots != s_lastRoots || stamped != s_lastStamped) {
                s_lastRoots = roots; s_lastStamped = stamped;
                LOG::logline(">> [enchant] effect attached to %u item root(s), %u cached shape(s); "
                             "caustic='%s'", roots, stamped,
                             g_enchantGlowTex ? g_enchantGlowTex : "(none)");
            }
        }
    }

    static void fp2ProbeSample(NI::AVObject* root, bool is3rd, const char* anim);   // FP2 A0 probe, beside stampSuppressed

    // The player's 3rd-person BODY AnimationData (actorNode == the body's scene node), or null.
    // NOT MobileActor::getAnimationData (vtable +0xCC): in 1st person that returns the ARMS' data
    // (probe 2026-10-19: actorNode != the body, timing ~206 s). The body's hangs off the player
    // REFERENCE (MACP +0x14) as its Animation attachment: Reference::attachments @0x44, each
    // {type @0, next @4, data @8}, type 0 = Animation (TES3Reference.h, TES3Attachment.h,
    // Reference::getAttachedAnimationData).
    static const char* playerBodyAnimData() {
        const DWORD macp = MWBridge::get()->getPlayerMACP();
        if (!macp) return nullptr;
        const char* ref = *(const char* const*)(macp + 0x14);
        const char* a = ref ? *(const char* const*)(ref + 0x44) : nullptr;
        for (int guard = 0; a && guard < 32; ++guard, a = *(const char* const*)(a + 0x4)) {
            if (*(const uint32_t*)a == 0u) return *(const char* const*)(a + 0x8);
        }
        return nullptr;
    }

    // ---- FAR HERO PROTOS (tasks/forge-hero-statics.md Phase 6) ---------------------------------------------
    // Distant land used to draw the blended layers of the `_herodist` models (ghostfence, lava crust) with its own
    // shaders, and that second implementation never agreed with the near one (U sign, tiling, material alpha,
    // emissive colour, texture mip): a permanent seam at the handover. Now the host draws them far through the near
    // sorted-alpha path, from THESE shapes: MW's own master of each model, captured exactly like a near shape.
    namespace {
        // billboard / bbNode: the shape hangs under a NiBillboardNode — `local` is then its own local PRE-SCALED by
        // the node's root-space scale and bbNode the node's root-space position (IPC::heroProtoPack); the host faces it.
        struct HeroShape {
            NI::TriBasedGeometry* geom; uint32_t ordinal; float local[16];
            bool live; bool billboard; float bbNode[3];
            uint8_t lodGroup;   // IPC::kHeroLodGroupShift (per model, walk order: stable across re-collects)
        };
        // One model's anchor nodes -> LOD group id, filled during one heroCollect walk of it (1..255, 0 = full).
        std::vector<const NI::Node*> s_heroGroupNodes;
        uint8_t heroLodGroup(const NI::Node* anchor) {
            if (!anchor) { return 0; }
            for (size_t i = 0; i < s_heroGroupNodes.size(); ++i) {
                if (s_heroGroupNodes[i] == anchor) { return (uint8_t)(i + 1); }
            }
            if (s_heroGroupNodes.size() >= 255) { return 0; }
            s_heroGroupNodes.push_back(anchor);
            return (uint8_t)s_heroGroupNodes.size();
        }
        struct HeroLiveMaster { NI::Node* root; uint32_t ordinal; };
        std::vector<NI::Pointer<NI::Node>> s_heroMasters;   // keeps MW's masters alive under our shapes
        std::vector<HeroShape>             s_heroShapes;    // every renderable shape of every STILL master (once)
        std::vector<HeroLiveMaster>        s_heroLive;      // Phase 7: LIVE masters (re-posed every frame)
        std::vector<HeroShape>             s_heroLiveShapes;   // ...their shapes, re-collected every frame
        std::vector<HeroProto>             s_heroProtos;    // published
        bool                               s_heroLoaded = false;

        // One node's LOCAL transform as a D3D row-major matrix (buildD3DFromTransform's layout).
        void heroLocalD3D(float out[16], const NI::AVObject* av) {
            const float s = av->localScale;
            const NI::Matrix33* R = av->localRotation;
            const auto& T = av->localTranslate;
            if (R) {
                out[0] = s * R->m0.x; out[1] = s * R->m1.x; out[2]  = s * R->m2.x;
                out[4] = s * R->m0.y; out[5] = s * R->m1.y; out[6]  = s * R->m2.y;
                out[8] = s * R->m0.z; out[9] = s * R->m1.z; out[10] = s * R->m2.z;
            } else {
                out[0] = s;    out[1] = 0.0f; out[2]  = 0.0f;
                out[4] = 0.0f; out[5] = s;    out[6]  = 0.0f;
                out[8] = 0.0f; out[9] = 0.0f; out[10] = s;
            }
            out[3] = out[7] = out[11] = 0.0f;
            out[12] = T.x; out[13] = T.y; out[14] = T.z; out[15] = 1.0f;
        }
        void heroMul(const float* a, const float* b, float* out) {   // row-vector: p * a * b
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    out[r * 4 + c] = a[r * 4 + 0] * b[c] + a[r * 4 + 1] * b[4 + c]
                                   + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c];
                }
            }
        }

        // What MW displays of the master: app-culled subtrees and collision hulls out, a switch shows only its
        // active child (the master's own index — the DAY variant of the ghostfence's NightDaySwitch; the bake
        // takes the same one). toRoot = this node's parent chain up to, NOT including, the root.
        void heroCollect(NI::AVObject* av, const float* parentToRoot, uint32_t ord,
                         std::vector<HeroShape>& out, bool live) {
            if (!av || av->getAppCulled()) { return; }
            if (av->isInstanceOfType(NI::RTTIStaticPtr::RootCollisionNode)) { return; }
            float toRoot[16];
            if (parentToRoot) {
                float L[16];
                heroLocalD3D(L, av);
                heroMul(L, parentToRoot, toRoot);
            } else {
                for (int i = 0; i < 16; ++i) { toRoot[i] = (i % 5 == 0) ? 1.0f : 0.0f; }   // the root itself
            }
            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom)) {
                HeroShape h{ static_cast<NI::TriBasedGeometry*>(av), ord, {}, live, false, { 0.0f, 0.0f, 0.0f }, 0 };
                NI::Node* par = av->parentNode;
                const bool underBb = par && par->isInstanceOfType(NI::RTTIStaticPtr::NiBillboardNode);
                h.lodGroup = heroLodGroup(underBb ? par->parentNode : par);
                if (parentToRoot && par && par->isInstanceOfType(NI::RTTIStaticPtr::NiBillboardNode)) {
                    // Camera-facing (Phase 7): the node's facing is the host's, per copy. Ship the shape's local
                    // under the node with the node's root-space scale folded in (uniform: it commutes with the
                    // facing rotation) and the node's root-space position.
                    const float ns = std::sqrt(parentToRoot[0] * parentToRoot[0] + parentToRoot[1] * parentToRoot[1]
                                             + parentToRoot[2] * parentToRoot[2]);
                    heroLocalD3D(h.local, av);
                    for (int r = 0; r < 4; ++r) {
                        for (int c = 0; c < 3; ++c) { h.local[r * 4 + c] *= ns; }
                    }
                    h.billboard = true;
                    h.bbNode[0] = parentToRoot[12]; h.bbNode[1] = parentToRoot[13]; h.bbNode[2] = parentToRoot[14];
                } else {
                    std::memcpy(h.local, toRoot, sizeof(h.local));
                }
                out.push_back(h);
                return;
            }
            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiSwitchNode)) {
                auto* sw = static_cast<NI::SwitchNode*>(av);
                const int idx = sw->switchIndex;
                if (idx >= 0 && (size_t)idx < sw->children.getEndIndex()) {
                    heroCollect(sw->children.at(idx).get(), toRoot, ord, out, live);
                }
                return;
            }
            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
                auto* node = static_cast<NI::Node*>(av);
                for (size_t i = 0; i < node->children.getEndIndex(); ++i) {
                    heroCollect(node->children.at(i).get(), toRoot, ord, out, live);
                }
            }
        }

        // Phase 7: pose a LIVE master on MW's clock — its transform controllers only (NiKeyframeController writes its
        // target's LOCAL transform, which heroCollect reads). Not AVObject::update: that would also run the master's
        // UV controllers and animate the authored UV arrays Phase 6b relies on, and its world transforms are unused.
        void heroTickKeyframes(NI::AVObject* av, float t) {
            if (!av) { return; }
            for (NI::TimeController* c = av->controllers.get(); c; c = c->nextController.get()) {
                if (c->getActive() && c->isInstanceOfType(NI::RTTIStaticPtr::NiKeyframeController)) { c->update(t); }
            }
            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
                auto* node = static_cast<NI::Node*>(av);
                for (size_t i = 0; i < node->children.getEndIndex(); ++i) { heroTickKeyframes(node->children.at(i).get(), t); }
            }
        }

        bool heroReadFile(const char* path, std::vector<uint8_t>& out) {
            FILE* f = std::fopen(path, "rb");
            if (!f) { return false; }
            std::fseek(f, 0, SEEK_END);
            const long n = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            out.resize(n > 0 ? (size_t)n : 0u);
            const bool ok = n > 0 && std::fread(out.data(), 1, out.size(), f) == out.size();
            std::fclose(f);
            return ok;
        }

        // Once per session: hero_anim.data (the bake's hero records; ordinals with a BLENDED subset) + nifmap.txt
        // (line ordinal+1 = the model path the bake read) -> load each master from MW's NIF cache.
        void heroLoadMasters(void* dh) {
            s_heroLoaded = true;
            std::vector<uint8_t> h;
            if (!heroReadFile(XES_DL "\\statics\\hero_anim.data", h) || h.size() < 12) {
                LOG::logline(">> [hero-far] no hero_anim.data - no far hero protos");
                return;
            }
            uint32_t ver = 0, count = 0;
            std::memcpy(&ver, &h[4], 4); std::memcpy(&count, &h[8], 4);
            std::vector<uint32_t> ords, liveOrds;
            size_t p = 12;
            for (uint32_t r = 0; r < count && p + 22 <= h.size(); ++r) {
                uint32_t ord; std::memcpy(&ord, &h[p], 4);
                uint16_t subset; std::memcpy(&subset, &h[p + 4], 2);
                const uint8_t blend = h[p + 6];
                p += 4 + 2 + 6 + 8;
                const uint8_t nU = h[p], nV = h[p + 1]; p += 2 + 8u * (nU + nV);
                if (ver >= 2 && p + 2 <= h.size()) { const uint8_t a = h[p], b = h[p + 1]; p += 2 + 8u * (a + b); }
                if (ver >= 3) { p += 8; }
                // Phase 7 LIVE record (subset 0xFFFF): the whole model, posed every frame.
                if (subset == 0xFFFFu) {
                    if (std::find(liveOrds.begin(), liveOrds.end(), ord) == liveOrds.end()) { liveOrds.push_back(ord); }
                    continue;
                }
                if (blend && std::find(ords.begin(), ords.end(), ord) == ords.end()) { ords.push_back(ord); }
            }
            // A live model is loaded once, as live (its blended shapes publish through the live path too).
            ords.erase(std::remove_if(ords.begin(), ords.end(), [&](uint32_t o) {
                return std::find(liveOrds.begin(), liveOrds.end(), o) != liveOrds.end(); }), ords.end());
            const size_t nStill = ords.size();
            ords.insert(ords.end(), liveOrds.begin(), liveOrds.end());
            std::vector<uint8_t> nm;
            if (!heroReadFile(XES_DL "\\statics\\nifmap.txt", nm)) {
                LOG::logline("!! [hero-far] nifmap.txt missing - no far hero protos");
                return;
            }
            std::vector<std::string> lines;
            {
                std::string cur;
                for (uint8_t c : nm) {
                    if (c == '\n') { lines.push_back(cur); cur.clear(); }
                    else if (c != '\r') { cur.push_back((char)c); }
                }
                if (!cur.empty()) { lines.push_back(cur); }
            }
            for (size_t oi = 0; oi < ords.size(); ++oi) {
                const uint32_t ord = ords[oi];
                const bool live = oi >= nStill;
                if (ord >= lines.size()) { continue; }
                const std::string path = "Meshes\\" + lines[ord];
                NI::Node* master = DataHandlerView::loadMeshMaster(dh, path.c_str());
                std::vector<HeroShape> shapes;
                if (master) {
                    // A master is never attached, so MW never builds its PropertyState (extractMaterial reads
                    // material/texture/alpha from it: null = an untextured, unblended shape). Build it here,
                    // exactly as an attach does for the clones; it touches nothing a clone inherits.
                    master->updateProperties();
                    s_heroMasters.emplace_back(master);
                    s_heroGroupNodes.clear();
                    heroCollect(master, nullptr, ord, shapes, live);
                    if (live) {
                        s_heroLive.push_back({ master, ord });
                        // Clones share their master's geometry data: that is how a near clone is recognised.
                        for (const HeroShape& hs : shapes) { g_heroLiveData[hs.geom->getModelData().get()] = master; }
                    } else {
                        s_heroShapes.insert(s_heroShapes.end(), shapes.begin(), shapes.end());
                    }
                }
                LOG::logline(">> [hero-far] ordinal %u %s -> %s, %zu shapes%s", ord, path.c_str(),
                             master ? "loaded" : "NOT LOADED", shapes.size(), live ? " (LIVE: posed every frame)" : "");
            }
        }
    }

    const std::vector<HeroProto>& heroProtos() { return s_heroProtos; }

    // Per frame, main thread: (re)capture any proto shape the cache does not hold (first sight, or a purge dropped
    // it) and publish the blended ones. Capture context = a plain world object (every g_walking* flag is false
    // outside the walks), so the entry gets the near path's material, texture and UV-anim track verbatim.
    static void refreshHeroProtos(void* dh) {
        if (!s_heroLoaded) { heroLoadMasters(dh); }
        if (s_heroShapes.empty() && s_heroLive.empty()) { return; }
        static uint32_t s_lastPhased = 0;
        if (g_heroPhased != s_lastPhased) {
            s_lastPhased = g_heroPhased;
            LOG::logline(">> [hero-far] %u near hero layers now run at their origin phase", g_heroPhased);
        }
        static uint32_t s_lastAligned = 0;
        if (g_heroLiveAligned != s_lastAligned) {
            s_lastAligned = g_heroLiveAligned;
            LOG::logline(">> [hero-far] %u near live-hero clones now run on their master's clock", g_heroLiveAligned);
        }
        // Phase 7: pose every LIVE master on MW's clock (the one its near clones and gUVAnim run on) and re-collect
        // its shapes, so each proto's local follows the keyframes. One small subtree per live model.
        if (!s_heroLive.empty()) {
            MGE_ZoneScopedN("GeometryCache::heroLivePose");
            const float t = MWBridge::get()->simulationTime();
            s_heroLiveShapes.clear();
            for (const HeroLiveMaster& m : s_heroLive) {
                heroTickKeyframes(m.root, t);
                s_heroGroupNodes.clear();
                heroCollect(m.root, nullptr, m.ordinal, s_heroLiveShapes, true);
            }
        }
        // Built into a scratch; a still set is published only on a CHANGE (first captures, a purge), a live one every
        // frame (its locals move). Same thread as the draw-list build, so the swap is safe either way.
        static std::vector<HeroProto> s_next;
        s_next.clear();
        auto publish = [&](const HeroShape& h) {
            const uint32_t key = reinterpret_cast<uint32_t>(h.geom);
            auto it = g_cache.find(key);
            if (it == g_cache.end()) {
                g_capturingHeroProto = true;
                visitGeometry(h.geom, false);
                g_capturingHeroProto = false;
                it = g_cache.find(key);
                if (it == g_cache.end()) { return; }   // budget-deferred: next frame
            }
            CachedGeometry& e = it->second;
            e.isProto = true;
            e.lastFrame = g_frame;
            if (e.isLandscape || e.isSkinned) { return; }
            HeroProto hp;
            if (!h.live) {
                // Phase 6: a still model sends its BLENDED single-map layers only (DL keeps the rest).
                if (!e.blendEnable || !hasBaseTex(e) || isMultiMapTex(e)) { return; }
                hp.kind = kHeroProtoAlpha;
            } else {
                // Phase 7: every shape, routed exactly as renderprocess's dispatch routes a near one.
                const bool mm = hasBaseTex(e) && isMultiMapTex(e);
                if (!hasBaseTex(e) && e.blendEnable) { return; }   // a textureless blend: the near path drops it too
                hp.kind = mm ? kHeroProtoMultiMap : (e.blendEnable ? kHeroProtoAlpha : kHeroProtoOpaque);
                hp.blended = e.blendEnable;
            }
            hp.key = key; hp.ordinal = h.ordinal;
            std::memcpy(hp.local, h.local, sizeof(hp.local));
            hp.billboard = h.billboard;
            hp.lodGroup = h.lodGroup;
            std::memcpy(hp.bbNode, h.bbNode, sizeof(hp.bbNode));
            s_next.push_back(hp);
        };
        for (const HeroShape& h : s_heroShapes) { publish(h); }
        for (const HeroShape& h : s_heroLiveShapes) { publish(h); }
        bool same = s_next.size() == s_heroProtos.size();
        for (size_t i = 0; same && i < s_next.size(); ++i) { same = s_next[i].key == s_heroProtos[i].key; }
        if (!same || !s_heroLive.empty()) { s_heroProtos.swap(s_next); }
        if (!same) {
            size_t nKind[3] = {}, nBb = 0;
            for (const HeroProto& hp : s_heroProtos) { ++nKind[hp.kind]; nBb += hp.billboard ? 1u : 0u; }
            LOG::logline(">> [hero-far] %zu protos (alpha %zu, opaque %zu, multimap %zu; %zu billboards) of %zu still + %zu live shapes (%zu layer geometries)",
                         s_heroProtos.size(), nKind[0], nKind[1], nKind[2], nBb, s_heroShapes.size(),
                         s_heroLiveShapes.size(), g_heroLayers.size());
        }
    }

    void refreshHeroes(void* dataHandler) { if (g_device && dataHandler && Configuration.UseSceneGraphSnapshot) { refreshHeroProtos(dataHandler); } }

    void onFrameReady(void* dataHandler, const float* gateEye, float gateRadius, bool liveDrawBuild) {
        if (!g_device || !dataHandler) return;
        if (!Configuration.UseSceneGraphSnapshot) return;
        MGE_ZoneScopedN("GeometryCache::onFrameReady");
        // Far hero protos (Phase 6): main thread (MW's loader), and BEFORE the world walks, so a near ghostfence
        // captured this frame already finds its layer in g_heroLayers (Phase 6b origin phase + authored UVs).
        if (RenderProcess::forgeOwnsFrame()) {
            // Cost line (Phase 7): the whole hero proto refresh (live pose + re-collect + publish), avg per 600 frames.
            static double s_heroMs = 0.0, s_heroMax = 0.0;
            static uint32_t s_heroN = 0;
            const double t0 = gcNowMs();
            refreshHeroProtos(dataHandler);
            const double dt = gcNowMs() - t0;
            s_heroMs += dt; s_heroMax = std::max(s_heroMax, dt);
            if (++s_heroN == 600u) {
                if (!s_heroLive.empty() || !s_heroShapes.empty()) {
                    LOG::logline(">> [hero-far] cost: refresh avg %.4f ms max %.3f ms (%zu protos, %zu live shapes)",
                                 s_heroMs / s_heroN, s_heroMax, s_heroProtos.size(), s_heroLiveShapes.size());
                }
                s_heroMs = s_heroMax = 0.0; s_heroN = 0;
            }
        }

        // Cell-grid eviction: refresh the home-cell capture context once per frame. Every entry
        // captured this frame (main walk + ensureLive lazy captures) inherits it; the sweep uses
        // it to tell a stale exterior entry (null) from an interior one. Cell only changes at a
        // frame boundary, so one read here covers the whole frame's captures.
        g_captureInteriorCell = MGE::DataHandlerView::currentInteriorCell(dataHandler);

        ++g_frame;
        // Accumulate the PREVIOUS frame's per-frame counters and uploads before
        // resetting: ensureLive runs AFTER onFrameReady returns (inside
        // buildFrustumVisibleSet), so its counts/uploads finalize between calls.
        // One frame of skew is irrelevant to a 300-frame average.
        g_gcAccum.visited  += g_visitedThisFrame;
        g_gcAccum.gateSkip += g_gateSkipsThisFrame;
        g_gcAccum.live     += g_liveRefreshThisFrame;
        g_gcAccum.cap      += g_liveCaptureThisFrame;
        g_uploadedInterval += g_uploadedThisFrame;
        g_uploadedThisFrame = 0;
        ++g_walkSerial;
        g_visitedThisFrame = 0;
        g_gateSkipsThisFrame = 0;
        g_liveRefreshThisFrame = 0;
        g_liveCaptureThisFrame = 0;
        // Arm the active-cell gate for this walk; the eye/radius persist for the
        // eviction hysteresis even on later ungated frames (see declarations).
        g_gateThisFrame = (gateEye != nullptr && gateRadius > 0.0f);
        if (g_gateThisFrame) {
            g_gateEye[0] = gateEye[0];
            g_gateEye[1] = gateEye[1];
            g_gateEye[2] = gateEye[2];
            g_gateRadius = gateRadius;
        }
        // Emissive-boost light data. SceneGraph::onFrameReady() ran earlier this frame
        // (distantland.cpp), so this is the current walk's lights on the sync path and last
        // frame's on the async path. Copy is a few KB — noise against the walk.
        {
            MGE::SceneGraph::SnapshotReadLock lk;
            g_lightSnapshot = MGE::SceneGraph::pointLights();
        }

        // Roots for this frame: the walks below, ensureFullWalk's deferred walk, and
        // ensureLive's capture-context climb all key off these.
        g_objRoot  = MGE::DataHandlerView::worldObjectRoot(dataHandler);
        g_pickRoot = MGE::DataHandlerView::worldPickObjectRoot(dataHandler);
        g_landRoot = MGE::DataHandlerView::worldLandscapeRoot(dataHandler);

        // Weather/VFX texture-name registration (alpha-rigor): sweep worldRoot's UNWALKED
        // children — Precipitation Rain/Snow Root, Storm Root, WorldProjectileRoot,
        // WorldSpellRoot, WorldVFXRoot, ... — so their particle textures resolve by name in
        // captureAlphaDraw instead of falling back to opaque white (ashstorm whiteout). The
        // walked roots are skipped (their walks already register); subtrees are a handful of
        // nodes each, so a per-frame sweep is noise.
        if (RenderProcess::wantsGeometryCapture() && g_objRoot && g_objRoot->parentNode) {
            NI::Node* worldRoot = g_objRoot->parentNode;
            const auto count = worldRoot->children.getEndIndex();
            for (size_t i = 0; i < count; ++i) {
                NI::AVObject* c = worldRoot->children.at(i).get();
                if (!c || c == g_objRoot || c == g_pickRoot || c == g_landRoot) continue;
                registerSubtreeTextureNames(c, c == MGE::WorldControllerView::sgSnowRoot() ? 1
                                             : c == MGE::WorldControllerView::sgStormRoot() ? 2 : 0);
            }
        }

        // Forge lip/blink: the msoc owned-display skip starves MW's own head-morph
        // apply, so drive it here — BEFORE the walks/ensureLive capture this frame's
        // verts. DX9 frames (F11 off) keep the engine's own display-time apply.
        if (RenderProcess::forgeOwnsFrame()) {
            driveHeadMorphs();
        }

        // FP0: in 1st person the engine appCulls the player's 3rd-person body, but the
        // offscreen shadow-caster re-emit loop (renderprocess) sweeps the whole cache
        // with no appCulled knowledge and the body sits at the camera — well inside its
        // radius — so it kept rendering until the eviction sweep (~30 frames) after a
        // 3rd→1st switch. Stamp the body subtree suppressed EVERY 1st-person frame (the
        // stamp is per-frame); the re-emit loop skips stamped entries. Derefs only the
        // live node fetched from the engine this frame (never cached keys).
        if (RenderProcess::forgeOwnsFrame()) {
            auto* mwBridge = MWBridge::get();
            // -1 = not read yet. Seeding this to "3rd" made the very first 1st-person frame of a
            // session report a POV SWITCH that never happened (with 0 entries stamped, because the
            // cache is still empty) — a phantom event in a log whose whole job is to mark real ones.
            static int s_was3rd = -1;
            const bool is3rd = mwBridge->is3rdPerson();
            const char* bodyAnim = playerBodyAnimData();
            // FP2 liveness: in 1st person MW leaves the body's clock at 0 and its bones still
            // (A0 probe); an MWSE mod posing it (assets, mgexes/bodyPose) moves timing[0]
            // every frame. Live = it moved within the last few frames. No mod, no clock, no body:
            // exactly the FP0 behaviour below. MGE_FP2_BODY=0 turns the whole feature off.
            {
                static const bool s_fp2Body = [] {
                    const char* v = std::getenv("MGE_FP2_BODY");
                    return !(v && v[0] == '0');
                }();
                constexpr uint32_t kOffViewLiveFrames = 8;
                static float    s_lastT = 0.0f;
                static uint32_t s_still = kOffViewLiveFrames;
                const float t = bodyAnim ? *(const float*)(bodyAnim + 0x58) : 0.0f;
                // MENU MODE pauses every clock, the mod's included: a stopped clock there is the pause,
                // not "no mod", so the body keeps its last state (its shadow vanished in menus, user
                // 2026-10-20). Only a stop outside a menu counts toward switching it off.
                const bool paused = mwBridge->IsMenu();
                if (bodyAnim && t != s_lastT) { s_still = 0; }
                else if (!paused && s_still < kOffViewLiveFrames) { ++s_still; }
                s_lastT = t;
                // CHARACTER GENERATION (user 2026-12-07): the race isn't picked yet, so the hidden body
                // is MW's placeholder and must cast no shadow. MW's own flag: the global CharGenState is
                // 1 from New Game, 10 through the tutorial, -1 once the captain's door is passed
                // (Morrowind.esm Main / CharGen / CharGenDoorExitCaptain). The record is session-stable,
                // so it is kept once found; until then (records not loaded yet, or a total conversion
                // without it = no chargen) it is asked again every 300 frames.
                static void* s_charGenVar = nullptr;
                static uint32_t s_charGenAsk = 0;
                if (!s_charGenVar && (s_charGenAsk++ % 300) == 0) {
                    s_charGenVar = mwBridge->getGlobalVar("CharGenState");
                    LOG::logline("[fp2] CharGenState global %s (frame %llu) value %.1f", s_charGenVar ? "found" : "NOT found",
                                 (unsigned long long)g_frame, s_charGenVar ? (double)mwBridge->getGlobalVarValue(s_charGenVar) : 0.0);
                }
                const bool charGen = s_charGenVar && mwBridge->getGlobalVarValue(s_charGenVar) != -1.0f;
                static bool s_wasCharGen = false;
                if (charGen != s_wasCharGen) {
                    LOG::logline("[fp2] character generation %s: the 1st-person body %s",
                                 charGen ? "ON" : "done", charGen ? "casts nothing" : "may go live");
                    s_wasCharGen = charGen;
                }
                const bool live = s_fp2Body && !is3rd && s_still < kOffViewLiveFrames && !charGen;
                if (live != g_offViewBodyLive) {
                    LOG::logline("[fp2] 1st-person body %s (frame %llu)",
                                 live ? "LIVE: shadows + reflections" : "off", (unsigned long long)g_frame);
                }
                g_offViewBodyLive = live;
            }
            if (!is3rd) {
                // Suppressed unless live; a live body is walked and shipped off-view instead (after
                // the FP walk). Stamping it here as well would drop it at every emit path.
                const uint32_t stamped = g_offViewBodyLive ? 0u
                    : markSubtreeSuppressed(mwBridge->getPlayer3rdPersonNode());
                if (s_was3rd == 1) {
                    LOG::logline("[fp0] POV switch -> 1st person (frame %llu): stamped %u body entries suppressed",
                                 (unsigned long long)g_frame, stamped);
                }
            } else if (s_was3rd == 0) {
                LOG::logline("[fp0] POV switch -> 3rd person (frame %llu)", (unsigned long long)g_frame);
            }
            s_was3rd = is3rd ? 1 : 0;
            // FP2 A0 probe (MGE_FP2_PROBE=1): does MW keep animating the 3rd-person skeleton while
            // 1st person hides it? FP2 (player shadow + reflection in 1st person) draws that body, so
            // a frozen skeleton would cast a statue's shadow. Logs, per 120 frames and per POV, the
            // largest per-frame move of a few limb bones RELATIVE to the body root (turning and
            // walking move the root, not this), so idle breathing alone reads non-zero if it animates.
            static const bool s_fp2Probe = [] {
                const char* v = std::getenv("MGE_FP2_PROBE");
                return v && v[0] == '1';
            }();
            if (s_fp2Probe) {
                fp2ProbeSample(mwBridge->getPlayer3rdPersonNode(), is3rd, bodyAnim);
            }
            // Park-lag correction: everything the camera is welded to. In 3rd person that is the
            // body; in 1st person the body too while it is live (off-view, but its shadow and its
            // reflection follow the camera exactly as the visible body would). The arms ride their
            // own baked arm-camera bundle. One walk of the body subtree per frame.
            if (is3rd || g_offViewBodyLive) {
                markSubtreePlayer(mwBridge->getPlayer3rdPersonNode());
            }
        }

        // NiSwitchNode variant pass (day/night window glow). A switch displays ONLY the child at
        // switchIndex, but a cached entry under an INACTIVE child is still fully parented, so
        // nothing else retires it: walk() honours switchIndex on the way DOWN, ensureLive's
        // first-sight capture has no switch context at all, and the eviction sweep's chain climb
        // votes ALIVE for any parented shape. Glow-in-the-Dahrk's variants are coincident (all
        // three branches are identity transform, scale 1), so a stale variant does not just linger
        // — it Z-fights its live sibling and the winner is decided by draw order.
        //
        // Reuse suppressedFrame, the flag every consumer already honours (FP0 body suppression
        // established it), so this costs no new plumbing and no wire change. Runs on the tiny
        // g_switchKeys set, not the cache. Every deref is vtable-guarded: switchOwner is a raw
        // engine pointer and the shape can outlive the switch that owned it.
        for (uint32_t key : g_switchKeys) {
            auto it = g_cache.find(key);
            if (it == g_cache.end()) continue;
            auto& e = it->second;
            const auto* sw = static_cast<const NI::Node*>(e.switchOwner);
            if (!isLiveNodeVT(sw)) continue;          // freed/recycled — leave it to the sweep
            if (!sw->isInstanceOfType(NI::RTTIStaticPtr::NiSwitchNode)) continue;
            if (static_cast<const NI::SwitchNode*>(sw)->switchIndex != e.switchChild) {
                e.suppressedFrame = g_frame;
            }
        }

        // NiVisController pass (animated hide/show). Identical failure to the switch pass above and
        // fixed the same way: the controller keys appCulled on its target, walk() early-returns on
        // an appCulled node, and from then on NOTHING visits the entry — while the eviction sweep's
        // chain climb keeps voting ALIVE (it is still parented) and the mover re-emit loop keeps
        // shipping it every frame from the cache, independently of the visible set. The dwarven
        // specter's body outlived its own death animation this way, frozen in its last pose beside
        // the ash pile MW had already swapped in, until the cell was purged.
        //
        // Testing appCulled generally would be wrong — MGE app-culls roots of its own (MW-ONLY-UI
        // suppression, the FP1b arm root) and the inactive-POV player body is app-culled while
        // enabled. This tests ONLY nodes that carry a NiVisController, found inside the object's
        // own NIF at capture, so none of that is reachable from here.
        //
        // Reuses suppressedFrame, which every consumer already honours; the stamp is per-frame, so
        // the controller keying the node back ON un-hides it by simply not being stamped again.
        // Runs on the tiny g_visKeys set. visOwner is a raw engine pointer: an ANCESTOR owner is
        // vtable-guarded exactly like switchOwner, while an owner that IS the shape is pinned by
        // g_geomRefs and needs no guard.
        for (uint32_t key : g_visKeys) {
            auto it = g_cache.find(key);
            if (it == g_cache.end()) continue;
            auto& e = it->second;
            if (e.visOwner != reinterpret_cast<const void*>(key)
                && !isLiveNodeVT(static_cast<const NI::Node*>(e.visOwner))) {
                continue;               // freed/recycled ancestor — leave it to the sweep
            }
            if (static_cast<const NI::AVObject*>(e.visOwner)->getAppCulled()) {
                e.suppressedFrame = g_frame;
            }
        }

        // Enchanted-item glow pass. Third in the same family as the two above and the cheapest of
        // them: MW keeps ONE NiTextureEffect for the whole game and tells us exactly which nodes it
        // is attached to, so there is nothing to search for. See refreshEnchantGlow.
        refreshEnchantGlow();

        // Switch-variant state probe. Reports the CAPTURED SHADING INPUTS of every switch-bound
        // entry, not just which branch it belongs to — the day/night window bug turned out NOT to
        // be variant selection (the live shape draws, correctly textured and UV-animated) but the
        // material behind it: two structurally identical glow-mod windows, one lit and one not.
        //
        // These are exactly the fields the host's lit block consumes:
        //   vColSource 2 (DiffAmb):  lit = Color.rgb * (d + a) + matEmissive
        //   vColSource 1 (Emissive): lit = matDiffuse * d + matAmbient * a + Color.rgb
        //   vColSource 0 (None):     lit = matDiffuse * d + matAmbient * a + matEmissive
        // so a window that will not glow has to differ in emis=, vcol= or gain= — and whichever it
        // is names the bug. rev= is the re-extract gate: extractMaterial re-runs only on a
        // revisionID bump, so an entry captured with stale property state keeps a wrong material
        // indefinitely, and a per-frame-bumping neighbour would silently self-heal.
        //
        // Logged on CHANGE only (state hash per key), so it costs one burst at first sight and one
        // more at each day/night flip instead of spamming every frame.
        if (Configuration.LogDistantPipeline && !g_switchKeys.empty()) {
            static std::unordered_map<uint32_t, uint32_t> s_shown;
            for (uint32_t key : g_switchKeys) {
                auto it = g_cache.find(key);
                if (it == g_cache.end()) continue;
                const auto& e = it->second;
                const auto* sw = static_cast<const NI::Node*>(e.switchOwner);
                if (!isLiveNodeVT(sw)) continue;
                const int live = static_cast<const NI::SwitchNode*>(sw)->switchIndex;
                const uint32_t stateHash =
                      (uint32_t)(e.matEmissive[0] * 255.0f) * 2654435761u
                    ^ (uint32_t)(e.vColSource + 1) * 2246822519u
                    ^ (uint32_t)(e.hasVertexColor ? 3266489917u : 0u)
                    ^ (uint32_t)(live * 40503 + e.switchChild) * 668265263u
                    ^ (uint32_t)(e.emissiveGain[0] * 255.0f) * 374761393u;
                auto sit = s_shown.find(key);
                if (sit != s_shown.end() && sit->second == stateHash) continue;
                s_shown[key] = stateHash;
                auto rit = g_geomRefs.find(key);
                const char* nm = (rit != g_geomRefs.end() && rit->second.get())
                                 ? rit->second.get()->getName() : nullptr;
                LOG::logline(">> [switchvar] key=%08X '%s' branch=%d live=%d %s | emis=(%.2f,%.2f,%.2f) "
                             "gain=(%.2f,%.2f,%.2f) diff=(%.2f,%.2f,%.2f) amb=(%.2f,%.2f,%.2f) "
                             "vcol=%u/hasCol=%d rev=%u mm=%d tex=%s",
                             key, (nm && *nm) ? nm : "?", e.switchChild, live,
                             (live == e.switchChild) ? "DRAW" : "suppressed",
                             e.matEmissive[0], e.matEmissive[1], e.matEmissive[2],
                             e.emissiveGain[0], e.emissiveGain[1], e.emissiveGain[2],
                             e.matDiffuse[0], e.matDiffuse[1], e.matDiffuse[2],
                             e.matAmbient[0], e.matAmbient[1], e.matAmbient[2],
                             (unsigned)e.vColSource, e.hasVertexColor ? 1 : 0,
                             (unsigned)e.revisionID,
                             isMultiMapTex(e) ? 1 : 0,
                             e.textureName ? e.textureName : "(none)");
            }
        }

        // W3 live-read: on Forge-owned frames the refresh walk is dead work — the
        // classify-visible keys are freshened one-by-one off their live NiTriShapes
        // in buildFrustumVisibleSet (ensureLive), and a frame with no classify pulls
        // the full walk in via ensureFullWalk. Sky/eviction/heartbeat still run here.
        if (!liveDrawBuild) {
            runRefreshWalks();
        }

        // Post-load residency window (see kPostPurgeCaptureFrames / kPostLoadWalkFramesExterior).
        // Both cell kinds get a forced full-cell capture for a few frames after a transition; only
        // the walk shape differs. Guard is shared, so the counter decrements exactly once per frame
        // that ACTUALLY captured (never on a load/menu frame that has no roots or no seam).
        //
        // The predicate is hoisted because the eviction sweep below keys off it too, and the two
        // must agree: a counter that CANNOT drain (seam off, no roots) would otherwise leave the
        // sweep forced on every frame indefinitely. That was live — the decrement used to sit
        // inside the interior-only branch, so an EXTERIOR purge armed the counter and nothing ever
        // took it back down, forcing a per-frame eviction sweep for the rest of the session.
        const bool postLoadWindow =
            g_postPurgeCaptureFrames > 0 && RenderProcess::forgeOwnsFrame() && g_objRoot;
        bool windowScopedIdle = false;   // a scoped (crossing) window frame that captured nothing
        if (postLoadWindow) {
            const uint64_t capturesBefore = g_captureTotal;
            // Spread the window's first-sight captures over its frames instead of taking the whole
            // cell in one. Without this the walk below captures EVERY uncached shape in the gate on
            // its first frame — measured 13k captures + a 148MB texture flush in a single 340ms
            // frame on an exterior re-entry. That frame lands while MW's loading bar is up, and it
            // is long enough to swallow the entire load: the bar renders once, empty, and never
            // advances (reported in-game). Budgeting turns the one blocking frame into ~50 ordinary
            // ones, so the bar animates the way it always did and the burst still finishes long
            // before the player can complete a turn.
            //
            // Armed ONLY around the walk below and disarmed straight after: the sky and FP walks run
            // later in this same frame and must never be starved of captures by an exhausted budget.
            g_windowCaptureDeferred = 0;
            if (!walkResumeOn() || g_postLoadFramesUsed == 0) {
                // Per-frame, so the receipt reports the cell's steady count. The resumable walk
                // visits each root once per window instead, so it counts over the whole window.
                g_deepDisabledSkips = 0;
                g_deepDisabledShapes = 0;
            }
            g_windowCaptureBudget = g_loadBoost.load() ? kPostLoadCaptureBoost : kPostLoadCaptureBudget;
            RenderProcess::setWindowCapture(true);   // [geomflush] window= provenance (measurement)
            if (g_captureInteriorCell) {
                MGE_ZoneScopedN("GeomCache:postPurgeCapture");
                // INTERIOR (bug #2, the RE-ENTRY case). On a fresh save-load MW's own full-scene
                // classify captures the WHOLE cell, so the offscreen re-emit below finds every
                // fixture and the lantern casts complete. On a DOOR TRANSITION there is no such
                // classify: the cache is purged and then repopulates VIEW-LIMITED (the walk honours
                // MW's app-cull), so an off-screen fixture — the lantern behind you — is never
                // captured and its shadow is missing until you turn to look (the reported "reenter
                // interior, incomplete"). DEEP-bypassCull-walk instead, so every near static is
                // captured + uploaded regardless of frustum.
                //
                // Capture the WHOLE interior (skip the active-cell distance gate as well as app-cull).
                // The gate can't be trusted here: right after a purge g_gateEye is still the OLD cell's
                // eye, so a distance test rejects the entire new interior (a tight radius captured
                // nothing; the wide one only worked by accident). An interior is bounded, so a full
                // capture is safe and correct — it's the same state a fresh save-load starts in.
                // BOTH cell roots, exactly as runRefreshWalks does: WorldObjectRoot holds the
                // architecture + furniture (posts, table, lanterns), but the clutter that casts the
                // "popping" shadows — barrels, sacks, baskets, bottles, the chest — hangs under
                // WorldPickObjectRoot (g_pickRoot). Walking only g_objRoot captured the furniture and
                // left every pickable off-screen caster un-seeded until the frustum swept it (the spin
                // that "completed" the shadows). g_walkingPick tags the pick-root entries so they
                // classify like the normal pick pass.
                const bool savedGate = g_gateThisFrame;
                g_gateThisFrame = false;
                if (walkResumeOn()) {
                    g_winUnits.clear();
                    appendRootChildren(g_objRoot, 0, /*deep=*/true);
                    appendRootChildren(g_pickRoot, 1, /*deep=*/true);
                    walkWindowUnits(/*deep=*/true);
                } else {
                    walk(g_objRoot, false, /*bypassCull=*/false, /*bypassCullDeep=*/true);
                    if (g_pickRoot) {
                        g_walkingPick = true;
                        walk(g_pickRoot, false, /*bypassCull=*/false, /*bypassCullDeep=*/true);
                        g_walkingPick = false;
                    }
                }
                g_gateThisFrame = savedGate;
            } else if (g_postLoadScoped) {
                // A CROSSING: only the cells the slide brought in (see walkCrossingCells).
                MGE_ZoneScopedN("GeomCache:postLoadWalkScoped");
                walkCrossingCells(dataHandler);
            } else {
                MGE_ZoneScopedN("GeomCache:postLoadWalk");
                // EXTERIOR: a PLAIN gated walk, not bypassCullDeep. The walk's active-cell gate is
                // distance-only and explicitly NOT frustum (see walk()) — "so panning never churns
                // capture" — so a plain gated walk already reaches everything behind the camera
                // inside cacheGateRadius. bypassCullDeep exists to un-hide MW's app-culled INTERIOR
                // subtrees and drags in collision meshes it then has to filter; exteriors need none
                // of that, and the gate is what keeps far cells out.
                //
                // ensureFullWalk, not runRefreshWalks directly: it is idempotent, so a frame that
                // already walked (a DX9 / hostCullOnly frame took the !liveDrawBuild branch above)
                // costs nothing — and it stamps g_walkRanFrame, which makes the eviction sweep's
                // walkAuthoritative verdict true for every window frame (strictly more precise
                // gone-detection, and the sweep's own ensureFullWalk below becomes free).
                //
                // Resumable (walkWindowUnits): the same walk, root by root, stopping at the budget.
                // Only a complete pass stamps; a DX9 frame that already walked keeps the skip.
                if (!walkResumeOn()) {
                    ensureFullWalk();
                } else if (g_walkRanFrame != g_frame) {
                    const double t0 = gcNowMs();
                    g_winUnits.clear();
                    appendRootChildren(g_objRoot, 0, /*deep=*/false);
                    appendRootChildren(g_pickRoot, 1, /*deep=*/false);
                    appendRootChildren(g_landRoot, 2, /*deep=*/false);
                    if (walkWindowUnits(/*deep=*/false)) g_walkRanFrame = g_frame;
                    g_gcAccum.obj += gcNowMs() - t0;
                }
            }
            g_windowCaptureBudget = -1;   // disarm before the sky/FP walks below
            RenderProcess::setWindowCapture(false);
            ++g_postLoadFramesUsed;
            // A window frame that captured nothing left the cache, and so the caster set, unchanged:
            // the forced sweep below would only re-climb every entry. The scoped walk always had this
            // exemption; the resumable walk's trailing frames get it too, but never the FIRST frame
            // (a restored exterior captures ~nothing, and its caster set still has to be rebuilt).
            windowScopedIdle = g_captureTotal == capturesBefore
                && (g_postLoadScoped ? !g_captureInteriorCell
                                     : (walkResumeOn() && g_postLoadFramesUsed > 1));

            // The window's job is "the cell is resident", not "N frames elapsed". While the budget
            // is still deferring captures there is grid left to bring in, so hold the window open
            // rather than closing on a half-captured cell — deferred keys re-arrive on the next
            // frame's walk exactly as ensureLive's deferred keys re-arrive on the next classify.
            // Hard-capped so a scene that somehow never stops deferring cannot hold it open forever.
            const bool stillCapturing = g_windowCaptureDeferred > 0
                                     && g_postLoadFramesUsed < kPostLoadWalkFramesMax;
            g_walkPending.store(stillCapturing);
            if (!stillCapturing && --g_postPurgeCaptureFrames == 0) {
                LOG::logline(">> [postload-walk] %s done: frames=%d/%d cache=%u->%u captures=%u "
                             "lastDeferred=%u disabledSkipped=%u/%ushapes gateR=%.0f "
                             "scoped=%d cells=%u fullFallback=%u rootExtra=%u resume=%d units=%u/%u",
                             g_postLoadInterior ? "interior" : "exterior",
                             g_postLoadFramesUsed, g_postLoadFramesArmed,
                             g_postLoadCacheAtArm, (unsigned)g_cache.size(),
                             (unsigned)(g_captureTotal - g_postLoadCapturesAtArm),
                             g_windowCaptureDeferred, g_deepDisabledSkips, g_deepDisabledShapes,
                             g_gateRadius, (int)g_postLoadScoped, g_scopedCellsLast,
                             g_scopedFullFallback, g_scopedRootExtra, (int)walkResumeOn(),
                             (unsigned)g_winDone.size(), g_winUnitsWalked);
                if (!g_parkDropped.empty()) {
                    // Released at restore (not attached under MW's roots at that moment). Back in the
                    // cache by now = MW reattached it later, and the window caught it again.
                    uint32_t back = 0;
                    for (uint32_t k : g_parkDropped) back += g_cache.count(k) ? 1u : 0u;
                    LOG::logline(">> [park] restore receipt: %u released at restore, %u back in the cache "
                                 "by window end", (unsigned)g_parkDropped.size(), back);
                    g_parkDropped.clear();
                }
                g_postLoadScoped = false;
            }
        }
        const double tLand = gcNowMs();
        // SK1 sky takeover: walk skyRoot only while Forge owns the frame (F11 seam compositing). walk()'s getAppCulled() early-return gives free day/night/phase/
        // weather selection; captured shapes ride the same capture/IPC seam as opaques but are
        // tagged isSky → the Forge host's dedicated alpha-blend sky pass draws them.
        if (RenderProcess::forgeOwnsFrame()) {
            MGE_ZoneScopedN("GeomCache:walkSky");
            // W10b: refresh the underwater un-blend state BEFORE the walk, so every sky entry
            // uploaded this frame sees one consistent sky colour and one consistent verdict.
            updateSkyUnblend();
            g_walkingSky = true;
            g_skyVisitCounter = 0;   // SK2: restart back-to-front ordering each sky walk
            NI::Node* sky = findSkyRoot(dataHandler);
            if (sky) { const auto& t = sky->worldTransform.translation; g_skyRootAt[0] = t.x; g_skyRootAt[1] = t.y; g_skyRootAt[2] = t.z; g_skyRootKnown = true; }
            walk(sky);
            g_walkingSky = false;
        }
        const double tSky = gcNowMs();

        // FP1a first-person takeover: walk the WorldController armCamera root (the arms/
        // weapon subtree MW renders in its own post-z-clear scene). inCharacter=true — the
        // whole subtree is the player's skinned body; bypassCull=true on the ROOT only,
        // because FP1b force-culls that root to suppress MW's own arm draws while this
        // capture must keep running (children keep their engine cull state, which selects
        // the sheathed/drawn weapon variants etc.). Exempt from the active-cell gate
        // (see walk()) — the arm subtree rides the camera, not the world grid.
        if (RenderProcess::wantsFPCapture()) {
            MGE_ZoneScopedN("GeomCache:walkFP");
            g_fpParticleSystems.clear();   // populated by walk() when it meets NiParticles leaves
            g_walkingFP = true;
            walk(MWBridge::get()->getArmCameraRoot(), /*inCharacter*/true, /*bypassCull*/true);
            g_walkingFP = false;
            // The arm camera's exact position, read at the same instant as the arm parts: they
            // share the arm root, so its rounding cancels in (part - camera) — see exactpos.h.
            ExactPos::captureArmCamera(MWBridge::get()->getArmCamera());

            // FP particle billboarding (P0, log-only): MW's particle renderer expands each
            // particle into a camera-facing quad at draw time; under FP suppression that draw
            // never runs, and visitGeometry captures only particle CENTERS. Rebuild the quads
            // ourselves against the arm camera. P0 just logs counts + sample positions so we
            // can confirm the vertex space (local-vs-world) and sizes before wiring to the host.
            buildFPParticleQuads();
        }

        // FP2 OFF-VIEW BODY: in 1st person, while an MWSE mod poses the hidden 3rd-person body
        // (g_offViewBodyLive, decided in the FP0 block), walk it so its shapes are captured and
        // their palettes refreshed this frame, exactly as the visible body is in 3rd person. The
        // engine app-culls only the ROOT, so the bypass is top-only (children keep their own cull
        // state, which picks the drawn/sheathed weapon variant just as on the arm walk).
        // inCharacter: the whole subtree is the player's body. The stamps it leaves (offViewFrame +
        // g_offViewBodyKeys) are what route these shapes to the casters and the reflections only.
        g_offViewBodyKeys.clear();
        if (g_offViewBodyLive && RenderProcess::forgeOwnsFrame()) {
            NI::Node* body = MWBridge::get()->getPlayer3rdPersonNode();
            // The body's shape keys from the last walk that found the node. getPlayer3rdPersonNode()
            // comes back NULL for 1-3 frames at a time (IsLoadScreen / reference lookups around cell
            // loads, worst in flybys; probe 2026-11-19: same node pointer before and after). With no
            // walk nothing was stamped, so the body's parts carried LAST frame's offViewFrame, every
            // main-view gate let them through, and the 1st-person body appeared in the main view off
            // the camera (no park correction either). On such a frame, re-stamp the cached parts
            // instead: they are still cached (g_geomRefs pins each shape) and still the body.
            static std::vector<uint32_t> s_lastBodyKeys;
            if (body) {
                MGE_ZoneScopedN("GeomCache:walkOffViewBody");
                {
                    const auto& bw = body->worldTransform;
                    g_offViewBodyAt[0] = bw.translation.x; g_offViewBodyAt[1] = bw.translation.y; g_offViewBodyAt[2] = bw.translation.z;
                    g_offViewBodyAt[3] = bw.rotation.m0.y; g_offViewBodyAt[4] = bw.rotation.m1.y;   // its own +Y, the way it faces
                    g_offViewBodyKnown = true;
                    static const char* const kShoulders[2] = { "Bip01 L UpperArm", "Bip01 R UpperArm" };
                    for (int side = 0; side < 2; ++side) {
                        const NI::AVObject* arm = findNodeNamed(body, kShoulders[side]);
                        const auto& t = arm ? arm->worldTransform.translation : bw.translation;
                        g_offViewShoulder[side][0] = t.x; g_offViewShoulder[side][1] = t.y; g_offViewShoulder[side][2] = t.z;
                    }
                }
                g_walkingOffViewBody = true;
                walk(body, /*inCharacter*/true, /*bypassCull*/true);
                g_walkingOffViewBody = false;
                if (!g_offViewBodyKeys.empty()) s_lastBodyKeys = g_offViewBodyKeys;
            } else {
                for (const uint32_t key : s_lastBodyKeys) {
                    auto it = g_cache.find(key);
                    if (it == g_cache.end()) continue;
                    it->second.offViewFrame = g_frame;
                    g_offViewBodyKeys.push_back(key);
                }
                static uint32_t s_held = 0;
                if (++s_held <= 5 || (s_held % 200u) == 0u) {
                    LOG::logline("[fp2] body node missing at frame %llu: held %zu cached body parts off-view (#%u)",
                                 (unsigned long long)g_frame, g_offViewBodyKeys.size(), s_held);
                }
            }
        }

        // FP1b: while the host FP pass owns the arms, force MW's arm-scene ROOT appCulled
        // so the engine's own first-person draws no-op (no double image). Applied every
        // frame — the engine re-asserts its own cull state on POV/weapon changes — and
        // restored ONCE on any gate release (F11 off / 3rd person / ini off / host dead).
        // The FP walk above bypasses this root flag, so capture keeps running.
        {
            static bool s_fpForcedCull = false;
            const bool want = RenderProcess::wantsFPSuppression();
            if (want || s_fpForcedCull) {
                if (NI::Node* armRoot = MWBridge::get()->getArmCameraRoot()) {
                    armRoot->setAppCulled(want);
                }
                s_fpForcedCull = want;
            }
        }

        // R1: force MW's RIPPLE NODE appCulled while the host owns the frame. MW spawns a decal
        // quad per actor-in-water into a fixed pool under this one node and fades it with an alpha
        // controller; the host now draws the same disturbance as a surface perturbation, so the
        // quads are a second, flatter copy of it (and XE Mod Water.fx used to z-bias against them).
        //
        // ⚠ THE NODE, NOT MWBridge::toggleRipples(). That patches inside createRipple and so kills
        // the POOL along with the decals — and the pool is the data source R2 reads to place host
        // ripples at MW's own actor positions. Culling the node keeps MW doing every bit of the
        // actor bookkeeping for free and draws none of it. (toggleRipples is dead code today, so
        // ripple generation is fully live; see [[project_mw_ripple_pool]].)
        //
        // Same shape as FP1b above: re-applied every frame because the engine re-asserts its own
        // cull state, and restored ONCE on gate release.
        {
            static bool s_rippleForcedCull = false;
            const bool want = RenderProcess::forgeOwnsFrame();
            if (want || s_rippleForcedCull) {
                MWBridge::RippleState rs;
                if (MWBridge::get()->getRippleState(rs, nullptr, 0) && rs.rippleNode) {
                    static_cast<NI::AVObject*>(rs.rippleNode)->setAppCulled(want);
                }
                s_rippleForcedCull = want;
            }
            // Raindrops and snowflakes go into the same pool (Morrowind.ini, Rain Ripples=1), where the host cannot tell them
            // from a wader: every drop made a wader's wide ring among the small ones the host draws for the rain itself.
            MWBridge::get()->holdPrecipitationRipples(want);
        }

        // MW-ONLY-UI: force MW's world roots appCulled so the ENGINE never traverses them.
        // Phase 2 stopped MGE drawing, and the proxy reject gate drops MW's draws one by one —
        // but MW still walks its whole scene graph and issues every DrawIndexedPrimitive first.
        // That traversal + per-draw rejection is the "mwsky"/"mwdraws" time in Tracy: work whose
        // only product is calls we throw away.
        //
        // Applied HERE, after the capture walks above, so our walk still sees the full graph —
        // and on the ROOTS only, which our walks start AT (walk() checks the node's own flag, and
        // these roots' children are untouched), exactly like the FP1b arm-root trick.
        //
        // Per-root because MW's draws are NOT all waste: captureAlphaDraw (distantland.cpp:1671)
        // consumes MW's blended DIPs in scene >= 1 for particles/VFX. MW culls ONCE per frame and
        // draws both scenes off that one list, so suppressing a root kills its scene-1 alpha too.
        // Hence the ladder — each step is a bet about what the host already draws:
        //   1 land  : landscape only. Host owns terrain; terrain has no blended DIPs. Safe.
        //   2 +pick : ground items. Host owns them; loses any captured blend they emit.
        //   3 +obj  : the big one — statics/NPCs, the bulk of the traversal. Loses captured
        //             blends from object subtrees (banners/curtains/decals the host cache pass
        //             does not own). Watch for vanishing alpha bits before trusting it.
        // Weather/VFX/projectile/spell roots are NEVER suppressed — they are worldRoot siblings
        // and their particle DIPs are exactly what AT3 capture exists for.
        {
            const int level = RenderProcess::forgeOwnsFrame() ? DistantLand::mwWorldSuppress : 0;
            applyWorldSuppression(level);
        }

        // W10 (weather/sky probe): the compact per-dive trace. Its own cadence — the SK0 dump
        // below is 300 frames apart and many lines wide, which is useless for a crossing that
        // takes one frame.
        if (Configuration.LogDistantPipeline) {
            logWeatherProbe(g_frame, dataHandler);
            logRippleProbe(g_frame);
            // EVERY frame, unlike the throttled probe above: this one measures the engine's
            // spawn RATE, and a sampled observer cannot see an event it did not sample. It
            // logs only on an actual birth, so a dry scene costs one pool read per frame.
            logRippleBirths(gcNowMs());
        }

        // SK0 (sky takeover, diagnostic): periodically dump the skyRoot subtree so we can
        // confirm the shapes/materials the real walk will capture. No capture, no draw.
        if (Configuration.LogDistantPipeline) {
            static uint64_t s_lastSkyLog = 0;
            if (g_frame - s_lastSkyLog >= 300) {
                s_lastSkyLog = g_frame;
                if (NI::Node* skyRoot = findSkyRoot(dataHandler)) {
                    LOG::logline("== [SKY DUMP] frame %llu ==", (unsigned long long)g_frame);
                    dumpSkyNode(skyRoot, 0);
                } else {
                    LOG::logline("== [SKY DUMP] skyRoot NOT found (frame %llu) ==", (unsigned long long)g_frame);
                }
            }
        }

        // Precise gone-detection for the sweep. On W3 live-read frames runRefreshWalks is
        // skipped, so the sweep below can only AGE entries out (kFarKeepFrames ~3.6s at 165fps) —
        // a picked-up / despawned object's shadow-caster record then lingers that long before its
        // slot-release ships (the drop/pickup ghost delay). Force ONE full walk on sweep frames so
        // the walk-based "visitable but unvisited = gone" rule fires instead: a removed near object
        // is evicted (and released) within one sweep interval (~0.18s at 165fps), while culled-but-
        // resident objects are re-stamped by the walk and correctly kept. Cost: a full graph walk
        // 1-in-kEvictSweepInterval frames (idempotent if the walk already ran this frame).
        // Menu-mode fast sweep: in menu mode the game advances ONE frame per mouse click, and the
        // player can drop or pick at most ONE near (hand-reach) object per tick — so the per-frame
        // full walk that the 30-frame throttle exists to avoid (165fps) is free here, while the
        // normal cadence would leave a picked-up item's ghost shadow lingering a whole sweep
        // interval (~30 dead clicks, not 0.18s). Force the sweep EVERY menu frame so the removed
        // near object is detected + released on the very next click. Hand-reach ⇒ always within the
        // gate radius, so the plain walk-based "visitable but unvisited = gone" rule applies cleanly.
        // Under g_evictByParentChain the forced walk is unnecessary — reachability answers "gone?"
        // without traversing anything — so it fires only during the validation window, where the
        // walk verdict is the oracle the refcount verdict is checked against. Menu-mode sweeps keep
        // running every frame and get MORE precise this way (an unparented item is detected on the
        // very next click) while no longer pulling a walk per click.
        // Post-purge: force the sweep every frame of the capture window. The sweep is what rebuilds
        // g_nearStaticCasters (the offscreen re-emit's source). Without this, the deep capture fills
        // the cache on the transition frame but the offscreen casters cannot seed until the next
        // 30-frame sweep boundary — so a subset of shadows (the frustum-visible ones) appears
        // immediately and the rest "pop in" up to ~0.3s later. Forcing the sweep here keeps the
        // near-static set current with the capture, so every caster seeds on the same frame and all
        // shadows arrive together. Bounded by the window (which runs until the cell is resident,
        // ceiling kPostLoadWalkFramesMax) — and free on those frames, since the window walk stamped
        // g_walkRanFrame, so the sweep's own ensureFullWalk below is a no-op and its verdict is the
        // precise walk-authoritative one.
        // postLoadWindow, not the raw counter: it is the frame that actually captured (so the sweep
        // stays in step with the capture, including the LAST window frame, whose decrement already
        // took the counter to 0) and it cannot stick on when the window can never drain.
        // A scoped (crossing) window frame that captured nothing is exempt: the cache did not change,
        // so neither did the caster set, and without the full walk's stamp a forced sweep would climb
        // every entry (~1.2 ms) for nothing. The 30-frame cadence still sweeps as in steady play.
        const bool sweepNow = (g_frame % kEvictSweepInterval == 0) || MWBridge::get()->IsMenu()
                              || (postLoadWindow && !windowScopedIdle);
        // Cell-grid mode NEVER forces a walk — it reads MW's grid directly. Parent-chain forces one
        // only during its validation window / the forceWalk bisect knob.
        const bool validating = g_evictByParentChain && !g_evictByCellGrid && (g_evictSweepNo < kEvictValidateSweeps);
        if (sweepNow && !g_evictByCellGrid && (!g_evictByParentChain || validating || g_evictForceWalk)) {
            ensureFullWalk();
        }

        // Deferred eviction sweep (see kEvictSweepInterval declaration): drop entries
        // the walk hasn't touched since the last sweep. Consumers that scan the whole
        // cache filter on lastFrame == currentFrame() (buildSkyDrawList, the visible-set
        // frustum fallback), so a stale entry between sweeps is memory, not pixels.
        // The character-verdict cache is wiped on the same cadence, bounding its
        // staleness/pointer-recycle window to one sweep interval (or every frame in menu mode).
        if (sweepNow) {
            MGE_ZoneScopedN("GeomCache:evict");
            // Two eviction rules, selected by whether the full walk ran THIS frame:
            //  - walk ran: stale == visitable but unvisited == genuinely gone. Evict,
            //    except the active-cell hysteresis — a stale entry beyond the gate
            //    radius was likely SKIPPED, not removed; keep it up to kFarKeepFrames
            //    so a returning player doesn't pay re-capture/re-upload.
            //  - live frame (walk skipped): only classify-VISIBLE entries got stamped,
            //    so off-screen != gone — pure age rule (untouched > kFarKeepFrames).
            //    Rotation churn is impossible: anything re-seen within that window is
            //    still cached; beyond it, one lazy re-capture (no IPC geometry — the
            //    capture-side dedup still knows the mesh).
            const bool walkedThisFrame = (g_walkRanFrame == g_frame);
            const float evictR2 = g_gateRadius * g_gateRadius;
            ++g_evictSweepNo;
            g_lastSweepFrame = g_frame;   // framesSinceEvictSweep() (spike-alignment probe)

            // --- Cell-grid eviction (engine-authoritative; OWNS eviction when on) ---------------
            // Read MW's live grid ONCE per sweep. Verdict per entry:
            //   interior now  → keep iff the entry's home interior == the current interior cell
            //                   (evicts stale exterior [home==null] AND any other interior).
            //   exterior now  → interior-tagged entry is stale (evict); else derive the entry's
            //                   owning cell from its world translation and evict when it left the
            //                   center±kCellGridRadius square (MW's 5x5 background-load grid).
            // Sky/FP are not world-cell geometry (skyRoot/armCamera roots) → never cell-evicted.
            const bool  cellGrid   = g_evictByCellGrid;
            const int   cgX        = cellGrid ? MGE::DataHandlerView::centralGridX(dataHandler) : 0;
            const int   cgY        = cellGrid ? MGE::DataHandlerView::centralGridY(dataHandler) : 0;
            const void* curInterior = cellGrid ? MGE::DataHandlerView::currentInteriorCell(dataHandler)
                                               : nullptr;
            auto cellGridGone = [&](const CachedGeometry& e) -> bool {
                if (e.isSky || e.isFP) return false;
                if (curInterior) return e.homeInteriorCell != curInterior;
                if (e.homeInteriorCell) return true;               // interior entry, now exterior
                const int cx = (int)std::floor(e.worldTransformD3D[12] / kCellSize);
                const int cy = (int)std::floor(e.worldTransformD3D[13] / kCellSize);
                int dx = cx - cgX; if (dx < 0) dx = -dx;
                int dy = cy - cgY; if (dy < 0) dy = -dy;
                return dx > kCellGridRadius || dy > kCellGridRadius;
            };
            unsigned nByCell = 0;
            // Parent-chain verdict: is this shape still REACHABLE from a live MW root?
            //   0 = alive   (chain terminates at g_objRoot / g_pickRoot / g_landRoot)
            //   1 = gone    (detached: no parent, or the chain dead-ends at an unknown top)
            //   2 = unknown (no stored ref, sky entry, or depth cap hit → age rule decides)
            // Read THROUGH the stored pointer; never copy the NI::Pointer (a copy would claim a ref).
            // "Chain dead-ends at a top we don't recognise ⇒ gone" is only sound if we know EVERY
            // live root, and we do not. Matching {obj,pick,land} evicted 12 live FIRST-PERSON hand
            // parts per sweep (Dark Elf Hfinger/Hpalm/Hthumb/_M_LA/shirt sleeve, every one at
            // `lastFrame=-0` — walked that very frame): FP geometry hangs off the FP root, absent
            // from that set, so its chain dead-ended and read as GONE. skyRoot is the same trap, and
            // any root added later would silently re-introduce it.
            //
            // Climbing to a shared "live top" was tried and does NOT work: MW's roots are
            // INDEPENDENT tops (g_objRoot has no parent), so the climb returns g_objRoot itself and
            // the FP chain still fails to match — the re-run reproduced 12/sweep exactly.
            //
            // The fix is to NAME the FP root rather than guess: MWBridge exposes it as
            // getArmCameraRoot() (already used by FP suppression below), so it joins the known set
            // and FP chains resolve as ALIVE for the right reason.
            //
            // A blanket "stamped within the last sweep interval ⇒ alive" guard was tried first and
            // is WRONG, because a picked-up object is exactly the ambiguous case: MW detaches the
            // object's ROOT node, so its shapes keep a non-null parentNode into that detached root
            // and land in the same dead-end branch as FP. Holding everything recently stamped meant
            // parts of one object evicted on different sweeps — the reported "object left some of
            // its parts". What IS sound is the walk's own verdict: if the walk ran THIS frame and
            // stamped this entry, the entry is reachable by definition. That is authoritative, not
            // a heuristic, and it costs no latency for objects that stopped being stamped.
            // Roots are re-read from dataHandler EVERY frame (see onFrameReady). Two states make
            // the graph verdict meaningless, and both would otherwise condemn the whole cache:
            //  - roots null (teardown / mid-load): nothing matches, everything reads GONE.
            //  - roots REPLACED (cell change): surviving entries are parented under the OLD root,
            //    so their chains dead-end and the entire previous world reads GONE in one sweep.
            // Evicting ~14k entries in a single sweep pushes a release record per key into
            // g_pendingBlob and flushes them as blocking RPCs at present time — a multi-second
            // stall that presents as a game freeze. Cross-cell removal is ALREADY handled by the
            // cell-epoch eviction (see drainReleasedSlots), so this sweep doing it too is redundant,
            // not load-bearing: refusing is strictly safer than participating.
            const bool rootsValid = (g_objRoot != nullptr);
            const bool walkAuthoritative = walkedThisFrame;
            NI::Node* const armRoot = MWBridge::get()->getArmCameraRoot();
            // --- parent-climb INSTRUMENTATION + engine-informed liveness guard (2026-07-20) ---
            // The un-instrumented flip to this path froze the CLIENT. The climb is bounded in DEPTH
            // (kMaxParentDepth) so it cannot infinite-loop, and an AV would crash (with a dump), not
            // hang — so a probe must establish two things: (a) is the climb burning real wall time,
            // (b) is it walking DANGLING parents. A cached leaf keeps a strong ref on ITSELF but NOT
            // on its parent, so once MW frees a detached subtree's root our stored parentNode dangles
            // into stale heap; the next `p->parentNode` reads dead memory. Fix + probe: validate each
            // candidate parent against the real NI node-subtype vtables (MWSE-provided addresses in
            // NI::VirtualTableAddress — no disassembly). A freed slot no longer matches any node
            // vtable, so we treat it as GONE instead of chasing it further. This makes EVERY deref in
            // the loop safe (first hop is off a leaf we hold; every later hop is off a vtable-validated
            // live node) and turns the unbounded hazard into counted diagnostics (climbVtBad).
            ClimbCounters climb;
            auto parentVerdict = [&](uint32_t key, const CachedGeometry& e) -> int {
                if (!rootsValid) return 2;              // no usable reference point → age rule only
                // The walk reached it this frame ⇒ reachable. Belt-and-braces against any root we
                // still don't know about (this is what the FP hands tripped).
                if (walkAuthoritative && e.lastFrame == g_frame) return 0;
                if (e.isSky) return 2;                  // skyRoot untracked; sky is few entries
                auto rit = g_geomRefs.find(key);
                if (rit == g_geomRefs.end() || !rit->second.get()) return 2;
                NI::Node* p = rit->second.get()->parentNode;
                // Detached outright — the common drop/pick-up case, and unambiguous.
                if (!p) return 1;
                return climbParents(p, armRoot, climb);
            };
            unsigned nEvicted = 0, nByGraph = 0, nByAge = 0, nUnknown = 0, nDeferred = 0;
            unsigned nByDetach = 0, nDetachChecked = 0;
            unsigned nLogWalkGone = 0, nLogGraphGone = 0;
            unsigned nKeptByParent = 0, nRescueChecked = 0;
            unsigned nRescueGone = 0, nRescueUnknown = 0, nRescueDumped = 0;
            bool     rescueRunaway = false;
            constexpr unsigned kEvictCmpLogCap = 12;
            // CIRCUIT BREAKER. A correct sweep retires a handful of entries (an object left the
            // world). A verdict condemning a large FRACTION of the cache is not a world event, it
            // is a root-identity artifact — and acting on it is what stalls the frame. Count first,
            // then refuse the graph verdict wholesale for this sweep if it looks like a mass kill;
            // the age rule still retires anything genuinely stale within kFarKeepFrames. Loud,
            // ALWAYS-ON log: the [evict] summary below only prints while validating, so without
            // this a mass eviction after sweep 20 would be completely invisible.
            // PER-SWEEP EVICTION BUDGET — the actual freeze guard, and it covers EVERY cause.
            // Observed with the always-on log above: one sweep evicted 10186 entries, all byAge
            // (entries 12572 -> 2386). Removing the forced walk left far more entries unstamped, so
            // instead of trickling out they all cross kFarKeepFrames on the SAME sweep. Each
            // eviction pushes a slot-release record into g_pendingBlob, and 10k of them flush as
            // blocking RPCs at present time — a multi-second stall, i.e. the reported game freeze.
            // Evicting them is correct; doing it in one frame is not. Whatever is left over is
            // simply re-evaluated next sweep, so nothing is retained permanently — the backlog
            // drains at kMaxEvictPerSweep per sweep with no visible hitch.
            constexpr unsigned kMaxEvictPerSweep = 512;
            bool graphTrusted = true;
            // WATCHDOG: the un-instrumented flip froze in this climb. If it ever burns real wall
            // time, abort the graph verdict, fall back to the age rule, and log the exact ms +
            // progress. Combined with isLiveNode() above (no dangling deref), the probe can NEVER
            // hard-freeze the game the way the raw flip did.
            constexpr double kClimbWatchdogMs = 250.0;
            const double     tClimb0 = gcNowMs();
            double           climbCountMs = 0.0;
            bool             climbRunaway = false;
            if (g_evictByParentChain && !cellGrid && rootsValid) {
                unsigned wouldEvict = 0, scanned = 0;
                for (const auto& kv : g_cache) {
                    if (parentVerdict(kv.first, kv.second) == 1) ++wouldEvict;
                    if ((++scanned & 2047) == 0 && gcNowMs() - tClimb0 > kClimbWatchdogMs) {
                        climbRunaway = true;
                        graphTrusted = false;
                        LOG::logline("!! [evict-climb] RUNAWAY in count pass: %.0fms at %u/%zu entries"
                                     " (maxDepth=%u vtBad=%u depthCap=%u) — aborting graph verdict,"
                                     " age rule only this sweep",
                                     gcNowMs() - tClimb0, scanned, g_cache.size(),
                                     climb.maxDepth, climb.vtBad, climb.depthCap);
                        break;
                    }
                }
                const size_t cap = g_cache.size() / 4;   // >25% of the cache in one sweep
                if (!climbRunaway && g_cache.size() > 64 && wouldEvict > cap) {
                    graphTrusted = false;
                    LOG::logline("!! [evict] MASS-EVICT REFUSED: graph verdict condemned %u/%zu entries"
                                 " (>25%%) — treating as a root-identity artifact (cell change/teardown),"
                                 " falling back to the age rule this sweep",
                                 wouldEvict, g_cache.size());
                }
            }
            climbCountMs = gcNowMs() - tClimb0;
            // Rebuilt wholesale below at every keep-point (see g_nearStaticCasters). Fresh each sweep.
            g_nearStaticCasters.clear();
            g_nearAlphaCasters.clear();
            for (auto it = g_cache.begin(); it != g_cache.end(); ) {
                auto& e = it->second;
                if (e.isProto) { ++it; continue; }   // far hero proto: lives as long as its MW master
                bool evict;
                if (cellGrid) {
                    // Cell departure is the authoritative bulk signal (kills the leak). The age
                    // rule was meant as the within-cell despawn backstop, but it assumed the walk
                    // stamps every reachable entry — with world-traversal suppression the walk
                    // never visits off-screen entries, so in-grid "aged" mostly means BEHIND THE
                    // CAMERA, not despawned. Evicting those shrank the cache to the current view
                    // and made every 360° turn a mass re-capture (the capture-budget pop-in).
                    // Reachability disambiguates: an aged in-grid entry still parented under a
                    // live root is just off-screen — keep it. A DETACHED chain (verdict 1: the
                    // drop/pickup/despawn case the age rule existed for) still ages out; unknown
                    // verdicts (no stored ref, depth cap) keep the plain age behaviour so nothing
                    // can linger unbounded. Retention is the safe direction: on climb runaway the
                    // rest of the aged set is kept this sweep and re-evaluated next sweep.
                    const bool gone = cellGridGone(e);
                    bool aged = (g_frame - e.lastFrame > kFarKeepFrames);
                    // Latch the PRE-rescue value: a successful rescue clears `aged`, which would
                    // otherwise let the entry fall straight into the detach scan below and be
                    // climbed a SECOND time in the same sweep. That showed up as [gc] reporting
                    // kept/sweep and detach/sweep as the same number, and it is what actually
                    // doubled the sweep cost (0.15 -> 0.25ms/frame) — not the detach scan itself.
                    const bool wasAged = aged;
                    if (!gone && aged && rootsValid) {
                        if (rescueRunaway) {
                            aged = false;
                        } else if ((++nRescueChecked & 2047) == 0 && gcNowMs() - tClimb0 > kClimbWatchdogMs) {
                            rescueRunaway = true;
                            LOG::logline("!! [evict-climb] RUNAWAY in cell-grid rescue: %.0fms at %u aged checks"
                                         " — keeping remaining aged in-grid entries this sweep",
                                         gcNowMs() - tClimb0, nRescueChecked);
                            aged = false;
                        } else {
                            const int v = parentVerdict(it->first, e);
                            if (v == 0) {
                                aged = false;
                                ++nKeptByParent;
                            } else {
                                if (v == 1) ++nRescueGone; else ++nRescueUnknown;
                                // Diagnose WHY the rescue failed (first few per sweep): re-climb the
                                // same chain and print every hop's node + vtable against the known
                                // roots. An unrecognized-but-consistent TOP pointer = a root missing
                                // from the known set; a mid-chain vtable miss = a node type missing
                                // from isLiveNode's accept list. (Interiors mass-aged with kept=29
                                // while exteriors rescued fine — this names the differing hop.)
                                if (nRescueDumped < 4) {
                                    ++nRescueDumped;
                                    char chain[640]; int off = 0; chain[0] = '\0';
                                    auto rit2 = g_geomRefs.find(it->first);
                                    NI::Node* p = (rit2 != g_geomRefs.end() && rit2->second.get())
                                                  ? rit2->second.get()->parentNode : nullptr;
                                    for (int d = 0; p && d < kMaxParentDepth && off < (int)sizeof(chain) - 48; ++d) {
                                        off += snprintf(chain + off, sizeof(chain) - off, " %p(vt=%p)",
                                                        (void*)p, (void*)p->vTable.asNode);
                                        if (!isLiveNodeVT(p)) { off += snprintf(chain + off, sizeof(chain) - off, "!VT"); break; }
                                        p = p->parentNode;
                                    }
                                    LOG::logline("!! [rescue-diag] key=%08x v=%d live=%d skinned=%d homeInt=%p age=%llu chain=%s | roots obj=%p pick=%p land=%p arm=%p",
                                                 it->first, v, (int)e.isLive, (int)e.isSkinned,
                                                 (void*)e.homeInteriorCell,
                                                 (unsigned long long)(g_frame - e.lastFrame), chain,
                                                 (void*)g_objRoot, (void*)g_pickRoot, (void*)g_landRoot, (void*)armRoot);
                                }
                            }
                        }
                    }
                    // DETACH (see kDetachStaleFrames): the prompt despawn signal the age rule was
                    // standing in for: a detached parent chain evicts NOW instead of waiting out
                    // kFarKeepFrames. Climbed for EVERY in-grid entry the rescue did not already
                    // climb — no distance filter, no staleness filter.
                    //
                    // Both filters were cost bounds, and BOTH silently voided the rule:
                    //  * distance from g_gateEye — the gate is not armed in interiors, so the
                    //    radius lingered at its last exterior value while the eye still pointed at
                    //    the old exterior camera. Every interior entry read "far": byDetach=0/0.
                    //  * staleness — a sheathed weapon (MW detaches the node, then something keeps
                    //    stamping the entry) stayed FRESH, so the scan never looked at it and every
                    //    sheath left another sword hanging at the waist position.
                    // Neither is needed for correctness: reachability is the whole answer. A
                    // gate-skipped or freshly-stamped object is still PARENTED, so the climb returns
                    // "alive" for it anyway — the near/far and fresh/stale splits only ever mattered
                    // to the WALK verdict, which cannot tell skipped from removed. Detachment does
                    // not become true with age, so waiting to ask is pure latency.
                    //
                    // Cost: one climb per entry per sweep (the rescue's wasAged latch keeps the two
                    // branches exclusive), so the per-sweep total is bounded by the cache size —
                    // the rescue alone already reaches ~85% of it. Shares the runaway watchdog.
                    bool detached = false;
                    if (!gone && !wasAged && rootsValid && !rescueRunaway) {
                        if ((++nDetachChecked & 2047) == 0 && gcNowMs() - tClimb0 > kClimbWatchdogMs) {
                            rescueRunaway = true;   // shares the rescue's watchdog latch
                            LOG::logline("!! [evict-climb] RUNAWAY in detach scan: %.0fms at %u checks"
                                         " — detach off this sweep, age rule still applies",
                                         gcNowMs() - tClimb0, nDetachChecked);
                        } else {
                            detached = (parentVerdict(it->first, e) == 1);
                        }
                    }
                    evict = gone || aged || detached;
                    if (gone) ++nByCell; else if (aged) ++nByAge; else if (detached) ++nByDetach;
                } else if (walkedThisFrame) {
                    evict = (e.lastFrame != g_frame);
                    // Far-keep hysteresis: a stale entry BEYOND the gate radius was gate-SKIPPED by
                    // this frame's walk, not removed — keep it (returning player pays no re-upload).
                    // Gate this on g_gateThisFrame (armed THIS frame, so g_gateEye is current), NOT
                    // the persisted g_gateRadius: after exterior->interior the radius lingers >0 while
                    // g_gateEye still points at the old exterior camera, so a dropped-at-your-feet
                    // interior item measured against that stale eye looks "far" and was wrongly held
                    // the full kFarKeepFrames (~3.6s) before aging out — the delayed drop/pickup ghost.
                    // When the gate isn't armed this frame the walk covered everything → unvisited = gone.
                    if (evict && g_gateThisFrame && g_frame - e.lastFrame <= kFarKeepFrames) {
                        const float dx = e.worldTransformD3D[12] - g_gateEye[0];
                        const float dy = e.worldTransformD3D[13] - g_gateEye[1];
                        if (dx * dx + dy * dy > evictR2) {   // horizontal, as the walk's gate
                            evict = false;
                        }
                    }
                } else {
                    evict = (g_frame - e.lastFrame > kFarKeepFrames);
                }
                if (g_evictByParentChain && !cellGrid) {
                    const int  graph = graphTrusted ? parentVerdict(it->first, e) : 2;
                    const bool aged  = (g_frame - e.lastFrame > kFarKeepFrames);
                    // Age is the backstop, not the hysteresis: it covers `unknown` verdicts (sky
                    // entries, missing refs, depth-cap bailouts). The active-cell far-keep
                    // hysteresis is not needed here — a gate-SKIPPED object is still PARENTED, so
                    // reachability already says "alive"; it survives only in the walk verdict above.
                    const bool refEvict = (graph == 1) || aged;
                    if (validating && evict != refEvict) {
                        const char* tex = e.textureName ? e.textureName : resolveTextureName(e.d3dTexture);
                        // Real engine refCount, not the verdict — how far above 1 an "alive"
                        // entry sits is the diagnostic (2 = parent only; higher = other holders).
                        auto rit = g_geomRefs.find(it->first);
                        const int rc = (rit != g_geomRefs.end() && rit->second.get())
                                           ? rit->second.get()->refCount : -1;
                        if (evict && !refEvict) {
                            ++g_evictDisagreeWalkGone;
                            if (nLogWalkGone < kEvictCmpLogCap) {
                                ++nLogWalkGone;
                                LOG::logline("!! [evict-cmp] sweep=%u key=%08x tex=%s walk=GONE parent=ALIVE rc=%d sky=%d lastFrame=-%llu",
                                             g_evictSweepNo, it->first, tex ? tex : "(none)", rc,
                                             (int)e.isSky,
                                             (unsigned long long)(g_frame - e.lastFrame));
                            }
                        } else {
                            ++g_evictDisagreeGraphGone;
                            if (nLogGraphGone < kEvictCmpLogCap) {
                                ++nLogGraphGone;
                                LOG::logline("!! [evict-cmp] sweep=%u key=%08x tex=%s walk=KEEP parent=GONE rc=%d sky=%d lastFrame=-%llu",
                                             g_evictSweepNo, it->first, tex ? tex : "(none)", rc,
                                             (int)e.isSky,
                                             (unsigned long long)(g_frame - e.lastFrame));
                            }
                        }
                    }
                    if (refEvict) {
                        if (graph == 1)      ++nByGraph;
                        else if (graph == 2) ++nUnknown;
                        else                 ++nByAge;
                    }
                    evict = refEvict;
                }
                // Budget spent: leave the rest for the next sweep (see kMaxEvictPerSweep).
                if (evict && nEvicted >= kMaxEvictPerSweep) {
                    evict = false;
                    ++nDeferred;
                }
                if (evict) {
                    ++nEvicted;
                    g_evictedKeys.push_back(it->first);   // tell the Forge feed to release the host slot
                    emisUngroup(it->first, e);           // ...and out of its fixture group, so the
                                                         // surviving facets re-derive off the smaller area
                    releaseEntry(e);
                    g_geomRefs.erase(it->first);          // key leaving the cache → drop the engine ref
                    g_moverCandidates.erase(it->first);   // key leaving the cache → drop from every
                    g_skyKeys.erase(it->first);           //   derived membership set
                    g_fpKeys.erase(it->first);
                    g_switchKeys.erase(it->first);
                    g_visKeys.erase(it->first);
                    g_portalRoleKeys.erase(it->first);
                    it = g_cache.erase(it);
                } else {
                    // KEPT: collect near-eye plain-static shadow casters for the Forge feed's
                    // offscreen re-emit (g_nearStaticCasters). Opaque statics only — movers
                    // (skinned/MM-head/rigid-LIVE) already ride the mover set; sky/FP/landscape and
                    // blended geometry are not opaque static casters. A distance-culled snapshot,
                    // padded past the feed's kShadowCasterRadius (2048, renderprocess) so a fixture
                    // entering reach between sweeps is already listed. The feed re-applies the exact
                    // per-frame filter, so this only has to be a cheap SUPERSET.
                    {
                        const float dx = e.worldTransformD3D[12] - DistantLand::eyePos.x;
                        const float dy = e.worldTransformD3D[13] - DistantLand::eyePos.y;
                        const float dz = e.worldTransformD3D[14] - DistantLand::eyePos.z;
                        constexpr float kNearStaticCasterR = 3072.0f;  // 2048 emit + ~1 sweep travel
                        if (dx*dx + dy*dy + dz*dz <= kNearStaticCasterR * kNearStaticCasterR) {
                            const bool isMM = hasBaseTex(e) && isMultiMapTex(e);
                            const bool collisionProxy = (!hasBaseTex(e) && e.isPickRoot);
                            // Reject sky/FP/skinned/landscape first (they are neither static nor
                            // alpha-over occluders), then classify the rest.
                            if (!(e.isSky || e.isFP || e.isSkinned || e.isLandscape)) {
                                if (e.blendEnable) {
                                    // Alpha-OVER cutout caster candidate (lantern/banner/foliage). Gate
                                    // on the host alpha-caster path's blend/fade conditions (destBlend
                                    // INVSRCALPHA + matAlpha > 0.5); the host applies the full texture-
                                    // alpha-kind test. Additive glows (dst ONE) are light, not occluders;
                                    // isLive alpha rides its own path (host keeps it off the static gate).
                                    if (!e.isLive && e.destBlend == D3DBLEND_INVSRCALPHA
                                        && e.matDiffuse[3] > 0.5f) {
                                        g_nearAlphaCasters.push_back(it->first);
                                    }
                                } else if (!e.isLive && !isMM && !collisionProxy) {
                                    g_nearStaticCasters.push_back(it->first);   // opaque static shadow caster
                                }
                            }
                        }
                    }
                    ++it;
                }
            }
            g_charNodeVerdict.clear();
            // Print while validating, and ALWAYS whenever a sweep actually evicted something — the
            // eviction path is where the freeze/ghosting bugs live, so a non-zero sweep must never
            // be silent (it was, between sweep 20 and the mass-evict investigation).
            if (validating || nEvicted > 0) {
                LOG::logline(">> [evict] sweeps=%u mode=%s walk-forced=%u entries=%zu evicted=%u byCell=%u grid=(%d,%d)r%d int=%d byGraph=%u byAge=%u byDetach=%u/%u byDisabled=%u unknown=%u deferred=%u kept=%u disagree(walkGone/parentGone)=%u/%u",
                             g_evictSweepNo, cellGrid ? "cell" : (g_evictByParentChain ? "parent" : "walk"),
                             walkedThisFrame ? 1u : 0u, g_cache.size(),
                             nEvicted, nByCell, cgX, cgY, kCellGridRadius, (int)(curInterior != nullptr),
                             nByGraph, nByAge, nByDetach, nDetachChecked, climb.disabled,
                             nUnknown, nDeferred, nKeptByParent,
                             g_evictDisagreeWalkGone, g_evictDisagreeGraphGone);
            if (nRescueGone + nRescueUnknown > 0) {
                LOG::logline(">> [rescue] sweep=%u kept=%u failGone=%u failUnknown=%u",
                             g_evictSweepNo, nKeptByParent, nRescueGone, nRescueUnknown);
            }
            }
            g_gcAccum.kept += (double)nKeptByParent;
            // Entries the detach scan CLIMBED (not evicted). Reported unconditionally in [gc]
            // because the [evict] line only prints on a non-zero sweep: the first cut of the rule
            // silently climbed nothing at all (stale-eye distance filter), and a counter that only
            // appears once the rule works cannot show you that it doesn't.
            g_gcAccum.detach += (double)nDetachChecked;
            // Parent-climb probe (every sweep while the graph verdict is active). countMs = wall time
            // of the full-cache climb; if it ever spikes this IS the freeze. vtBad = dangling/freed
            // parents the vtable guard rejected (the health of the whole premise — a large number
            // means the raw pointer climb was chasing dead memory). depthCap = chains that never
            // reached a known root within kMaxParentDepth (garbage-chain smell). runaway = watchdog
            // tripped this sweep.
            if (g_evictByParentChain && !cellGrid) {
                LOG::logline(">> [evict-climb] sweep=%u entries=%zu countMs=%.2f maxDepth=%u vtBad=%u depthCap=%u runaway=%d trusted=%d walked=%d",
                             g_evictSweepNo, g_cache.size(), climbCountMs,
                             climb.maxDepth, climb.vtBad, climb.depthCap,
                             (int)climbRunaway, (int)graphTrusted, walkedThisFrame ? 1 : 0);
            }
        }
        const double tEvict = gcNowMs();

        // [gc] heartbeat: per-phase walk cost, averaged over the window. Always on —
        // this walk sits on the dense-city serial frame chain.
        g_gcAccum.sky   += tSky - tLand;
        g_gcAccum.evict += tEvict - tSky;
        if (++g_gcAccum.n >= kGcHeartbeatFrames) {
            const double n = (double)g_gcAccum.n;
            LOG::logline(">> [gc] %llu frames avg: walk=%.2f (obj=%.2f pick=%.2f land=%.2f sky=%.2f evict=%.2f) entries=%zu visited=%.0f gateSkip=%.0f live=%.0f cap=%.1f kept/sweep=%.0f detach/sweep=%.0f%s gateR=%.0f",
                         (unsigned long long)g_gcAccum.n,
                         (g_gcAccum.obj + g_gcAccum.pick + g_gcAccum.land + g_gcAccum.sky + g_gcAccum.evict) / n,
                         g_gcAccum.obj / n, g_gcAccum.pick / n, g_gcAccum.land / n,
                         g_gcAccum.sky / n, g_gcAccum.evict / n, g_cache.size(),
                         g_gcAccum.visited / n, g_gcAccum.gateSkip / n,
                         g_gcAccum.live / n, g_gcAccum.cap / n,
                         g_gcAccum.kept * kEvictSweepInterval / n,
                         g_gcAccum.detach * kEvictSweepInterval / n,
                         g_gateThisFrame ? " gate=ON" : "", g_gateRadius);
            g_gcAccum = GcAccum{};

            // Probe-GI emissive census (Step 0 of "inject missing emissives"): the near cache's
            // emitting shapes, which pgi captures never draw (MW's near set is out of them). emitter
            // = material emissive, emissive-routed vertex colour, or a glow map. fixture = paired
            // with its own light (the light carries its energy: stays out). Split by world bound
            // radius (<32 / <96 / <256 / >=256), blend, GitD switch variant, and stale = not visited
            // in the last 300 frames (out of the frustum since, or an inactive switch child).
            {
                uint32_t nEmit = 0, nMat = 0, nVcol = 0, nGlow = 0, nFix = 0, nBlend = 0, nSwitch = 0;
                uint32_t nStale = 0, nNear = 0, bins[4] = {};
                for (const auto& kv : g_cache) {
                    const CachedGeometry& e = kv.second;
                    if (e.isSkinned || e.isSky || e.isLandscape) { continue; }
                    const float em = std::max(e.matEmissive[0], std::max(e.matEmissive[1], e.matEmissive[2]));
                    const bool mat  = em > 0.02f;
                    const bool vcol = e.hasVertexColor && e.vColSource == 1;
                    const bool glow = e.glowTextureName != nullptr;
                    if (!(mat || vcol || glow)) { continue; }
                    if (e.emissiveGroup != 0) { ++nFix; continue; }
                    ++nEmit;
                    if (mat)  { ++nMat; }
                    if (vcol) { ++nVcol; }
                    if (glow) { ++nGlow; }
                    if (e.blendEnable) { ++nBlend; }
                    if (e.switchOwner) { ++nSwitch; }
                    if (g_frame - e.lastFrame > 300) { ++nStale; }
                    const float* w = e.worldTransformD3D;
                    const float s = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
                    const float r = e.boundsRadius * s;
                    ++bins[r < 32.0f ? 0 : (r < 96.0f ? 1 : (r < 256.0f ? 2 : 3))];
                    const float dx = w[12] - g_gateEye[0], dy = w[13] - g_gateEye[1];
                    if (dx * dx + dy * dy < 8192.0f * 8192.0f) { ++nNear; }
                }
                LOG::logline(">> [pgi-emis] near census: %u emitters (mat %u, vcol %u, glow %u; blend %u, "
                             "switch %u, stale %u, <8192u %u) | r <32: %u, <96: %u, <256: %u, >=256: %u "
                             "| %u light fixtures excluded | entries=%zu",
                             nEmit, nMat, nVcol, nGlow, nBlend, nSwitch, nStale, nNear,
                             bins[0], bins[1], bins[2], bins[3], nFix, g_cache.size());
            }
        }

        if (Configuration.LogDistantPipeline) {
            static uint64_t s_lastLog = 0;
            if (g_frame - s_lastLog >= 1800) {
                uint32_t skinnedCount = 0, namedTexCount = 0, nullTexCount = 0, nullNameCount = 0;
                uint32_t mirroredCount = 0;
                // Terrain (isLandscape) characterization: how the splat passes land
                // in the cache. landOpaque = base layers (no blend), landAlphaTest,
                // landBlend = alpha-splat layers (separate trishapes if >0 here).
                // landVCol = carry vertex colours. Samples a few texture names.
                uint32_t landCount = 0, landOpaque = 0, landAlphaTest = 0, landBlend = 0, landVCol = 0;
                const char* landTexA = nullptr; const char* landTexB = nullptr;
                for (const auto& kv : g_cache) {
                    // Hysteresis-kept far entries may outlive their cell (NI string
                    // pointers dangle after unload) — characterize recent entries only.
                    // (<=1: on live frames this frame's stamps happen after this dump.)
                    if (g_frame - kv.second.lastFrame > 1) continue;
                    if (kv.second.isSkinned) ++skinnedCount;
                    if (kv.second.mirrored) ++mirroredCount;
                    if (kv.second.d3dTexture && kv.second.textureName) ++namedTexCount;
                    else if (!kv.second.d3dTexture) ++nullTexCount;
                    else ++nullNameCount;
                    if (kv.second.isLandscape) {
                        ++landCount;
                        if (kv.second.blendEnable) ++landBlend;
                        else if (kv.second.alphaTest) ++landAlphaTest;
                        else ++landOpaque;
                        if (kv.second.hasVertexColor) ++landVCol;
                        if (kv.second.textureName) {
                            if (!landTexA) landTexA = kv.second.textureName;
                            else if (!landTexB && kv.second.textureName != landTexA) landTexB = kv.second.textureName;
                        }
                    }
                }
                size_t nameMapSize = 0, namePoolSize = 0;
                {   // written by the produce worker — an unlocked .size() on a rehashing map is
                    // the same UB this map was just fixed for; a diagnostic must not reintroduce it.
                    std::lock_guard<std::mutex> lk(g_texNameMx);
                    nameMapSize = g_textureNameMap.size();
                    namePoolSize = g_texNamePool.size();
                }
                LOG::logline("-- [GEOM CACHE] frame=%llu cached=%zu skinned=%u named=%u nulltex=%u nullname=%u mapSize=%zu names=%zu uploads/interval=%llu",
                    g_frame, g_cache.size(), skinnedCount, namedTexCount, nullTexCount, nullNameCount, nameMapSize, namePoolSize, g_uploadedInterval);
                LOG::logline("-- [GEOM CACHE] nullbone hits/interval=%u parts/interval=%u sampleTex=%s mirrored=%u",
                    g_nullBoneHitsInterval, g_nullBonePartsInterval,
                    g_nullBoneSampleTex ? g_nullBoneSampleTex : "(none)", mirroredCount);
                LOG::logline("-- [GEOM CACHE] landscape=%u opaque=%u alphatest=%u blend=%u vcol=%u texA=%s texB=%s",
                    landCount, landOpaque, landAlphaTest, landBlend, landVCol,
                    landTexA ? landTexA : "(none)", landTexB ? landTexB : "(none)");
                g_uploadedInterval = 0;
                g_nullBoneHitsInterval = 0;
                g_nullBonePartsInterval = 0;
                g_nullBoneSampleTex = nullptr;
                s_lastLog = g_frame;
            }
        }
    }

    const std::unordered_map<uint32_t, CachedGeometry>& cache() {
        return g_cache;
    }

    const std::unordered_set<uint32_t>& moverCandidates() {
        return g_moverCandidates;
    }

    const std::unordered_set<uint32_t>& portalRoleKeys() {
        return g_portalRoleKeys;
    }

    const std::vector<uint32_t>& nearStaticCasters() {
        return g_nearStaticCasters;
    }

    const std::vector<uint32_t>& nearAlphaCasters() {
        return g_nearAlphaCasters;
    }

    const std::unordered_set<uint32_t>& skyKeys() {
        return g_skyKeys;
    }

    const std::unordered_set<uint32_t>& fpKeys() {
        return g_fpKeys;
    }

    bool offViewBodyFrame(float pos[3], float fwd[2], float shoulder[2][3]) {
        std::memcpy(shoulder, g_offViewShoulder, sizeof g_offViewShoulder);
        for (int i = 0; i < 3; ++i) { pos[i] = g_offViewBodyAt[i]; }
        fwd[0] = g_offViewBodyAt[3]; fwd[1] = g_offViewBodyAt[4];
        return g_offViewBodyKnown;
    }
    const std::vector<uint32_t>& offViewBodyKeys() {
        return g_offViewBodyKeys;
    }

    uint32_t framesSinceEvictSweep() {
        return (uint32_t)(g_frame - g_lastSweepFrame);
    }

    bool attachedNow(uint32_t key) {
        // Asymmetric on purpose: only a CONFIRMED detach/disable answers false. Every ambiguous
        // state (no roots yet, no stored ref, depth cap) answers true, because the caller's
        // response to false is "stop drawing this" — that must never be reachable by a guess.
        if (!g_objRoot) return true;
        auto rit = g_geomRefs.find(key);
        if (rit == g_geomRefs.end() || !rit->second.get()) return true;
        NI::Node* p = rit->second.get()->parentNode;
        if (!p) return false;                   // detached outright — unambiguous
        ClimbCounters cc;                       // per-call; the sweep owns the reported ones
        return climbParents(p, MWBridge::get()->getArmCameraRoot(), cc) != 1;
    }

    void setCaptureBudget(int budget) {
        g_captureBudget   = budget;
        g_captureDeferred = 0;
    }

    uint32_t captureDeferredLastBuild() {
        return g_captureDeferred;
    }

    std::uint64_t heldRefs(void* dh, bool fill, std::vector<HeldRef>& out) {
        if (fill) out.clear();
        std::uint64_t sig = 1469598103934665603ull;   // FNV-1a over the set's identity
        auto mix = [&sig](std::uint64_t v) { sig = (sig ^ v) * 1099511628211ull; };
        if (!dh) return 0;
        for (std::size_t i = 0; i < DataHandlerView::EXT_CELL_DATA_COUNT; ++i) {
            void* ecd = DataHandlerView::exteriorCellData(dh, i);
            if (!DataHandlerView::exteriorCellLoaded(ecd)) continue;
            void* cell = DataHandlerView::exteriorCellRecord(ecd);
            const int gx = DataHandlerView::cellExteriorGridX(cell);
            const int gy = DataHandlerView::cellExteriorGridY(cell);
            mix((std::uint64_t)(std::uintptr_t)cell);
            NI::Node* roots[2] = { DataHandlerView::cellStaticObjectsRoot(cell),
                                   DataHandlerView::cellPickObjectsRoot(cell) };
            for (NI::Node* root : roots) {
                if (!root) continue;
                const auto count = root->children.getEndIndex();
                mix((std::uint64_t)(std::uintptr_t)root ^ ((std::uint64_t)count << 32));
                if (!fill) continue;
                for (size_t c = 0; c < count; ++c) {
                    NI::AVObject* ref = root->children.at(c).get();
                    if (!ref) continue;
                    const auto& t = ref->localTranslate;
                    out.push_back({ t.x, t.y, t.z, gx, gy });
                }
            }
        }
        return sig;
    }

    void describeKey(uint32_t key, char* buf, size_t n) {
        if (!buf || n == 0) return;
        buf[0] = '\0';
        auto* geom = reinterpret_cast<NI::AVObject*>(key);
        if (!geom) return;
        // The whole parent chain, printed shape-first: the reference is named somewhere in the
        // middle and its depth differs by root, so print every level rather than guess one.
        size_t used = 0;
        int depth = 0;
        for (const NI::AVObject* a = geom; a && depth < 12 && used + 2 < n; a = a->parentNode, ++depth) {
            const char* nm = a->getName();
            // [C] = app-culled, [MRK] = editor-marker string extra data on this hop.
            const int w = snprintf(buf + used, n - used, "%s%s%s%s", depth ? " <- " : "", nm ? nm : "?",
                                   a->getAppCulled() ? "[C]" : "", a->hasStringDataWithValue("MRK") ? "[MRK]" : "");
            if (w < 0) break;
            used += (size_t)w;
        }
        if (used + 2 < n) {
            const auto& t = geom->worldTransform.translation;
            snprintf(buf + used, n - used, "  world=(%.0f,%.0f,%.0f) r=%.0f",
                     t.x, t.y, t.z, geom->worldBoundRadius);
        }
    }

    uint32_t liveCaptureCount() {
        return g_liveCaptureThisFrame;
    }

    const void* fpParticleVerts(uint32_t& countOut) {
        countOut = (uint32_t)g_fpPartVerts.size();
        return g_fpPartVerts.data();
    }
    const void* fpParticleIndices(uint32_t& countOut) {
        countOut = (uint32_t)g_fpPartIndices.size();
        return g_fpPartIndices.data();
    }
    const std::vector<FPParticleRec>& fpParticleRecs() {
        return g_fpPartRecs;
    }

    // LIVE emissive level (dev panel). Applied HERE and not folded into kEmissiveFlux, and the
    // difference is the whole reason it exists: emissiveGain is computed ONCE per cache entry
    // (computeEmissiveGain, alongside the VB upload), so a constant change needs a rebuild AND a
    // full cache re-walk before a single fixture moves. This function runs at draw-list build, every
    // frame, for every emissive draw — so a multiplier here is live, and the calibration can be
    // found on a screen in one session instead of across N rebuilds.
    //
    // 1.0 ships, which with the measured area_ref puts the reference paper lantern at k_eff = 2.2 —
    // the value the LDR-era constant was always aiming at and never reached. **2.05 reaches the
    // measured k_ref of 4.5**, i.e. the value the model was fitted to and that HDR now makes
    // expressible; that is the number to try first.
    //
    // ⚠ IT WILL MOVE THE EXPOSURE SERVO, and in a lantern-lit interior that is the dominant effect
    // rather than a side effect. Measured on hdrdump/mge_0000.exr (a blue glass lantern on a desk):
    // the lantern is **69.1% of the frame's total light energy in 0.23% of its area**. Multiply it and
    // a frame-MEAN meter follows it almost exclusively — at x6.4 it becomes ~96% of the reading, the
    // servo drops E from 7.26 to ~1.5, and the ROOM goes ~5x darker on screen while the lantern looks
    // unchanged. The fix is the meter, not this knob: g_expStat = 1 (p90) so a 0.23%-area source
    // cannot dominate. The host now defaults to p90 for exactly this reason.
    float g_emissiveScale = 1.0f;

    // ⚠ CEILING ON k_eff, AND IT EXISTS BECAUSE flux/area DOUBLE-COUNTS THE FLUX.
    //
    // The model divides a light's flux by ONE shape's area. That is right for a fixture that is one
    // emissive surface (a paper lantern: a single shape, area 1883.5, k_eff 2.2). It is wrong the
    // moment a fixture has SEVERAL emissive shapes sharing one light, because each of them then
    // claims the FULL flux and divides it by its own — smaller — area. Measured on
    // `light_de_lantern_02.nif`, which has **8 emissive shapes** off one blue light:
    //
    //     glass panels   area 159.1  -> k_eff  26.0
    //     flame billboard area 10.3  -> k_eff 402.0     <-- the same flux, 1/15th the area
    //
    // The flux is emitted once and counted eight times, and the SMALLEST shape wins hardest. That is
    // the whole of "the glass lantern has no business going nuclear" (user, 2026-08-18): the measured
    // peak was 1212 in blue, ~550x the paper lantern it is calibrated against.
    //
    // A second, independent reason the small end is untrustworthy: MW's flame is a BILLBOARD standing
    // in for a volume, so its triangle area is not an emitting area at all. Below some size the mesh
    // stops being a measurement of the emitter and the division stops meaning anything. So this is
    // equivalently an AREA FLOOR (area >= kEmissiveFlux/cap), which is the more honest reading of it.
    //
    // The real fix is to share one light's flux across the shapes that claim it, which needs a
    // group-by-light pass over the cache — a bigger change than a clamp, and one that wants its own
    // A/B. This ceiling is the honest interim: it bounds the artefact without pretending the model is
    // right, and it is LIVE so the bound can be found on a screen.
    //
    // ⚠⚠ HUE-PRESERVING BY CONSTRUCTION — it scales all three channels by ONE factor. Clamping
    // channels independently is the "hot cream" bug from the LDR era verbatim: a saturated light has
    // R:G:B far from 1:1:1, per-channel clipping snaps the ratio toward 1, and an orange lantern
    // reads as hot cream. The cap is taken on the MAX component (MW light colours have a max channel
    // near 1, so max(gain) ~= k_eff) and applied as a scalar.
    //
    // ⚠ **DEFAULT 0 (OFF) — THE CEILING WAS A BAND-AID AND THE FIXTURE GROUPING RETIRED IT.**
    //
    // It shipped at 32 for one build, to bound a lantern reaching 1069 in blue. That was the wrong
    // level to fix it at, twice over:
    //   1. The 1069 was a COMPOSITE of ~8 stacked alpha-blended glass layers, and a per-DRAW clamp
    //      cannot bound a sum of draws. It reduced the peak without addressing the cause.
    //   2. The cause was flux DOUBLE-COUNTING, now fixed properly by grouping the area over a
    //      fixture's pieces (see EmisGroup). The glass shade fell 26.05 -> 3.26 k_eff on its own,
    //      measured across pieces=1..8 in the [emissive] log, with no clamp involved.
    //
    // With the real bug gone, the ceiling only suppressed CORRECT behaviour, and the flame is where
    // that showed: its k_eff is 402.89 and the cap was shipping 32 — a 12.6x suppression of exactly
    // the emitter that is supposed to be the brightest thing in the room ("flames are not that high
    // though" — user, 2026-08-18). A flame legitimately earns a huge k_eff: pieces=1, area 10.3, and
    // it is a genuinely small intense emitter. That is the model working, not failing.
    //
    // Kept as a SAFETY VALVE rather than deleted: if a mod ships a one-triangle emissive sliver with a
    // light inside it, flux/area will hand it a five-figure k_eff, and this is the one-slider answer.
    // Reach for it only after checking `grpArea`/`pieces` in the log — if pieces is 1 where the fixture
    // plainly has many, the grouping is what is broken and clamping would hide it again.
    float g_emissiveMaxK = 0.0f;

    bool g_emissivePhysical = true;

    // ⚠ THIS RETURNS THE GAIN, NOT THE PRODUCT, AND THAT IS THE WHOLE POINT.
    //
    // It used to return `matEmissive * gain` and the callers shipped it in the wire's matEmissive
    // lane. That lane is an AUTHORED colour: the host's opaque.vert/multimap.vert push it through
    // decodeAuthored() (srgbToLinear), because MW's material bytes are display-referred and their
    // partner in the very next multiply — the base texel — is decoded by the sampler. srgbToLinear
    // is unclamped above 1.0, so smuggling a RATIO through it exponentiated the ratio:
    //
    //     gain 2.11 -> 5.61    3.18 -> 14.7    14.30 -> 526    25.95 -> 2189    401.31 -> 1.56e6
    //
    // That is the "nuclear" glass lantern, measured at 1069 in a linear EXR dump: 2189 x its blue
    // albedo. The grouping fix looked dramatic for the same reason — dropping the gain 25.95 -> 3.18
    // (7x) dropped delivered radiance 2189 -> 14.7 (149x), because it was moving down a 2.4-power
    // curve, not a linear one.
    //
    // The other half: on vColSource 1 (SRC_EMISSIVE) the emissive IS the vertex colour, and every
    // paired frag reads In.Color.rgb and never touches MatEmissive — so for candle and torch flames
    // the product was computed, shipped, and then discarded. Two bugs pulling opposite ways, which
    // is exactly the contrast that showed up in play: lanterns nuclear, flames dead.
    //
    // So the ratio now travels in its own wire lane (DrawItemWire::emissiveGain) and the VERT
    // applies it after the decode, to whichever source vColSource selected. The authored
    // matEmissive keeps its own lane and its own decode — the data is there, so it is used.
    void emissiveForDraw(const CachedGeometry& e, float* outGain) {
        float g0 = e.emissiveGain[0], g1 = e.emissiveGain[1], g2 = e.emissiveGain[2];
        const float cap = g_emissiveMaxK;
        if (cap > 0.0f) {
            const float peak = (g0 > g1) ? ((g0 > g2) ? g0 : g2) : ((g1 > g2) ? g1 : g2);
            if (peak > cap) {
                const float k = cap / peak;   // ONE factor, all three channels — see above
                g0 *= k; g1 *= k; g2 *= k;
            }
        }
        const float s = g_emissiveScale;
        const bool  ph = g_emissivePhysical;
        outGain[0] = g0 * s * (ph ? e.emissivePhys[0] : 1.0f);
        outGain[1] = g1 * s * (ph ? e.emissivePhys[1] : 1.0f);
        outGain[2] = g2 * s * (ph ? e.emissivePhys[2] : 1.0f);
    }

    uint64_t currentFrame() {
        return g_frame;
    }

    void takeEvictedKeys(std::vector<uint32_t>& out) {
        out.clear();
        out.swap(g_evictedKeys);   // move-out + leave g_evictedKeys empty for the next sweep
    }

    void armPostLoadWalk() {
        // Cell kind from a LIVE engine read, not the per-frame g_captureInteriorCell snapshot: the
        // arm runs on the produce path (checkCellEpochAndPurge), which in park-and-fire mode can
        // fire before this frame's onFrameReady has refreshed that snapshot.
        g_postLoadInterior = !MWBridge::get()->IsExterior();
        g_postPurgeCaptureFrames = g_postLoadInterior ? kPostPurgeCaptureFrames
                                                      : kPostLoadWalkFramesExterior;
        g_postLoadFramesArmed   = g_postPurgeCaptureFrames;
        g_walkPending.store(true);
        g_postLoadFramesUsed    = 0;
        g_postLoadCacheAtArm    = (uint32_t)g_cache.size();
        g_postLoadCapturesAtArm = g_captureTotal;
        g_postLoadScoped        = false;
        g_scopedCellsLast       = 0;
        g_scopedFullFallback    = 0;
        g_scopedRootExtra       = 0;
        g_winDone.clear();
        g_winCursor             = nullptr;
        g_winUnitsWalked        = 0;
        g_winRecheck            = 0;
    }

    void armCrossingWalk(int oldGridX, int oldGridY) {
        static int s_scopedOn = -1;   // MGE_SCOPED_WALK=0: a crossing gets the full window, as before P2
        if (s_scopedOn < 0) {
            char e[16];
            s_scopedOn = 1;
            if (GetEnvironmentVariableA("MGE_SCOPED_WALK", e, sizeof(e)) > 0) {
                s_scopedOn = std::strtoul(e, nullptr, 10) != 0 ? 1 : 0;
            }
            LOG::logline(">> [postload-walk] crossing scope %s (MGE_SCOPED_WALK=0 = walk the whole grid)",
                         s_scopedOn ? "ON" : "OFF");
        }
        // A window still open was armed by a load or an earlier crossing, and its cells are not all
        // resident yet: the old centre's 3x3 is not a safe "already covered" set, so stay full.
        const bool windowOpen = g_postPurgeCaptureFrames > 0;
        armPostLoadWalk();
        if (s_scopedOn && !windowOpen && !g_postLoadInterior) {
            g_postLoadScoped = true;
            g_scopeOldGX = oldGridX;
            g_scopeOldGY = oldGridY;
        }
    }

    void purgeAll() {
        // A cell teardown (load door, teleport, save load) destroys the whole scene graph, but the
        // cache is keyed on shape ADDRESSES and knows nothing about it — so every entry survives into
        // the new cell as a corpse. They were then still being emitted for a frame before the age
        // sweep caught them: the one-frame flash of the OLD cell's objects and NPCs on a transition.
        //
        // Drop the lot. Every key goes through the SAME eviction channel the age sweep uses, so the
        // Forge feed releases the matching host mesh slots (and their shadow-caster records) instead
        // of leaving them ghosting host-side. Everything still present in the new cell is re-captured
        // lazily on first sight — cell changes already re-upload, so this costs nothing that the
        // transition wasn't paying anyway.
        //
        // Note this is a CORRECTNESS fix, not a safety one: the g_geomRefs strong refs are what make
        // a stale key safe to touch. That ordering matters — it means a MISSED purge (the cell-change
        // signal is a heuristic) degrades to a harmless ghost rather than to a use-after-free.
        for (auto& kv : g_cache) {
            g_evictedKeys.push_back(kv.first);
            releaseEntry(kv.second);
        }
        g_cache.clear();
        // ⚠ THE FIXTURE GROUPS GO WITH THE CACHE. Every EmisGroup's members are keys into g_cache, so
        // once it is empty every group is empty by definition — and leaving them behind was the
        // interior<->exterior crash: the next fixture whose (light address, texture) hashed onto a
        // surviving group re-derived it, writing three floats through each dead member. Light
        // addresses recycle across a cell teardown and texture names are interned, so that collision
        // is ordinary, not exotic. It also left every group's `area` counting corpses, which would
        // have made re-captured fixtures permanently dim even without the crash.
        g_emisGroups.clear();
        g_moverCandidates.clear();   // whole cache dropped → no derived membership survives
        g_fogMapPins.clear();        // the fog-map effects the dropped entries pinned (CachedGeometry::fogMap)
        g_skyKeys.clear();
        g_fpKeys.clear();
        g_switchKeys.clear();        // switchOwner points at engine nodes this purge invalidates
        g_visKeys.clear();           // visOwner likewise
        g_portalRoleKeys.clear();    // portalOwner is a TES3 reference this purge invalidates
        g_glowKeys.clear();          // undo list for entries this purge just dropped
        g_glowTint.clear();          // keyed on engine nodes this purge invalidates
        g_enchantGlowTex = nullptr;  // engine NiSourceTexture; refreshEnchantGlow re-reads it
        g_nearStaticCasters.clear(); // stale snapshot (find-guarded anyway); rebuilt next sweep
        g_nearAlphaCasters.clear();
        g_geomRefs.clear();   // NI::Pointer dtors → DecRef every shape we were pinning
        g_sourceMemo.clear(); // likewise the source data/skin it pins
        // This purge is a cell transition → the new cell repopulates view-limited, so force a short
        // window of full-cell capture (see onFrameReady). Armed AFTER the clear so the window's
        // cache=/captures= baseline is the empty cache it actually starts from.
        armPostLoadWalk();
    }

    // ---- Keep the last exterior across an interior hop (see g_parked) -----------------------------

    uint32_t releaseParked(const char* why) {
        if (g_parked.empty()) return 0;
        // The purge's channel: the Forge feed resolves each key to its host slot and releases it.
        // The caller drains BEFORE anything can re-capture, and the pins drop only here, so no
        // released address can have been handed to a new shape yet.
        for (auto& kv : g_parked) {
            g_evictedKeys.push_back(kv.first);
            releaseEntry(kv.second);
        }
        const uint32_t n = (uint32_t)g_parked.size();
        g_parked.clear();
        g_parkedGroups.clear();
        g_parkedRefs.clear();   // NI::Pointer dtors → DecRef every parked shape
        LOG::logline(">> [park] released=%u (%s)", n, why);
        return n;
    }

    uint32_t parkExterior(const float eye[3]) {
        releaseParked("replaced");   // one parked exterior at a time (never expected to fire)
        // Fixture groups first, while every member still resolves: a group whose members are ALL
        // parked waits with them. A group shared with an entry that stays (never seen; a sky or FP
        // piece would have to share a light and texture with world geometry) loses its parked
        // members instead, and those re-derive their gain on the way out (see restoreParked).
        for (auto it = g_emisGroups.begin(); it != g_emisGroups.end(); ) {
            bool allParked = !it->second.members.empty();
            for (uint32_t k : it->second.members) {
                auto cit = g_cache.find(k);
                if (cit == g_cache.end()) continue;   // dead member: emisRederive drops it anyway
                const auto& e = cit->second;
                if (e.homeInteriorCell || e.isSky || e.isFP) { allParked = false; break; }
            }
            if (allParked) {
                g_parkedGroups.emplace(it->first, std::move(it->second));
                it = g_emisGroups.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = g_cache.begin(); it != g_cache.end(); ) {
            auto& e = it->second;
            if (e.homeInteriorCell || e.isSky || e.isFP || e.isProto) { ++it; continue; }
            if (e.emissiveGroup && !g_parkedGroups.count(e.emissiveGroup)) {
                emisUngroup(it->first, e);
                e.emisOwnRetry = 60;   // re-derive against the exterior's lights on the way out
            }
            auto rit = g_geomRefs.find(it->first);
            if (rit != g_geomRefs.end()) {
                g_parkedRefs.emplace(it->first, std::move(rit->second));
                g_geomRefs.erase(rit);
            }
            g_parked.emplace(it->first, std::move(e));
            it = g_cache.erase(it);
        }
        g_parkEye[0] = eye[0]; g_parkEye[1] = eye[1]; g_parkEye[2] = eye[2];
        g_parkResighted = 0;
        LOG::logline(">> [park] parked=%u groups=%u at (%.0f,%.0f,%.0f)", (unsigned)g_parked.size(),
                     (unsigned)g_parkedGroups.size(), eye[0], eye[1], eye[2]);
        return (uint32_t)g_parked.size();
    }

    uint32_t restoreParked(void* dataHandler, const float eye[3]) {
        if (g_parked.empty()) return 0;
        const float dx = eye[0] - g_parkEye[0], dy = eye[1] - g_parkEye[1], dz = eye[2] - g_parkEye[2];
        const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!dataHandler || dist > kParkRestoreDist) {
            releaseParked("different exterior");
            return 0;
        }
        // Validate against the CURRENT roots (onFrameReady may not have re-read them yet this frame).
        // A shape MW did not reattach — a save load in between tore the exterior down, or the object
        // left the world — fails the same parent climb the sweep uses and is released right here,
        // before it can draw a single frame as a ghost.
        g_objRoot  = MGE::DataHandlerView::worldObjectRoot(dataHandler);
        g_pickRoot = MGE::DataHandlerView::worldPickObjectRoot(dataHandler);
        g_landRoot = MGE::DataHandlerView::worldLandscapeRoot(dataHandler);
        NI::Node* const armRoot = MWBridge::get()->getArmCameraRoot();
        for (auto& kv : g_parkedGroups) g_emisGroups.emplace(kv.first, std::move(kv.second));
        g_parkedGroups.clear();
        ClimbCounters climb;
        uint32_t restored = 0, dropped = 0, renamed = 0;
        // Two passes: every survivor is back in g_cache BEFORE any dropped entry leaves its group,
        // because emisUngroup re-derives the group through g_cache and would otherwise discard
        // survivors that simply had not been moved back yet.
        for (auto it = g_parked.begin(); it != g_parked.end(); ) {
            const uint32_t key = it->first;
            auto rit = g_parkedRefs.find(key);
            NI::TriBasedGeometry* geom = (rit != g_parkedRefs.end()) ? rit->second.get() : nullptr;
            int verdict = 1;
            if (geom && g_objRoot) {
                NI::Node* p = geom->parentNode;
                verdict = p ? climbParents(p, armRoot, climb) : 1;
            }
            if (verdict != 0) { ++it; continue; }   // second pass
            CachedGeometry& dst = g_cache[key];
            dst = std::move(it->second);
            dst.lastFrame = g_frame - 1;   // young, but not "seen this frame"
            if (refreshTextureNames(dst, geom)) { ++renamed; }
            g_geomRefs[key] = std::move(rit->second);
            g_parkedRefs.erase(rit);
            updateDerivedMembership(key, dst);
            ++restored;
            it = g_parked.erase(it);
        }
        g_parkDropped.clear();
        for (auto& kv : g_parked) {
            emisUngroup(kv.first, kv.second);   // out of its (restored) group before the entry dies
            releaseEntry(kv.second);
            g_evictedKeys.push_back(kv.first);
            g_parkDropped.push_back(kv.first);
            if (dropped < 6) {
                auto rit = g_parkedRefs.find(kv.first);
                const NI::TriBasedGeometry* g = (rit != g_parkedRefs.end()) ? rit->second.get() : nullptr;
                const char* nm = g ? g->getName() : nullptr;
                LOG::logline(">> [park] released '%s' parent=%p skinned=%d live=%d pick=%d",
                             (nm && *nm) ? nm : "?", g ? (void*)g->parentNode : nullptr,
                             (int)kv.second.isSkinned, (int)kv.second.isLive, (int)kv.second.isPickRoot);
            }
            ++dropped;
        }
        // The dropped pins go now. Their keys are queued in g_evictedKeys, and the caller drains
        // them to their old host slots before this frame's build can capture anything.
        g_parked.clear();
        g_parkedRefs.clear();
        // Re-arm so the window's cache=/captures= baseline is the restored cache. With the grid
        // already resident it captures ~nothing, and its forced sweeps rebuild the caster sets.
        armPostLoadWalk();
        LOG::logline(">> [park] restored=%u released=%u resighted=%u new textures=%u (dist=%.0f vtBad=%u disabled=%u depthCap=%u)",
                     restored, dropped, g_parkResighted, renamed, dist, climb.vtBad, climb.disabled, climb.depthCap);
        g_parkResighted = 0;
        return restored;
    }

    // A rigid entry's per-frame pose: world transform (billboards facing the camera), its exact twin,
    // the move stamp and the mirror flag — shared by ensureLive and snapshotMoverPoses.
    static void refreshRigidPose(CachedGeometry& e, NI::TriBasedGeometry* geom) {
        float newTransform[16];
        buildD3DTransform(newTransform, geom);
        if (e.billboard) faceBillboard(newTransform, geom);
        if (memcmp(newTransform, e.worldTransformD3D, sizeof(newTransform)) != 0) {
            memcpy(e.worldTransformD3D, newTransform, sizeof(newTransform));
            ExactPos::worldT(geom, e.worldT);   // captureWorld's twin, on change only
            e.dynamicHint = 4;
            e.lastMoveFrame = g_frame;
            e.mirrored = computeMirrored(e);
        } else if (e.dynamicHint > 0) {
            --e.dynamicHint;
        }
    }

    // The actor parts the produce refreshed LAST frame (ensureLive appends them, worker side; main reads and
    // clears them in snapshotMoverPoses with the worker idle). Walking g_moverCandidates instead meant ~6000
    // hash lookups to keep ~1000 (doors, activators, multimap statics): 0.7 of the snapshot's 1.09 ms.
    static std::vector<uint32_t> g_poseKeys;

    uint32_t snapshotMoverPoses() {
        if (!g_device) return 0;
        MGE_ZoneScopedN("GeomCache:snapshotMoverPoses");
        uint32_t n = 0;
        // Actors only (their bones and the parts riding them are what MW's animation rewrites; every mover
        // candidate would be ~6000 entries, 2.75 ms on main), and only those the produce used last frame
        // (drawn, or fed as near offscreen casters). A part first seen this frame reads live once.
        for (const uint32_t key : g_poseKeys) {
            auto it = g_cache.find(key);
            if (it == g_cache.end()) continue;   // evicted since
            CachedGeometry& e = it->second;
            if (e.poseFrame == g_frame) continue;
            // Cached => g_geomRefs holds an engine reference: the shape is alive (ensureLive's rule).
            auto* geom = reinterpret_cast<NI::TriBasedGeometry*>(key);
            auto* data = geom->getModelData().get();
            if (!data || data != e.dataPtr) continue;                                         // swapped: worker re-captures
            NI::SkinInstance* si = geom->skinInstance.get();
            NI::SkinData*     sd = si ? si->skinData.get() : nullptr;
            const bool sk = (si && sd && si->bones);
            if (sk != e.isSkinned) continue;                                                  // reclassify: worker
            // A revision change is VERTEX data: neither the rigid world transform (uploadEntry writes none) nor
            // the bone palette (si->bones x sd->boneData, which buildSkinnedVB reads from the same sd) depends
            // on it. And it is the case that matters: a lip-synced FACE morphs its vertices every frame it
            // talks, so its revision moves every frame (the face kept shaking while neck and hair, snapped,
            // were still). Only a skinned <-> rigid switch (above) goes back to the worker's live read.
            if (sk && sd->numBones > kMaxBones) continue;   // buildSkinnedVB will mark it unsupported
            if (sk) {
                if (!e.skinnedUnsupported) buildBonePalette(e, geom, si, sd);
                captureWorld(e, geom);
                e.dynamicHint = 4;
                e.mirrored = computeMirrored(e);
            } else {
                refreshRigidPose(e, geom);
            }
            e.poseFrame = g_frame;
            ++n;
        }
        g_poseKeys.clear();
        return n;
    }

    const CachedGeometry* ensureLive(uint32_t key) {
        if (!g_device) return nullptr;
        auto* geom = reinterpret_cast<NI::TriBasedGeometry*>(key);

        auto it = g_cache.find(key);
        if (it != g_cache.end() && it->second.lastFrame == g_frame) {
            return &it->second;     // already fresh (full walk ran, or a duplicate key)
        }

        // The deref below is only sound for two kinds of key, and both are covered:
        //   - ALREADY CACHED  → g_geomRefs holds an engine reference, so the shape cannot have been
        //                       freed, however long ago it was last seen and wherever it is now.
        //   - FIRST SIGHT     → the caller passed a key from THIS frame's classify set (live by
        //                       construction; foldVisibleKeys() is consume-once for exactly that
        //                       reason), so it is alive right now and the lazy capture below takes
        //                       the ref before anyone can deref it again.
        // Never hand this function a raw key from any other source.
        auto* data = geom->getModelData().get();
        if (!data) return nullptr;

        if (it != g_cache.end() && it->second.dataPtr != data) {
            // A live setModelData swap (the address itself can no longer be recycled onto a new
            // shape — g_geomRefs pins it — but the DATA behind it can still be replaced).
            emisUngroup(key, it->second);   // out of its fixture group first — this entry is about to die
            releaseEntry(it->second);
            g_cache.erase(it);
            g_geomRefs.erase(key);   // key leaving the cache → drop the engine ref
            g_moverCandidates.erase(key);   // stale entry gone; re-capture below re-adds if applicable
            g_skyKeys.erase(key);
            g_fpKeys.erase(key);
            g_switchKeys.erase(key);
            g_visKeys.erase(key);
            g_portalRoleKeys.erase(key);
            it = g_cache.end();
        }

        if (it == g_cache.end()) {
            // Lazy capture on first sight. Classify the leaf by climbing to its root so
            // isPickRoot/isLandscape (and landscape's forced single-UV upload) come out
            // exactly as the walk would have set them. The classify set covers the whole
            // world-camera scene — leaves OUTSIDE the walk's three roots (engine water
            // plane, shadow receivers, ...) were never cached by the walk and must not
            // be captured here either.
            bool isLand = false, isPick = false, inDomain = false;
            for (NI::AVObject* a = geom->parentNode; a; a = a->parentNode) {
                if (a == g_landRoot) { isLand = true; inDomain = true; break; }
                if (a == g_pickRoot) { isPick = true; inDomain = true; break; }
                if (a == g_objRoot)  { inDomain = true; break; }
            }
            if (!inDomain) return nullptr;
            // First-sight capture budget: bound how many lazy captures one build loop may do —
            // a reveal burst of new keys otherwise lands whole in a single frame's build.
            // Deferred keys are NOT lost: the classify visible set regenerates every frame, so
            // the key re-arrives and captures next frame (natural carry-over). Placed AFTER the
            // domain climb so out-of-domain keys never consume budget, and only on this
            // first-sight branch — the refresh path below is correctness and is never gated.
            if (g_captureBudget == 0) {
                ++g_captureDeferred;
                return nullptr;
            }
            if (g_captureBudget > 0) --g_captureBudget;
            g_walkingLandscape = isLand;
            g_walkingPick = isPick;
            visitGeometry(geom, false);
            g_walkingLandscape = false;
            g_walkingPick = false;
            ++g_liveCaptureThisFrame;
            it = g_cache.find(key);
            return (it != g_cache.end()) ? &it->second : nullptr;
        }

        // Refresh the per-frame-varying fields the draw paths read — transform, bone
        // palette, mirrored — plus the revision-gated re-extract/re-upload. This is the
        // walk's existing-entry path, run only for keys the engine actually drew.
        auto& e = it->second;
        e.lastFrame = g_frame;
        ++g_liveRefreshThisFrame;
        // The main thread already took this entry's pose at the frame start (snapshotMoverPoses): the
        // live nodes may since be MW's NEXT frame. A revision change below re-extracts and then
        // re-reads live (a snapshot is never taken for a changed revision).
        bool posed = (e.poseFrame == g_frame);

        NI::SkinInstance* si = geom->skinInstance.get();
        NI::SkinData*     sd = si ? si->skinData.get() : nullptr;
        const bool sk = (si && sd && si->bones);
        // Only a re-extract/re-upload can change the mover classification (skin state, blend,
        // multimap maps) — a plain pose refresh cannot. Track it so the membership update stays
        // off the hot per-visible-key path unless something actually reclassified.
        bool reclassified = false;
        if (sk) {
            const bool wasSkinned = e.isSkinned;
            if (data->revisionID != e.revisionID || !e.isSkinned) {
                MGE_ZoneScopedN("GeomCache:live.skinRebuild");
                extractMaterial(e, geom);
                buildSkinnedVB(e, geom, data, si, sd);
                reclassified = true;
                if (!wasSkinned) posed = false;   // rigid -> skinned: no snapped palette exists
            } else if (e.texAnimated) {
                // Flip book on a SKINNED part (12-05, pc_auroran's chest): the rigid branch below
                // refreshes it; this branch never did, so the creature froze on its capture frame.
                refreshAnimatedTexture(e, geom);
            }
            if (!posed) {
                if (!e.skinnedUnsupported) buildBonePalette(e, geom, si, sd);
                captureWorld(e, geom);
                e.dynamicHint = 4;
                e.mirrored = computeMirrored(e);
            }
        } else {
            if (data->revisionID != e.revisionID || e.isSkinned) {
                if (e.isSkinned) posed = false;   // skinned -> rigid reclassify; a rigid re-upload keeps the snapped pose
                MGE_ZoneScopedN("GeomCache:live.reupload");
                g_walkingLandscape = e.isLandscape;   // landscape re-upload keeps single-UV
                extractMaterial(e, geom);
                uploadEntry(e, geom, data, key);
                g_walkingLandscape = false;
                reclassified = true;
            } else if (e.texAnimated) {
                // Flip book, same rule as the walk's cached branch. This copy is the one that
                // matters in normal play: under the Forge seam the refresh WALK does not run, so
                // ensureLive off the engine-classified visible set is the only per-frame visit a
                // cached shape gets.
                refreshAnimatedTexture(e, geom);
            }
            if (!posed) refreshRigidPose(e, geom);
        }
        // Animated material, same rule as the walk's cached branch — and, as with the flip book,
        // THIS is the copy that matters in normal play: under the Forge seam the refresh walk does
        // not run, so ensureLive off the engine-classified visible set is the only per-frame visit
        // a cached shape gets.
        if (e.matAnimated) refreshAnimatedMaterial(e, geom);
        if (reclassified) updateDerivedMembership(key, e);
        if ((e.isSkinned && !e.skinnedUnsupported) || e.isActorPart) {   // next frame's snapshot
            if (g_poseKeys.size() >= 16384u) g_poseKeys.clear();   // serial modes never snapshot (nothing races there)
            g_poseKeys.push_back(key);
        }
        return &e;
    }

    void ensureFullWalk() {
        if (g_walkRanFrame == g_frame) return;
        if (!g_device || !g_objRoot) return;
        // This frame's resumable window walk stopped at its budget, so a caller that needs every
        // entry fresh (the frustum fallback) gets the full REFRESH, but no captures: unbudgeted, it
        // would take the rest of the cell in one frame, which is what the budget exists to prevent.
        // The old window took its whole walk under the budget, so this matches it.
        if (g_winDeferFrame == g_frame) {
            const int      savedBudget   = g_windowCaptureBudget;
            const uint32_t savedDeferred = g_windowCaptureDeferred;
            g_windowCaptureBudget = 0;
            runRefreshWalks();
            g_windowCaptureBudget   = savedBudget;
            g_windowCaptureDeferred = savedDeferred;
            return;
        }
        runRefreshWalks();
    }

    // FP0: recursive stamp over a live subtree, deliberately IGNORING appCulled (the
    // caller marks a subtree the engine just culled). Stamps only entries that already
    // exist in the cache — no capture, no NI data derefs beyond the child arrays.
    // FP2 A0 probe helpers. Re-finds the bones by name every sample instead of keeping pointers: an
    // equipment change rebuilds body parts under the skeleton, and a diagnostic must not be the
    // thing that dereferences a freed node.
    static NI::AVObject* findNodeNamed(NI::AVObject* av, const char* name, int depth) {
        if (!av || depth > 64) return nullptr;
        const char* n = av->getName();
        if (n && _stricmp(n, name) == 0) return av;
        if (!av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) return nullptr;
        auto* node = static_cast<NI::Node*>(av);
        const auto count = node->children.getEndIndex();
        for (size_t i = 0; i < count; ++i) {
            if (auto* hit = findNodeNamed(node->children.at(i).get(), name, depth + 1)) return hit;
        }
        return nullptr;
    }

    static void fp2ProbeSample(NI::AVObject* root, bool is3rd, const char* anim) {
        static const char* const kBones[] = { "Bip01 L Hand", "Bip01 R Hand", "Bip01 L Foot", "Bip01 Head" };
        constexpr int kN = sizeof(kBones) / sizeof(kBones[0]);
        static float    s_prev[kN][3] = {};
        static bool     s_have[kN] = {};
        static float    s_maxMove[kN] = {};
        static uint32_t s_found = 0, s_frames = 0;
        static int      s_pov = -1;
        const int pov = is3rd ? 3 : 1;
        if (pov != s_pov) {   // a POV switch starts a fresh window: never mix the two in one line
            s_pov = pov;
            std::memset(s_have, 0, sizeof(s_have));
            std::memset(s_maxMove, 0, sizeof(s_maxMove));
            s_found = s_frames = 0;
        }
        if (!root) return;
        const NI::Point3& rt = root->worldTransform.translation;
        for (int b = 0; b < kN; ++b) {
            NI::AVObject* bone = findNodeNamed(root, kBones[b]);
            if (!bone) { s_have[b] = false; continue; }
            ++s_found;
            const NI::Point3& t = bone->worldTransform.translation;
            const float rel[3] = { t.x - rt.x, t.y - rt.y, t.z - rt.z };
            if (s_have[b]) {
                const float dx = rel[0] - s_prev[b][0], dy = rel[1] - s_prev[b][1], dz = rel[2] - s_prev[b][2];
                s_maxMove[b] = std::max(s_maxMove[b], std::sqrt(dx * dx + dy * dy + dz * dz));
            }
            std::memcpy(s_prev[b], rel, sizeof(rel));
            s_have[b] = true;
        }
        // MW's per-layer animation clocks (AnimationData::timing[3] @0x58, TES3AnimationData.h): if
        // they advance in 1st person while the bones stay put, only the keyframe APPLY stopped, and
        // FP2 can evaluate the keyframe manager (@0x2C0) at those times itself, as driveHeadMorphs does.
        static float s_t0[3] = {};
        float t[3] = {};
        int   animIs3p = -1;   // -1 = no attachment
        if (anim) {
            std::memcpy(t, anim + 0x58, sizeof(t));
            animIs3p = (*(const void* const*)anim == (const void*)root) ? 1 : 0;
        }
        if (s_frames == 0) { std::memcpy(s_t0, t, sizeof(t)); }
        if (++s_frames >= 120) {
            LOG::logline("[fp2-probe] pov=%d frames=%u bonesFound=%u maxMove/frame (u): LHand=%.3f RHand=%.3f LFoot=%.3f Head=%.3f rootCulled=%d"
                         " | anim=%p is3pBody=%d mgr=%p timing %.3f,%.3f,%.3f -> %.3f,%.3f,%.3f",
                         pov, s_frames, s_found, s_maxMove[0], s_maxMove[1], s_maxMove[2], s_maxMove[3],
                         root->getAppCulled() ? 1 : 0,
                         (const void*)anim, animIs3p, anim ? *(const void* const*)(anim + 0x2C0) : nullptr,
                         s_t0[0], s_t0[1], s_t0[2], t[0], t[1], t[2]);
            std::memset(s_maxMove, 0, sizeof(s_maxMove));
            s_found = s_frames = 0;
        }
    }

    static uint32_t stampSuppressed(NI::AVObject* av) {
        if (!av) return 0;
        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom)) {
            auto it = g_cache.find(reinterpret_cast<uint32_t>(av));
            if (it != g_cache.end()) {
                it->second.suppressedFrame = g_frame;
                return 1;
            }
            return 0;
        }
        uint32_t n = 0;
        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
            auto* node = static_cast<NI::Node*>(av);
            const auto count = node->children.getEndIndex();
            for (size_t i = 0; i < count; ++i) {
                n += stampSuppressed(node->children.at(i).get());
            }
        }
        return n;
    }

    // Twin of stampSuppressed, writing playerFrame. Same contract (existing entries only, no
    // capture, no derefs past the child arrays) and deliberately appCull-blind for the same
    // reason: a drawn weapon and a body part are both "the player" whether or not the engine
    // happens to be showing them this frame.
    static uint32_t stampPlayer(NI::AVObject* av) {
        if (!av) return 0;
        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiTriBasedGeom)) {
            auto it = g_cache.find(reinterpret_cast<uint32_t>(av));
            if (it != g_cache.end()) {
                it->second.playerFrame = g_frame;
                return 1;
            }
            return 0;
        }
        uint32_t n = 0;
        if (av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
            auto* node = static_cast<NI::Node*>(av);
            const auto count = node->children.getEndIndex();
            for (size_t i = 0; i < count; ++i) {
                n += stampPlayer(node->children.at(i).get());
            }
        }
        return n;
    }

    // MW-ONLY-UI: drive the engine's world-root appCulled flags to `level` (0..3, see the ladder
    // at the call site). Idempotent — re-asserted every frame because the engine rewrites its own
    // cull state on cell/POV changes — and it only ever clears flags it set itself, so a level
    // drop or a gate release restores MW exactly.
    //
    // MUST be restorable: these roots are shared with MW's OTHER render targets (local map, and
    // anything else drawn off the back buffer). Leaving them culled past the main view would draw
    // an empty local map, which is why restoreWorldSuppression() runs at the UI transition and
    // again at Present rather than trusting one call site.
    void applyWorldSuppression(int mask) {
        if (mask == g_worldSuppressApplied) return;
        // Roots are re-read per frame in onFrameReady; nulls just mean "nothing to do".
        if (g_landRoot) g_landRoot->setAppCulled((mask & kSuppressLand) != 0);
        if (g_pickRoot) g_pickRoot->setAppCulled((mask & kSuppressPick) != 0);
        if (g_objRoot)  g_objRoot->setAppCulled((mask & kSuppressObjects) != 0);
        g_worldSuppressApplied = mask;
    }

    void restoreWorldSuppression() {
        applyWorldSuppression(0);
    }

    void cullMapRoot(bool cull) {
        if (void* wc = MGE::WorldControllerView::worldController()) {
            auto* root = *reinterpret_cast<NI::AVObject**>(static_cast<char*>(wc) + MGE::WorldControllerView::OFF_mapRenderTargetRoot);
            if (root) { root->setAppCulled(cull); }
        }
    }

    int worldSuppressionApplied() {
        return g_worldSuppressApplied;
    }

    uint32_t markSubtreeSuppressed(void* avObject) {
        return stampSuppressed(static_cast<NI::AVObject*>(avObject));
    }

    uint32_t markSubtreePlayer(void* avObject) {
        return stampPlayer(static_cast<NI::AVObject*>(avObject));
    }

    static void playerNodeOrigin(NI::Node* node, double out[3]) {
        if (ExactPos::on(ExactPos::kRigid)) {
            ExactPos::worldT(node, out);
            return;
        }
        const NI::Point3& t = node->worldTransform.translation;
        out[0] = t.x; out[1] = t.y; out[2] = t.z;
    }

    bool playerRootOrigin(double out[3]) {
        auto* node = MWBridge::get()->getPlayer3rdPersonNode();
        if (!node) return false;
        playerNodeOrigin(node, out);
        return true;
    }

    bool playerRootXform(double t[3], float m[9]) {
        // ONE read of the node. This runs on the produce worker while the main thread owns the
        // scene graph: it used to call playerRootOrigin() (read #1, non-null) and then re-read the
        // node (read #2) — a load / cell change / body swap between the two returned null and the
        // scale read below faulted at [0x70] (crash 2026-11-19, buildOnlyBody -> buildFPFrame).
        auto* node = MWBridge::get()->getPlayer3rdPersonNode();
        if (!node) return false;
        playerNodeOrigin(node, t);
        // Same layout as buildD3DFromTransform's upper 3x3 (pos*M rows = s * R^T).
        const float s = node->worldTransform.scale;
        const auto& R = node->worldTransform.rotation;
        m[0] = s * R.m0.x; m[1] = s * R.m1.x; m[2] = s * R.m2.x;
        m[3] = s * R.m0.y; m[4] = s * R.m1.y; m[5] = s * R.m2.y;
        m[6] = s * R.m0.z; m[7] = s * R.m1.z; m[8] = s * R.m2.z;
        return true;
    }

    void fogMapRead(const void* fx, float rows[2][4], unsigned& clamp, const char*& texture) {
        const auto* te = static_cast<const NI::TextureEffect*>(fx);
        const float* m = &te->unknown_0xD8.m0.x;
        const float* t = &te->unknnown_0xFC.x;
        for (int r = 0; r < 2; ++r) {
            rows[r][0] = m[3 * r]; rows[r][1] = m[3 * r + 1]; rows[r][2] = m[3 * r + 2]; rows[r][3] = t[r];
        }
        clamp   = (unsigned)te->unknown_0x110 & 3u;
        texture = (te->sourceTexture && te->sourceTexture->fileName) ? te->sourceTexture->fileName : nullptr;
    }

    const char* enchantGlowTexture() {
        return g_enchantGlowTex;
    }

    int enchantGlowBook(const char* const*& out, uint32_t& generation) {
        out = g_enchantBook.data();
        generation = g_enchantBookGen;
        return (int)g_enchantBook.size();
    }

    int buildMoonDrawList(void* moonRoot, MoonShapeDraw out[2]) {
        return buildMoonDrawListImpl(static_cast<NI::Node*>(moonRoot), out);
    }

    bool readMoon(void* moon, MoonState& out) {
        out = MoonState{};
        out.phase = -1;
        if (!moon) { return false; }
        const auto* b = static_cast<const unsigned char*>(moon);
        auto* root = *reinterpret_cast<NI::Node* const*>(b + 0x0);
        auto* disc = *reinterpret_cast<NI::Node* const*>(b + 0x4);
        NI::Node* sky = MGE::WorldControllerView::sgSkyRoot();
        if (!root || !sky) { return false; }
        out.phase = *reinterpret_cast<const int*>(b + 0x4C);
        out.red   = b[0x4A] != 0;
        const NI::AVObject* src = disc ? static_cast<const NI::AVObject*>(disc) : root;
        const float dx = src->worldBoundOrigin.x - sky->worldTransform.translation.x;
        const float dy = src->worldBoundOrigin.y - sky->worldTransform.translation.y;
        const float dz = src->worldBoundOrigin.z - sky->worldTransform.translation.z;
        const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!(len > 1.0e-3f)) { return false; }
        out.dir[0] = dx / len; out.dir[1] = dy / len; out.dir[2] = dz / len;
        out.shown = !root->getAppCulled() && !(disc && disc->getAppCulled());
        return true;
    }

    const char* resolveTextureName(IDirect3DTexture9* tex) {
        if (!tex) return nullptr;
        // Called from MAIN (captureAlphaDraw) against a map the produce worker writes — see the
        // g_texNameMx comment. The returned pointer is into the intern pool, which is never
        // erased, so it stays valid after the lock is dropped.
        std::lock_guard<std::mutex> lk(g_texNameMx);
        auto it = g_textureNameMap.find(tex);
        return (it != g_textureNameMap.end()) ? it->second : nullptr;
    }

    int weatherTextureKind(const char* name) {
        if (!name) { return 0; }
        std::lock_guard<std::mutex> lk(g_texNameMx);
        auto it = g_weatherTexKind.find(name);
        return (it != g_weatherTexKind.end()) ? it->second : 0;
    }

    // FIRST-SIGHT KEYS MUST OUTLIVE THE BUILD THAT READS THEM (AutoZip stress, 2026-09-30: AV at
    // ensureLive's `geom->getModelData()`, 138 cell changes in). ensureLive derefs a first-sight key
    // on the promise that it came from THIS frame's classify, so it is alive. But the produce worker
    // runs the build asynchronously and is drained only at the NEXT frame's BeginScene(0) — after
    // Morrowind's between-frame update, where Lua timers, scripts and cell changes free shapes. A
    // first-sight build after a load runs 50-100 ms, long enough to straddle a teleport. Cached keys
    // were always safe (g_geomRefs holds an engine ref); first-sight keys had nothing.
    //
    // So the classify set is referenced for exactly as long as a build can read it: pinned on MAIN
    // when the classify hands it over, adopted by the worker job that consumes it at kick, and let go
    // on MAIN once that job has been waited — every NI refcount touch on the main thread. A shape MW
    // unloads meanwhile stays alive (detached) until then and is freed here instead. Pins never
    // adopted (inline modes consume the set synchronously; a late callback's set is never built)
    // are let go at the next classify, when no build can still be reading them.
    namespace {
        std::vector<NI::Pointer<NI::Object>> g_visiblePinsPending;   // MAIN only
        std::vector<NI::Pointer<NI::Object>> g_visiblePinsHeld;      // MAIN only; owned by the job in flight
    }

    void pinVisibleShapes(void* const* shapes, int count) {
        g_visiblePinsPending.clear();
        g_visiblePinsPending.reserve((size_t)std::max(count, 0));
        for (int i = 0; i < count; ++i) {
            if (shapes[i]) { g_visiblePinsPending.emplace_back(static_cast<NI::Object*>(shapes[i])); }
        }
    }

    void adoptVisiblePins() {
        if (g_visiblePinsPending.empty()) { return; }
        if (g_visiblePinsHeld.empty()) {
            g_visiblePinsHeld.swap(g_visiblePinsPending);
        } else {
            for (auto& p : g_visiblePinsPending) { g_visiblePinsHeld.push_back(std::move(p)); }
            g_visiblePinsPending.clear();
        }
    }

    void releaseAdoptedPins() { g_visiblePinsHeld.clear(); }

    void noteActorsUnloaded() { g_actorListStale = true; }
    void setLoadBoost(bool on) { g_loadBoost.store(on); }
    bool postLoadWalkPending() { return g_walkPending.load(); }

    void takeDroppedTextureNames(std::vector<const char*>& out) {
        out.clear();
        std::lock_guard<std::mutex> lk(g_texNameMx);
        out.swap(g_texNamesDropped);
    }

    bool textureNameLive(const char* interned) {
        std::lock_guard<std::mutex> lk(g_texNameMx);
        return g_texNameLive.count(interned) != 0;
    }

}
