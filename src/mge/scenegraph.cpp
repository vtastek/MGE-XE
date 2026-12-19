// MGE-side consumer prelude — defines SE_IS_MGE / MWSE_NO_CUSTOM_ALLOC and
// pulls the prelude SharedSE headers expect. Force-included via the vcxproj
// on SharedSE-compiled TUs as well, so compile flags stay consistent across
// every translation unit that touches NI types.
#include "mge_se_prelude.h"

// SharedSE NI types.
#include "NIAVObject.h"
#include "NINode.h"
#include "NILight.h"
#include "NIPointLight.h"
#include "NIDirectionalLight.h"
#include "NIRTTIDefines.h"

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>

#include "configuration.h"
#include "datahandler_view.h"
#include "exactpos.h"
#include "mwbridge.h"
#include "scenegraph.h"
#include "distantland.h"                 // DistantLand::mwWorldSuppress (MW-ONLY-UI root cull)
#include "scenegraph_geometry_cache.h"   // kSuppress* bits
#include "support/detachingthread.h"
#include "support/log.h"
#include "ipc/geomwire.h"          // G3: fixtureIdHash / quatFromRotation / packQuatSmallest3
#include "mge_tracy.h"

namespace MGE::SceneGraph {

    namespace {
        // Bridge state.
        void*    g_dataHandler   = nullptr;
        uint64_t g_frameRevision = 0;

        //
        // Public output buffers — consumers read these. Worker swaps them
        // atomically under g_snapshotMtx; sync rebuild writes directly.
        //
        std::vector<PointLight>       g_pointLights;
        std::vector<DirectionalLight> g_directionalLights;

        //
        // Worker write buffers. Worker writes into these while walking;
        // on completion, swaps with the public buffers under
        // g_snapshotMtx. Empty / unused in sync mode.
        //
        std::vector<PointLight>       g_pointLightsW;
        std::vector<DirectionalLight> g_directionalLightsW;

        //
        // Last-walked snapshot (sync mode only). Used for the byte-compare
        // change-detection that gates frameRevision bumps. Async mode
        // always bumps revision per walk — see rebuildAsync().
        //
        std::vector<PointLight>       g_lastWalkedLights;
        std::vector<DirectionalLight> g_lastWalkedDirectionalLights;

        //
        // Walk targets — set by the rebuild dispatcher, read by walk()
        // during recursion. Single-thread-by-construction: the thread
        // running walk() sets these immediately before invoking it and
        // reads them through the recursion. Sync rebuild sets them on
        // main; async worker sets them on the worker. No concurrent
        // access from any other thread.
        //
        std::vector<PointLight>*       gw_pointLights       = nullptr;
        std::vector<DirectionalLight>* gw_directionalLights = nullptr;

        //
        // Snapshot lock. Always taken (uncontended in sync mode, briefly
        // contended in async mode). Held by:
        //   - worker during the publish swap (~microseconds)
        //   - sync rebuild during its writes (~hundreds of microseconds,
        //     irrelevant since the only "consumer" on the same thread is
        //     past the lock by then)
        //   - consumers via SnapshotReadLock RAII helper, for the duration
        //     of their reads of pointLights() / directionalLights()
        //     (~microseconds typical)
        //
        std::mutex g_snapshotMtx;

        //
        // Worker thread infrastructure. Lazy-spawned on first signal
        // when UseAsyncSceneGraphWalk is on; stays parked on the
        // condvar otherwise. Never explicitly joined: at process exit it
        // DETACHES (a plain joinable std::thread std::terminates in the
        // static destructors, support/detachingthread.h).
        //
        DetachingThread         g_workerThread;
        std::mutex              g_workerSignalMtx;
        std::condition_variable g_workerCv;
        int                     g_workerPending = 0;     // collapsed walk requests
        // Walk generations: g_sigGen counts signals (under g_workerSignalMtx); g_doneGen is the newest
        // signal whose walk has PUBLISHED (under g_snapshotMtx, notified on g_doneCv).
        uint64_t                g_sigGen  = 0;
        uint64_t                g_doneGen = 0;
        std::condition_variable g_doneCv;
        bool                    g_workerStop    = false; // never set today
        bool                    g_workerStarted = false; // lazy-init flag

        //
        // Walk-cost instrumentation. Cumulative since process start.
        // Periodic dump every 1800 walks (~30 sec at 60 FPS).
        //
        LARGE_INTEGER       g_qpcFreq         = {};
        unsigned long long  g_walks           = 0;
        unsigned long long  g_walksTotalNs    = 0;
        unsigned long long  g_walksWithChange = 0;
        unsigned long long  g_lastReportWalks = 0;

        //
        // Extraction helpers — pure POD copies from NI memory.
        //

        PointLight extractPointLight(const NI::PointLight* pl) {
            PointLight out{};

            out.worldPos[0] = pl->worldTransform.translation.x;
            out.worldPos[1] = pl->worldTransform.translation.y;
            out.worldPos[2] = pl->worldTransform.translation.z;
            ExactPos::worldT(pl, out.worldPosExact);

            const float dimmer = pl->dimmer;
            out.diffuse[0] = pl->diffuse.r * dimmer;
            out.diffuse[1] = pl->diffuse.g * dimmer;
            out.diffuse[2] = pl->diffuse.b * dimmer;

            out.falloff[0] = pl->constantAttenuation;
            out.falloff[1] = pl->linearAttenuation;
            out.falloff[2] = pl->quadraticAttenuation;

            out.radius = pl->specular.r;

            // Fixture classification for shadow-slot priority: a real ESM-placed light carries its
            // editor id; runtime-injected fill (window/ambient daylight fakes) is NAMELESS — that
            // distinction is the gate's whole intent. The old light*/torch*/furn* PREFIX test
            // encoded vanilla naming only: Tamriel_Data / mod interiors name lights TR_m2_light_*,
            // AB_light@_* etc., so entire modded cells classified as non-fixture and the host's
            // hard fixture gate zeroed every shadow slot (valid=0, no shadows anywhere).
            const char* nm = pl->getName();
            out.fixture = (nm != nullptr && nm[0] != '\0');

            // P2: stable per-frame identity key. Downstream tracking recycles it when a freed
            // NiLight's address is reused (frame-gap + teleport guards in buildLightList).
            out.source = pl;

            // G3 fixture gobo key. The OWNING REFERENCE, not the NiLight: its base object names the
            // fixture (fixtures.data is keyed by LIGH id) and its scene node carries the model->world
            // rotation the gobo was baked in — the light itself may hang off a rotated AttachLight.
            // SharedSE keeps TES3::Reference opaque, so the fields are read at the MWSE-documented
            // offsets, as referenceLiveKind does (MWSE TES3Object.h / TES3Reference.h):
            //   Reference: sceneNode @ 0x10, baseObject @ 0x28; BaseObject: objectType @ 0x4;
            //   PhysicalObject: objectID (char*) @ 0x2C.
            // A carried torch resolves to its ACTOR and a spell light to no reference: no key, no gobo.
            out.goboIdHash = 0; out.goboRot = 0;
            out.ownerRef = nullptr; out.ownerBase = nullptr;
            if (const void* ref = pl->getTes3Reference(true)) {
                const char* r = static_cast<const char*>(ref);
                const char* base = *reinterpret_cast<const char* const*>(r + 0x28);
                const auto* node = *reinterpret_cast<const NI::Node* const*>(r + 0x10);
                out.ownerRef = ref; out.ownerBase = base;
                if (base && node && *reinterpret_cast<const uint32_t*>(base + 0x4) == 'HGIL' /*LIGH*/) {
                    const char* id = *reinterpret_cast<const char* const*>(base + 0x2C);
                    if (id && id[0]) {
                        const auto& M = node->worldTransform.rotation;   // world = M * v, rows m0..m2
                        const float R[3][3] = { { M.m0.x, M.m0.y, M.m0.z },
                                                { M.m1.x, M.m1.y, M.m1.z },
                                                { M.m2.x, M.m2.y, M.m2.z } };
                        float q[4];
                        IPC::quatFromRotation(R, q);
                        out.goboIdHash = IPC::fixtureIdHash(id);
                        out.goboRot    = IPC::packQuatSmallest3(q);
                    }
                }
            }
            return out;
        }

        DirectionalLight extractDirectionalLight(const NI::DirectionalLight* dl) {
            DirectionalLight out{};

            const auto& M = dl->worldTransform.rotation;
            const auto& d = dl->direction;
            out.worldDir[0] = M.m0.x * d.x + M.m0.y * d.y + M.m0.z * d.z;
            out.worldDir[1] = M.m1.x * d.x + M.m1.y * d.y + M.m1.z * d.z;
            out.worldDir[2] = M.m2.x * d.x + M.m2.y * d.y + M.m2.z * d.z;

            const float dimmer = dl->dimmer;
            out.diffuse[0] = dl->diffuse.r * dimmer;
            out.diffuse[1] = dl->diffuse.g * dimmer;
            out.diffuse[2] = dl->diffuse.b * dimmer;

            out.ambient[0] = dl->ambient.r;
            out.ambient[1] = dl->ambient.g;
            out.ambient[2] = dl->ambient.b;
            return out;
        }

        //
        // Recursive scene-graph descent. Reads from gw_* destination
        // pointers set by the rebuild dispatcher. Skips AppCulled
        // subtrees.
        //
        // Walk diagnostics (12-19 docks fly-in: 148 lights after a load, 134 after flying in): lights
        // the two filters below dropped this walk. Written by the walk's thread, read after it.
        unsigned gw_rejZeroRadius = 0, gw_rejUnattached = 0, gw_keptOwned = 0;

        // Does the light's reference still OWN it (its Light attachment points at this NiLight)? MWSE layout
        // (TES3Reference.h / TES3Attachment.h): Reference::attachments @ 0x44, a singly linked list of
        // { type @ 0x0, next @ 0x4, data @ 0x8 } ending at null or INVALID_ATTACHMENT (0x3F800000); type 2 =
        // Light, whose data is a LightAttachmentNode with the NiLight pointer @ 0x0.
        // deleteDynamicLightAttachment removes exactly this, so it tells "switched off" from "not yet
        // attached to the nodes it lights", which affectedNodes cannot: after a FLY-IN MW leaves lights of
        // cells loaded on the way with no affected nodes (docks 12-19: 14 of 148), though they are live.
        bool ownedByReference(const NI::PointLight* pl) {
            const void* ref = pl->getTes3Reference(true);
            if (!ref) return false;
            const char* a = *reinterpret_cast<const char* const*>(static_cast<const char*>(ref) + 0x44);
            for (int guard = 0; a && a != reinterpret_cast<const char*>(0x3F800000) && guard < 64; ++guard) {
                if (*reinterpret_cast<const int*>(a) == 2) {
                    const char* node = *reinterpret_cast<const char* const*>(a + 0x8);
                    return node && *reinterpret_cast<const void* const*>(node) == static_cast<const void*>(pl);
                }
                a = *reinterpret_cast<const char* const*>(a + 0x4);
            }
            return false;
        }
        void walk(NI::AVObject* av) {
            if (!av) return;
            if (av->getAppCulled()) return;

            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiPointLight)) {
                auto* pl = static_cast<const NI::PointLight*>(av);
                // Mirror two engine filters that drop lights vanilla
                // wouldn't render either:
                //   1. specular.r > 0 — Bethesda overload of NI::Light::
                //      specular.r as the modder-set fade radius. The
                //      engine's per-object selection at 0x4D2F40 culls
                //      lights with radius=0 from every object.
                //   2. affectedNodes non-empty — engine populates this
                //      bidirectional list when a light is attached to a
                //      reference's scene node. MWSE's
                //      tes3reference:deleteDynamicLightAttachment()
                //      clears it without detaching the NiLight, leaving
                //      logically-off lanterns visible to our walk. So an
                //      unattached light is kept when its reference still
                //      OWNS it (ownedByReference): MW leaves live lights
                //      unattached after a fly-in.
                if (pl->specular.r > 0.0f && !pl->affectedNodes.empty()) {
                    gw_pointLights->push_back(extractPointLight(pl));
                } else if (pl->specular.r > 0.0f && ownedByReference(pl)) {
                    gw_pointLights->push_back(extractPointLight(pl));   // live, MW just has not attached it yet
                    ++gw_keptOwned;
                } else if (pl->specular.r <= 0.0f) {
                    ++gw_rejZeroRadius;
                } else {
                    ++gw_rejUnattached;
                }
            }

            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiDirectionalLight)) {
                auto* dl = static_cast<const NI::DirectionalLight*>(av);
                gw_directionalLights->push_back(extractDirectionalLight(dl));
            }

            if (av->isInstanceOfType(NI::RTTIStaticPtr::NiNode)) {
                auto node = static_cast<NI::Node*>(av);
                // Iterate [0, endIndex), null-skip in walk(). NITArray is
                // sparse — filledCount counts non-null entries, but they
                // may sit at non-contiguous slots up to endIndex. Using
                // filledCount as the loop bound silently drops any light
                // whose slot index is >= filledCount.
                const auto count = node->children.getEndIndex();
                for (size_t i = 0; i < count; ++i) {
                    walk(node->children.at(i));
                }
            }
        }

        //
        // Walk into the destination buffers from the three scene roots.
        // Caller has already set gw_* targets and prepped the
        // destination vectors (cleared / swapped as needed).
        //
        // MW-ONLY-UI: descend into a root's children WITHOUT testing the root's own appCulled.
        // GeometryCache::applyWorldSuppression sets that flag on MW's world roots to stop the
        // ENGINE traversing them — but this lights walk starts AT those roots and runs on its own
        // worker thread, so it would fire after the flag went up and return an empty snapshot.
        // That is a near/point-light blackout (distant baked lights come from the host froxel
        // path, so they stay lit — the tell is "only the near lights changed").
        // Children keep their normal appCulled gating, so genuinely inactive subtrees still skip.
        void walkRootBypassCull(NI::Node* root) {
            if (!root) return;
            const auto count = root->children.getEndIndex();
            for (size_t i = 0; i < count; ++i) {
                walk(root->children.at(i));
            }
        }

        void runWalk() {
            NI::Node* objRoot  = MGE::DataHandlerView::worldObjectRoot(g_dataHandler);
            NI::Node* pickRoot = MGE::DataHandlerView::worldPickObjectRoot(g_dataHandler);
            // Bypass ONLY the flags we set ourselves (level 2 covers pick, 3 covers objects), so
            // with suppression off this is bit-for-bit the old walk and a genuine engine cull of
            // a root is still honoured.
            //
            // Test the REQUESTED level, not the applied one: this walk runs on its own worker
            // thread and can fire at any point in the frame — before the flags go up, or after
            // Present has cleared them. The requested level is the only value stable across the
            // whole frame, so it is the only one that gives a race-free answer.
            const int suppressed = DistantLand::mwWorldSuppress;
            if (suppressed & MGE::GeometryCache::kSuppressObjects) walkRootBypassCull(objRoot);
            else                                                   walk(objRoot);
            if (suppressed & MGE::GeometryCache::kSuppressPick)     walkRootBypassCull(pickRoot);
            else                                                    walk(pickRoot);
            // Magic-light coverage: projectile/spell/VFX point lights hang under
            // worldRoot siblings the two walks above never visit (a fireball's
            // NiPointLight rides its projectile node under WorldProjectileRoot;
            // WorldSpellRoot/WorldVFXRoot likewise). Walk every remaining sibling
            // except the landscape root (large subtree, never carries lights).
            // walk()'s AppCulled gate keeps inactive subtrees (precipitation
            // roots) free.
            if (objRoot && objRoot->parentNode) {
                NI::Node* worldRoot = objRoot->parentNode;
                NI::Node* landRoot  = MGE::DataHandlerView::worldLandscapeRoot(g_dataHandler);
                const auto count = worldRoot->children.getEndIndex();
                for (size_t i = 0; i < count; ++i) {
                    NI::AVObject* c = worldRoot->children.at(i);
                    if (!c || c == objRoot || c == pickRoot || c == landRoot) continue;
                    walk(c);
                }
            }
            // sgSunlight is a sibling root of the two NiNodes — the
            // global directional light. The walk's NiDirectionalLight
            // RTTI arm pushes it into gw_directionalLights.
            if (auto sun = MGE::DataHandlerView::sgSunlight(g_dataHandler)) {
                walk(reinterpret_cast<NI::AVObject*>(sun));
            }
            // Carried-light coverage in first person: the engine appCulls the player's
            // WHOLE 3rd-person sceneNode on the 3rd→1st switch (MWSE TES3Reference.cpp:369),
            // and a held torch/lantern's NiPointLight is attached UNDER it (the body's
            // "AttachLight" node — the light attachment is per-REFERENCE, and the actor
            // reference's sceneNode is the 3rd-person body). walk()'s appCull gate would
            // drop it, so the carried light stops lighting the world exactly while it's in
            // your hand. Bypass ONLY the body root's flag and walk its children — inner
            // nodes still honour their own flags, a NiLight has one parent so nothing the
            // main walks saw can repeat, and in 3rd person the body isn't appCulled (the
            // objRoot walk already covered it), so this runs only when needed.
            if (NI::Node* body = MWBridge::get()->getPlayer3rdPersonNode()) {
                // The player's carried light rides the camera and moves every frame, so tag it: the
                // host forces its shadow slot to re-render dynamically each frame instead of caching a
                // baked tile that would detach under slow rotation, and the Forge feed rebuilds it from
                // the body root it bakes the body against (+ the fire-time park-lag delta), so light
                // and body never drift a frame apart.
                double rootT[3];
                const bool haveRoot = MGE::GeometryCache::playerRootOrigin(rootT);
                const auto& R = body->worldTransform.rotation;
                const float s = body->worldTransform.scale;
                auto tagCarried = [&](PointLight& L) {
                    L.carried = true;
                    // Root-local position (world = T + s*R*local -> local = R^T (world - T) / s).
                    if (haveRoot && s > 0.0f) {
                        const double d0 = L.worldPosExact[0] - rootT[0];
                        const double d1 = L.worldPosExact[1] - rootT[1];
                        const double d2 = L.worldPosExact[2] - rootT[2];
                        L.carriedLocal[0] = (float)((R.m0.x * d0 + R.m1.x * d1 + R.m2.x * d2) / s);
                        L.carriedLocal[1] = (float)((R.m0.y * d0 + R.m1.y * d1 + R.m2.y * d2) / s);
                        L.carriedLocal[2] = (float)((R.m0.z * d0 + R.m1.z * d1 + R.m2.z * d2) / s);
                        L.carriedLocalValid = true;
                    }
                };
                if (!MWBridge::get()->is3rdPerson()) {
                    // 1st person: any point light discovered under the held body root is the player's.
                    const size_t before = gw_pointLights->size();
                    const auto count = body->children.getEndIndex();
                    for (size_t i = 0; i < count; ++i) {
                        walk(body->children.at(i));
                    }
                    for (size_t i = before; i < gw_pointLights->size(); ++i) {
                        tagCarried((*gw_pointLights)[i]);
                    }
                } else {
                    // 3rd person (2026-12-07): the objRoot walk already found the light, untagged, so it
                    // went down the moving-light path at its walk position — on the async snapshot a
                    // frame off the body the payload bakes — and every shadow the held candle threw on
                    // the room jittered while turning or walking backwards (the player's own shadow,
                    // moving with the light, stayed still). Tag the lights whose owning reference is the player:
                    // its scene node (Reference @ 0x10, as extractPointLight reads it) is this body.
                    for (PointLight& L : *gw_pointLights) {
                        if (!L.ownerRef) continue;
                        const auto* refNode = *reinterpret_cast<const NI::Node* const*>(static_cast<const char*>(L.ownerRef) + 0x10);
                        if (refNode == body) tagCarried(L);
                    }
                }
            }
        }

        //
        // Synchronous rebuild — runs on the main thread when async is
        // off. Writes directly to the public buffers, with the byte-
        // compare change detection that gates frameRevision bumps. Lock
        // is uncontended (only this thread touches the public buffers
        // in sync mode).
        //
        void rebuildSync() {
            std::lock_guard<std::mutex> lk(g_snapshotMtx);

            g_lastWalkedLights.swap(g_pointLights);
            g_pointLights.clear();
            g_lastWalkedDirectionalLights.swap(g_directionalLights);
            g_directionalLights.clear();

            gw_pointLights       = &g_pointLights;
            gw_directionalLights = &g_directionalLights;

            runWalk();

            const bool pointsChanged =
                g_pointLights.size() != g_lastWalkedLights.size()
                || (!g_pointLights.empty()
                    && std::memcmp(g_pointLights.data(),
                                   g_lastWalkedLights.data(),
                                   g_pointLights.size() * sizeof(PointLight)) != 0);
            const bool dirsChanged =
                g_directionalLights.size() != g_lastWalkedDirectionalLights.size()
                || (!g_directionalLights.empty()
                    && std::memcmp(g_directionalLights.data(),
                                   g_lastWalkedDirectionalLights.data(),
                                   g_directionalLights.size() * sizeof(DirectionalLight)) != 0);
            if (pointsChanged || dirsChanged) {
                ++g_frameRevision;
            }
        }

        //
        // Async rebuild — runs on the worker thread. Writes into private
        // W buffers (no lock needed during walk; no other thread reads
        // them). On completion, takes the snapshot lock and swaps W
        // buffers with public. Always bumps revision (no change
        // detection — would require extra copy or third buffer; the
        // FFE consumer's per-frame re-upload is cheaper than the copy).
        //
        void rebuildAsync(uint64_t gen) {
            MGE_ZoneScopedN("SceneGraph::rebuildAsync");
            g_pointLightsW.clear();
            g_directionalLightsW.clear();

            gw_pointLights       = &g_pointLightsW;
            gw_directionalLights = &g_directionalLightsW;
            gw_rejZeroRadius = 0; gw_rejUnattached = 0; gw_keptOwned = 0;

            runWalk();
            {
                static unsigned s_n = 0;
                if (LOG::verbose() && (++s_n % 300u) == 0u) {
                    LOG::logline("-- [SCENEGRAPH] lights walk: %zu kept (%u owned but unattached), %u dropped radius 0, %u dropped unattached + unowned",
                                 g_pointLightsW.size(), gw_keptOwned, gw_rejZeroRadius, gw_rejUnattached);
                }
            }

            {
                std::lock_guard<std::mutex> lk(g_snapshotMtx);
                g_pointLights.swap(g_pointLightsW);
                g_directionalLights.swap(g_directionalLightsW);
                ++g_frameRevision;
                g_doneGen = gen;
            }
            g_doneCv.notify_all();
        }

        void workerLoop() {
            uint64_t gen = 0;
            while (true) {
                {
                    std::unique_lock<std::mutex> lk(g_workerSignalMtx);
                    g_workerCv.wait(lk, []{
                        return g_workerStop || g_workerPending > 0;
                    });
                    if (g_workerStop) return;
                    g_workerPending = 0; // collapse multiple signals into one walk
                    gen = g_sigGen;      // this walk answers every signal up to here
                }

                if (g_qpcFreq.QuadPart == 0) QueryPerformanceFrequency(&g_qpcFreq);
                LARGE_INTEGER tsBegin, tsEnd;
                QueryPerformanceCounter(&tsBegin);

                rebuildAsync(gen);

                QueryPerformanceCounter(&tsEnd);
                const unsigned long long deltaTicks =
                    static_cast<unsigned long long>(tsEnd.QuadPart - tsBegin.QuadPart);
                const unsigned long long deltaNs =
                    (g_qpcFreq.QuadPart > 0)
                        ? deltaTicks * 1000000000ULL / static_cast<unsigned long long>(g_qpcFreq.QuadPart)
                        : 0ULL;
                ++g_walks;
                g_walksTotalNs += deltaNs;
                ++g_walksWithChange; // async always bumps revision

                if (Configuration.LogDistantPipeline && g_walks - g_lastReportWalks >= 1800) {
                    const double avgNs      = (double)g_walksTotalNs / (double)g_walks;
                    const double changeRate = 100.0 * (double)g_walksWithChange / (double)g_walks;
                    LOG::logline("-- [SCENEGRAPH async] walks=%llu totalNs=%llu (avg=%.0fns) changes=%llu (%.0f%%) lights=%zu sun=%zu",
                        g_walks, g_walksTotalNs, avgNs, g_walksWithChange, changeRate,
                        g_pointLights.size(), g_directionalLights.size());
                    g_lastReportWalks = g_walks;
                }
            }
        }

        void ensureWorker() {
            if (!g_workerStarted) {
                g_workerStarted = true;
                g_workerThread = std::thread(workerLoop);
                LOG::logline("-- [SCENEGRAPH] async worker spawned");
            }
        }

        void signalWorker() {
            {
                std::lock_guard<std::mutex> lk(g_workerSignalMtx);
                ++g_workerPending;
                ++g_sigGen;
            }
            g_workerCv.notify_one();
        }
    }

    bool waitForCurrentSnapshot(double maxMs) {
        uint64_t want;
        {
            std::lock_guard<std::mutex> lk(g_workerSignalMtx);
            if (g_sigGen == 0) { return true; }   // synchronous mode (never signalled): nothing to wait for
            want = g_sigGen;
        }
        std::unique_lock<std::mutex> lk(g_snapshotMtx);
        return g_doneCv.wait_for(lk, std::chrono::microseconds((long long)(maxMs * 1000.0)),
                                 [want] { return g_doneGen >= want; });
    }

    void* getDataHandler() {
        // Self-source from the engine global at 0x7C67E0 (the same address
        // TES3::DataHandler::get() reads on the MWSE side). Lazy: returns
        // null on early frames before the engine has constructed the
        // singleton; subsequent calls retry until the read returns
        // non-null, at which point we cache and log once.
        //
        // Previously this pointer was pushed in by MWSE through
        // MGEAPIv4::setDataHandler. MWSE dropped that ABI on the
        // sharedse-ni-unification branch (commit d2a92c596d), so we
        // resolve it ourselves to remove the cross-DLL handoff.
        if (!g_dataHandler) {
            void* dh = *reinterpret_cast<void**>(0x7C67E0);
            if (dh) {
                g_dataHandler = dh;
                LOG::logline("-- [SCENEGRAPH] DataHandler resolved from engine global 0x7C67E0: %p", dh);
            }
        }
        return g_dataHandler;
    }

    void onFrameReady() {
        MGE_ZoneScopedN("SceneGraph::onFrameReady");
        if (!getDataHandler()) return;

        if (!Configuration.UseSceneGraphSnapshot) {
            // Disabled: drop any lingering data so flipping the flag off
            // mid-session releases the snapshot promptly. Lock taken so
            // a worker spawned earlier (and still running its loop) can't
            // race against this clear.
            std::lock_guard<std::mutex> lk(g_snapshotMtx);
            if (!g_pointLights.empty() || !g_directionalLights.empty()) {
                g_pointLights.clear();
                g_lastWalkedLights.clear();
                g_directionalLights.clear();
                g_lastWalkedDirectionalLights.clear();
                g_pointLightsW.clear();
                g_directionalLightsW.clear();
                ++g_frameRevision;
            }
            return;
        }

        // Async path: signal the worker, return immediately. Walk runs
        // concurrent with engine render. Snapshot becomes available 1
        // frame stale (by next onFrameReady at the latest).
        if (Configuration.UseAsyncSceneGraphWalk) {
            ensureWorker();
            signalWorker();
            return;
        }

        // Synchronous path. Walk on the main thread; consumer reads see
        // fresh data on the same frame.
        if (g_qpcFreq.QuadPart == 0) QueryPerformanceFrequency(&g_qpcFreq);

        const uint64_t prevRev = g_frameRevision;
        LARGE_INTEGER tsBegin, tsEnd;
        QueryPerformanceCounter(&tsBegin);
        rebuildSync();
        QueryPerformanceCounter(&tsEnd);

        const unsigned long long deltaTicks =
            static_cast<unsigned long long>(tsEnd.QuadPart - tsBegin.QuadPart);
        const unsigned long long deltaNs =
            (g_qpcFreq.QuadPart > 0)
                ? deltaTicks * 1000000000ULL / static_cast<unsigned long long>(g_qpcFreq.QuadPart)
                : 0ULL;
        ++g_walks;
        g_walksTotalNs += deltaNs;
        if (g_frameRevision != prevRev) ++g_walksWithChange;

        if (Configuration.LogDistantPipeline && g_walks - g_lastReportWalks >= 1800) {
            const double avgNs      = (double)g_walksTotalNs / (double)g_walks;
            const double changeRate = 100.0 * (double)g_walksWithChange / (double)g_walks;
            LOG::logline("-- [SCENEGRAPH sync] walks=%llu totalNs=%llu (avg=%.0fns) changes=%llu (%.0f%%) lights=%zu sun=%zu",
                g_walks, g_walksTotalNs, avgNs, g_walksWithChange, changeRate,
                g_pointLights.size(), g_directionalLights.size());
            g_lastReportWalks = g_walks;
        }
    }

    const std::vector<PointLight>&        pointLights()        { return g_pointLights; }
    const std::vector<DirectionalLight>&  directionalLights()  { return g_directionalLights; }
    uint64_t                              frameRevision()      { return g_frameRevision; }
    uint64_t                              frameCount()         { return g_walks; }

    // No-op in sync mode, as the header contract promises: only the
    // async worker swaps the public vectors under g_snapshotMtx, so without it
    // there is no concurrent writer to guard against and the per-draw consumer
    // (FFE many-lights) skips the uncontended lock entirely. UseAsyncSceneGraphWalk
    // is set once at config load (gates worker spawn, line 376) and never toggled
    // at runtime, so lock/unlock observe the same value and stay paired.
    void lockSnapshot()   { if (Configuration.UseAsyncSceneGraphWalk) g_snapshotMtx.lock();   }
    void unlockSnapshot() { if (Configuration.UseAsyncSceneGraphWalk) g_snapshotMtx.unlock(); }

}
