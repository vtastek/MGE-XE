#include "ipc/dlshare.h"
#include "ipc/server.h"
#include "ipc/geomwire.h"
#include "ipc/ipcrecord.h"
#include "support/log.h"
#include "vkrender.h"
#include "forgerender.h"

#include <cassert>
#include <cstring>

namespace {
    // --- getVisibleMeshesAllRanges profiling instrumentation ---
    // Breaks the AllRanges drain into per-range quadtree walks vs the final
    // merged sort, so we know which half of the ~3.5ms client-side wait to
    // attack. Rolling average logged to mgexesHost64.log every kInterval calls
    // to avoid per-frame log spam.
    inline double msBetween(const LARGE_INTEGER& a, const LARGE_INTEGER& b) {
        static const double msPerTick = [] {
            LARGE_INTEGER f; QueryPerformanceFrequency(&f);
            return 1000.0 / static_cast<double>(f.QuadPart);
        }();
        return static_cast<double>(b.QuadPart - a.QuadPart) * msPerTick;
    }

    struct AllRangesStats {
        static constexpr int kInterval = 256;
        int samples = 0;
        double sumRange[3] = {0, 0, 0};
        double sumSort = 0;
        double sumTotal = 0;
        double maxTotal = 0;
        unsigned long long sumMeshes = 0;

        void record(const double range[3], double sortMs, double totalMs, unsigned meshes) {
            for (int i = 0; i < 3; ++i) sumRange[i] += range[i];
            sumSort += sortMs;
            sumTotal += totalMs;
            sumMeshes += meshes;
            if (totalMs > maxTotal) maxTotal = totalMs;
            if (++samples >= kInterval) {
                const double n = static_cast<double>(samples);
                LOG::logline("AllRanges avg/%d: r0=%.3f r1=%.3f r2=%.3f walk=%.3f sort=%.3f total=%.3f ms | maxTotal=%.3f | avgMeshes=%llu",
                    samples, sumRange[0] / n, sumRange[1] / n, sumRange[2] / n,
                    (sumRange[0] + sumRange[1] + sumRange[2]) / n, sumSort / n, sumTotal / n,
                    maxTotal, sumMeshes / static_cast<unsigned long long>(samples));
                samples = 0;
                sumRange[0] = sumRange[1] = sumRange[2] = 0;
                sumSort = sumTotal = maxTotal = 0;
                sumMeshes = 0;
            }
        }
    };
    AllRangesStats g_allRangesStats;

    // --- Present-seam state ---
    // Target size of the Forge-owned shared render target (set at RenderInit), used
    // to report bytesWritten back to the client.
    std::uint32_t g_spikeWidth = 0;
    std::uint32_t g_spikeHeight = 0;

    // (MSOC retirement D5: g_hostMask + the hostOcclCull OcclusionFilter callback
    // lived here — the host reconstructed msoc's shipped MOC mask and TestRect-culled
    // distant statics before PushBack. The client never shipped a mask, so the filter
    // never ran; the Forge host's two-phase Hi-Z GPU cull owns occlusion now.)
}

namespace IPC {
	Server::Server(HANDLE sharedMem, HANDLE clientProcess, HANDLE rpcStartEvent, HANDLE rpcCompleteEvent,
		HANDLE geomSharedMem, HANDLE geomRpcStartEvent, HANDLE geomRpcCompleteEvent,
		HANDLE streamSharedMem, HANDLE streamRpcStartEvent, HANDLE streamRpcCompleteEvent) :
		m_sharedMem(sharedMem),
		m_clientProcess(clientProcess),
		m_rpcStartEvent(rpcStartEvent),
		m_rpcCompleteEvent(rpcCompleteEvent),
		m_geomSharedMem(geomSharedMem),
		m_geomRpcStartEvent(geomRpcStartEvent),
		m_geomRpcCompleteEvent(geomRpcCompleteEvent),
		m_geomParameters(nullptr),
		m_streamSharedMem(streamSharedMem),
		m_streamRpcStartEvent(streamRpcStartEvent),
		m_streamRpcCompleteEvent(streamRpcCompleteEvent),
		m_streamParameters(nullptr),
		m_streamPending(false),
		m_ipcParameters(nullptr),
		m_freeVecs()
	{ }

	Server::~Server() {
		// Tear down the Forge present-seam renderer if RenderInit brought it up.
		ForgeRender::shutdown();

		if (m_ipcParameters != nullptr) {
			UnmapViewOfFile(m_ipcParameters);
			m_ipcParameters = nullptr;
		}
		if (m_geomParameters != nullptr) {
			UnmapViewOfFile(m_geomParameters);
			m_geomParameters = nullptr;
		}

		CleanupHandle(m_sharedMem);
		CleanupHandle(m_clientProcess);
		CleanupHandle(m_rpcStartEvent);
		CleanupHandle(m_rpcCompleteEvent);
		CleanupHandle(m_geomSharedMem);
		CleanupHandle(m_geomRpcStartEvent);
		CleanupHandle(m_geomRpcCompleteEvent);

		if (m_streamParameters != nullptr) {
			UnmapViewOfFile(m_streamParameters);
			m_streamParameters = nullptr;
		}
		CleanupHandle(m_streamSharedMem);
		CleanupHandle(m_streamRpcStartEvent);
		CleanupHandle(m_streamRpcCompleteEvent);
	}

	bool Server::complete() {
		if (!SetEvent(m_rpcCompleteEvent)) {
			LOG::winerror("Failed to signal RPC completion");
			return false;
		}

		return true;
	}

	bool Server::init() {
		Rec::openFromEnv();
		if (m_ipcParameters != nullptr) {
			UnmapViewOfFile(m_ipcParameters);
			m_ipcParameters = nullptr;
		}

		m_ipcParameters = static_cast<Parameters*>(MapViewOfFile(m_sharedMem, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Parameters)));
		if (m_ipcParameters == nullptr) {
			LOG::winerror("Failed to map IPC parameters shared memory");
			return false;
		}

		// Map the dedicated geometry channel's Parameters, if the host was launched with one.
		if (m_geomSharedMem != nullptr) {
			if (m_geomParameters != nullptr) {
				UnmapViewOfFile(m_geomParameters);
				m_geomParameters = nullptr;
			}
			m_geomParameters = static_cast<Parameters*>(MapViewOfFile(m_geomSharedMem, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Parameters)));
			if (m_geomParameters == nullptr) {
				LOG::winerror("Failed to map geometry IPC parameters shared memory");
				return false;
			}
		}

		if (m_streamSharedMem != nullptr) {
			if (m_streamParameters != nullptr) {
				UnmapViewOfFile(m_streamParameters);
				m_streamParameters = nullptr;
			}
			m_streamParameters = static_cast<Parameters*>(MapViewOfFile(m_streamSharedMem, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Parameters)));
			if (m_streamParameters == nullptr) {
				LOG::winerror("Failed to map stream IPC parameters shared memory");
				return false;
			}
		}

		return true;
	}

	bool Server::listen() {
		// Init done — tell the client BOTH channels are ready to accept commands. (The
		// original single-channel loop signalled completion at the top of each iteration;
		// with two channels we signal per-RPC below and seed the init-complete here.)
		SetEvent(m_rpcCompleteEvent);
		if (m_geomRpcCompleteEvent != nullptr) {
			SetEvent(m_geomRpcCompleteEvent);
		}

		// 0 = client process, 1 = main RPC start, 2 = geometry RPC start (if present).
		// Single thread services both — so geometry upload (addResource into g_meshes)
		// can never race renderScene's draw, and the geometry channel just waits its turn
		// behind an in-flight cull/scene RPC instead of starving the present-time flush.
		// 3 = stream RPC start, 4 = the stream worker's done event (both only with a stream channel).
		// Lowest index wins on WFMO, so a queued renderScene or geometry upload is never delayed by
		// stream traffic, and the stream's own start/done are cheap (hand-off / install).
		HANDLE waits[5] = { m_clientProcess, m_rpcStartEvent, m_geomRpcStartEvent, nullptr, nullptr };
		DWORD waitCount = (m_geomRpcStartEvent != nullptr) ? 3 : 2;
		if (waitCount == 3 && m_streamRpcStartEvent != nullptr && m_streamParameters != nullptr) {
			waits[3] = m_streamRpcStartEvent;
			waits[4] = ForgeRender::streamDoneEvent();
			if (waits[4] != nullptr) {
				waitCount = 5;
			}
		}

		while (true) {
			auto waitResult = WaitForMultipleObjects(waitCount, waits, FALSE, INFINITE);
			if (waitResult == WAIT_FAILED) {
				LOG::winerror("Failed to wait for RPC event");
				return false;
			}

			if (waitResult == WAIT_OBJECT_0) {
				LOG::logline("Morrowind process exited; exiting 64-bit host");
				return true;
			}

			if (waitResult == WAIT_OBJECT_0 + 3) {
				streamUploadStart();
				continue;
			}
			if (waitResult == WAIT_OBJECT_0 + 4) {
				streamUploadFinish();
				continue;
			}

			if (waitResult == WAIT_OBJECT_0 + 2) {
				// Geometry channel — GeomUpload + TexUpload (both bulk, off the cull channel).
				if (m_geomParameters->command == Command::GeomUpload) {
					geomUpload();
				} else if (m_geomParameters->command == Command::TexUpload) {
					texUpload();
				} else if (m_geomParameters->command != Command::None) {
					LOG::logline("Geometry channel received unexpected command %u", m_geomParameters->command);
				}
				SetEvent(m_geomRpcCompleteEvent);
				continue;
			}

			// Main channel (WAIT_OBJECT_0 + 1).
			switch (m_ipcParameters->command) {
			case Command::None:
				break;
			case Command::AllocVec:
				allocVec();
				break;
			case Command::FreeVec:
				freeVec();
				break;
			case Command::Exit:
				LOG::logline("Host process received exit command");
				return true;
			case Command::UpdateDynVis:
				updateDynVis();
				break;
			case Command::UpdateNearRefs:
				updateNearRefs();
				break;
			case Command::InitDistantStatics:
				initDistantStatics();
				break;
			case Command::InitLandscape:
				initLandscape();
				break;
			case Command::SetWorldSpace:
				setWorldSpace();
				break;
			case Command::GetVisibleMeshesCoarse:
				getVisibleMeshesCoarse();
				break;
			case Command::GetVisibleMeshes:
				getVisibleMeshes();
				break;
			case Command::GetVisibleMeshesAllRanges:
				getVisibleMeshesAllRanges();
				break;
			case Command::SortVisibleSet:
				sortVisibleSet();
				break;
			case Command::RenderInit:
				renderInit();
				break;
			case Command::DlPrewarm:
				// Acknowledge FIRST: the client goes straight on (MW loads the save meanwhile) and
				// anything it sends next simply queues behind the load on this single thread.
				SetEvent(m_rpcCompleteEvent);
				Rec::write(Command::DlPrewarm, nullptr, 0, nullptr, 0);
				ForgeRender::dlPrewarm();
				continue;
			case Command::RenderFrame:
				renderFrame();
				break;
			case Command::GeomUpload:
				// Geometry now rides its own channel; a GeomUpload on the main channel is
				// unexpected (would read the wrong Parameters). Single-channel fallback only.
				if (m_geomParameters == nullptr) {
					geomUpload();
				} else {
					LOG::logline("Main channel received GeomUpload but a geometry channel exists");
				}
				break;
			default:
				LOG::logline("Received unknown command value %u", m_ipcParameters->command);
				break;
			}
			SetEvent(m_rpcCompleteEvent);
		}
	}

	template<typename T>
	Vec<T>& Server::getVec(VecId id) {
		auto pVec = m_vecs[id];
		// when the client requests to allocate a shared vector, there's no way we can communicate a template
		// argument to the server, so all vectors are stored with a dummy type of char. the actual contained
		// type doesn't affect the layout of the vector (as all it holds is a pointer to the elements), so
		// we can freely cast between types without breaking the class itself. we will do an assert to make
		// sure the size of the type we're being told the vector contains matches the size of the type it
		// was told it contained when it was created.
		assert(sizeof(T) == pVec->m_elementBytes);
		return *reinterpret_cast<Vec<T>*>(pVec);
	}

	bool Server::allocVec() {
		auto& params = m_ipcParameters->params.allocVecParams;

		Vec<char>* vec = nullptr;
		VecId id = InvalidVector;
		if (!m_freeVecs.empty()) {
			id = m_freeVecs.front();
			m_freeVecs.pop();
			m_vecs[id] = vec = new Vec<char>(id, nullptr, params.maxCapacityInElements, params.windowSizeInElements, params.elementSize);
		} else {
			id = static_cast<VecId>(m_vecs.size());
			vec = new Vec<char>(id, nullptr, params.maxCapacityInElements, params.windowSizeInElements, params.elementSize);
			m_vecs.push_back(vec);
		}

		m_ipcParameters->params.allocVecParams.id = id;

		if (!(vec->init(m_clientProcess, params) && vec->reserve(params.initialCapacity))) {
			delete vec;
			m_vecs[id] = nullptr;
			// mark this slot free again
			m_freeVecs.push(id);
			return false;
		}

		return true;
	}

	bool Server::freeVec() {
		auto& params = m_ipcParameters->params.freeVecParams;
		params.wasFreed = false;

		auto& vec = m_vecs[params.id];
		if (vec != nullptr) {
			if (!vec->can_free())
				return false;

			delete vec;
			vec = nullptr;
			m_freeVecs.push(params.id);
			params.wasFreed = true;
		}

		return true;
	}

	void Server::updateDynVis() {
		auto& params = m_ipcParameters->params.dynVisParams;
		auto& vec = getVec<DynVisFlag>(params.id);
		if (Rec::active()) {
			std::vector<DynVisFlag> flat;
			for (auto& update : vec) {
				flat.push_back(update);
			}
			const Rec::Blob b = { flat.data(), static_cast<std::uint32_t>(flat.size() * sizeof(DynVisFlag)) };
			Rec::write(Command::UpdateDynVis, nullptr, 0, &b, 1);
		}
		for (auto& update : vec) {
			// The Forge DL renderer keeps its own instance list and is the only thing that draws
			// distant land now, so the group state has to reach IT — otherwise every gated instance
			// (unbuilt strongholds, Raven Rock colony stages) draws unconditionally as a ghost town,
			// complete with sun shadows the sun cull casts from off-screen.
			ForgeRender::setDistantVisGroup(update.groupIndex, update.enable);

			// Legacy quadtree mesh list (the retired DX9 path). Bounds-checked: under the Forge
			// takeover this vector is typically empty, and a client group index off the end is a
			// straight CPU access violation.
			if (update.groupIndex < DistantLandShare::dynamicVisGroupsServer.size()) {
				for (auto mesh : DistantLandShare::dynamicVisGroupsServer[update.groupIndex]) {
					mesh->enabled = update.enable;
				}
			}
		}
	}

	void Server::updateNearRefs() {
		auto& params = m_ipcParameters->params.nearRefsParams;
		auto& vec = getVec<NearRefWire>(params.id);
		std::vector<ForgeRender::NearRef> refs;
		refs.reserve(params.count);
		std::uint32_t n = 0;
		for (auto& r : vec) {
			if (n++ >= params.count) break;
			refs.push_back({ r.x, r.y, r.z, r.cellX, r.cellY });
		}
		if (Rec::active()) {
			const Rec::Blob b = { refs.data(), static_cast<std::uint32_t>(refs.size() * sizeof(ForgeRender::NearRef)) };
			Rec::write(Command::UpdateNearRefs, &params.version, 4, &b, 1);
		}
		ForgeRender::setNearRefs(refs.data(), (unsigned)refs.size(), params.version);
	}

	bool Server::initDistantStatics() {
		auto& params = m_ipcParameters->params.distantStaticParams;
		auto& distantStatics = getVec<DistantStatic>(params.distantStatics);
		auto& distantSubsets = getVec<DistantSubset>(params.distantSubsets);
		return DistantLandShare::initDistantStaticsServer(distantStatics, distantSubsets);
	}

	bool Server::initLandscape() {
		auto& params = m_ipcParameters->params.initLandscapeParams;
		return DistantLandShare::initLandscapeServer(getVec<LandscapeBuffers>(params.buffers), params.texWorldColour);
	}

	void Server::setWorldSpace() {
		auto& params = m_ipcParameters->params.worldSpaceParams;
		Rec::write(Command::SetWorldSpace, params.cellname, sizeof(params.cellname), nullptr, 0);
		params.cellFound = DistantLandShare::setCurrentWorldSpace(params.cellname);
	}

	void Server::getVisibleMeshesCoarse() {
		auto& params = m_ipcParameters->params.meshParams;
		auto& vec = getVec<RenderMesh>(params.visibleSet);
		DistantLandShare::getVisibleMeshesCoarse(vec, params.viewFrustum, params.sort, params.setFlags);
	}

	void Server::getVisibleMeshes() {
		auto& params = m_ipcParameters->params.meshParams;
		auto& vec = getVec<RenderMesh>(params.visibleSet);
		DistantLandShare::getVisibleMeshes(vec, params.viewFrustum, params.viewSphere, params.sort, params.setFlags);
	}

	// Batched all-ranges variant. Runs each of the rangeCount range queries
	// (Near/Far/VeryFar) into the same vec, then applies the requested sort
	// once over the merged set. Saves 3 client-server round trips vs the
	// per-range RPC sequence.
	void Server::getVisibleMeshesAllRanges() {
		auto& params = m_ipcParameters->params.meshAllRangesParams;
		auto& vec = getVec<RenderMesh>(params.visibleSet);

		// Sort runs once at the end across the merged set — pass None to
		// the per-range fetches so they don't sort intermediate state.
		LARGE_INTEGER t0, t;
		double rangeMs[3] = {0, 0, 0};
		QueryPerformanceCounter(&t0);
		LARGE_INTEGER prev = t0;
		for (std::uint8_t i = 0; i < params.rangeCount; ++i) {
			DistantLandShare::getVisibleMeshes(
				vec, params.viewFrustum[i], params.viewSphere[i],
				VisibleSetSort::None, params.setFlags[i]);
			QueryPerformanceCounter(&t);
			if (i < 3) rangeMs[i] = msBetween(prev, t);
			prev = t;  // prev now marks the end of the walks
		}
		const double walkMs = msBetween(t0, prev);
		double sortMs = 0;
		if (params.sort != VisibleSetSort::None) {
			DistantLandShare::sortVisibleSet(vec, params.sort);
			QueryPerformanceCounter(&t);
			sortMs = msBetween(prev, t);
		}

		// Optional piggybacked reflection-statics query into a separate vec.
		// Its server-cull overlaps the client's kickoff→drain head-start window
		// (GeomCache walk + sky), so the reflection set is ready by the time the
		// worker drains this single RPC. reflFlags==0 ⇒ no reflection this RPC.
		if (params.reflFlags != 0) {
			auto& rvec = getVec<RenderMesh>(params.reflSet);
			DistantLandShare::getVisibleMeshes(
				rvec, params.reflFrustum, params.reflSphere,
				VisibleSetSort::None, params.reflFlags);
			DistantLandShare::sortVisibleSet(rvec, params.reflSort);
		}

		g_allRangesStats.record(rangeMs, sortMs, walkMs + sortMs, vec.size());
	}

	void Server::sortVisibleSet() {
		auto& params = m_ipcParameters->params.meshParams;
		auto& vec = getVec<RenderMesh>(params.visibleSet);
		DistantLandShare::sortVisibleSet(vec, params.sort);
	}

	// --- Present seam (route 1: Forge D3D12 host renderer) ---
	// The Forge host creates a SHARED D3D12 render target + NT handle; we duplicate
	// that handle into the client (MW) process, which ingests it via D3D9Ex
	// CreateTexture. (The Vulkan VKRender path stays in the tree as the CPU-staging
	// fallback but is no longer wired here — see project_d4_present_seam_wiring.)
	// MW's old B-path sharedTextureHandles[] are ignored: the host now OWNS the RT.
	void Server::renderInit() {
		auto& params = m_ipcParameters->params.renderInitParams;
		params.framebufferHandle = nullptr;   // reused as the shared-RT NT handle (client-process value)
		params.frameFenceHandle = nullptr;    // Tier 1 shared frame fence (client-process value)
		params.frameEventHandle = nullptr;    // Tier 1 frame-complete event (client-process value)
		params.framebufferHandle1 = nullptr;  // P3: slot 1's shared RT ...
		params.frameEventHandle1 = nullptr;   // ... and its frame event
		params.keptFrameHandle = nullptr;     // D3D11 present: the kept-frame texture
		params.ok = false;

		if (Rec::active()) {
			const std::uint32_t initArgs[4] = { params.width, params.height, params.sampleCount, params.anisoLevel };
			Rec::write(Command::RenderInit, initArgs, sizeof(initArgs), nullptr, 0);
		}
		if (!ForgeRender::init(params.width, params.height, params.sampleCount, params.anisoLevel,
		                       params.upscaleMode)) {
			LOG::logline("!! [seam] ForgeRender::init(%ux%u, %ux MSAA, AF %u) failed", params.width, params.height, params.sampleCount, params.anisoLevel);
			return;
		}

		g_spikeWidth = params.width;
		g_spikeHeight = params.height;

		// P3: the shared RT is a pair, one per host frame slot; both are required.
		HANDLE hostHandle = static_cast<HANDLE>(ForgeRender::sharedHandle(0));
		HANDLE hostHandle1 = static_cast<HANDLE>(ForgeRender::sharedHandle(1));
		if (hostHandle == nullptr || hostHandle1 == nullptr) {
			LOG::logline("!! [seam] ForgeRender produced no shared handle");
			ForgeRender::shutdown();
			return;
		}

		// Duplicate the host's NT shared-RT handles into the client (MW) process, so
		// MW's D3D9Ex can ingest them directly as pSharedHandle (same cross-process
		// mechanism Vec::init / the old A-path used).
		HANDLE clientHandle = INVALID_HANDLE_VALUE;
		HANDLE clientHandle1 = INVALID_HANDLE_VALUE;
		if (!DuplicateHandle(GetCurrentProcess(), hostHandle, m_clientProcess, &clientHandle,
				0, FALSE, DUPLICATE_SAME_ACCESS)
			|| !DuplicateHandle(GetCurrentProcess(), hostHandle1, m_clientProcess, &clientHandle1,
				0, FALSE, DUPLICATE_SAME_ACCESS)) {
			LOG::winerror("[seam] failed to duplicate shared-RT handle to client");
			ForgeRender::shutdown();
			return;
		}

		// Tier 1: same duplication for the host's SHARED frame fence. Best-effort — a null handle
		// (or a failed duplicate) just leaves the client on the blocking contract, so it must NOT
		// fail renderInit the way a missing RT handle does.
		HANDLE clientFence = nullptr;
		HANDLE hostFence = static_cast<HANDLE>(ForgeRender::sharedFenceHandle());
		if (hostFence != nullptr) {
			if (!DuplicateHandle(GetCurrentProcess(), hostFence, m_clientProcess, &clientFence,
					0, FALSE, DUPLICATE_SAME_ACCESS)) {
				LOG::winerror("[seam] failed to duplicate shared frame-fence handle to client");
				clientFence = nullptr;
			}
		}
		// ...and the frame-complete events (the CPU handoff for clients that cannot import the fence),
		// one per slot. Same best-effort rule. SYNCHRONIZE is all the client needs — it only ever
		// waits them.
		HANDLE clientEvent[2] = { nullptr, nullptr };
		HANDLE hostEvent[2] = { nullptr, nullptr };
		for (unsigned s = 0; s < 2; ++s) {
			hostEvent[s] = static_cast<HANDLE>(ForgeRender::frameEventHandle(s));
			if (hostEvent[s] != nullptr) {
				if (!DuplicateHandle(GetCurrentProcess(), hostEvent[s], m_clientProcess, &clientEvent[s],
						SYNCHRONIZE, FALSE, 0)) {
					LOG::winerror("[seam] failed to duplicate frame event handle to client");
					clientEvent[s] = nullptr;
				}
			}
		}

		// D3D11 present: the kept-frame texture, best-effort (null = save pictures read the frame slot).
		HANDLE clientKept = nullptr;
		if (HANDLE hostKept = static_cast<HANDLE>(ForgeRender::keptHandle())) {
			if (!DuplicateHandle(GetCurrentProcess(), hostKept, m_clientProcess, &clientKept, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
				LOG::winerror("[seam] failed to duplicate the kept-frame handle to client");
				clientKept = nullptr;
			}
		}

#pragma warning(push)
#pragma warning(disable: 4244 4302 4311)
		params.keptFrameHandle = static_cast<HANDLE32>(clientKept);
		params.framebufferHandle = static_cast<HANDLE32>(clientHandle);
		params.frameFenceHandle = static_cast<HANDLE32>(clientFence);
		params.frameEventHandle = static_cast<HANDLE32>(clientEvent[0]);
		params.framebufferHandle1 = static_cast<HANDLE32>(clientHandle1);
		params.frameEventHandle1 = static_cast<HANDLE32>(clientEvent[1]);
#pragma warning(pop)
		params.ok = true;
		LOG::logline(">> [seam] render init ok (%ux%u, Forge shared RT pair, host handles %p %p -> client %p %p) sceneReady=%d",
			params.width, params.height, hostHandle, hostHandle1, clientHandle, clientHandle1,
			(int)ForgeRender::sceneReady());
		LOG::logline(">> [seam] shared frame fence: host %p -> client %p", hostFence, clientFence);
		LOG::logline(">> [seam] frame events: host %p %p -> client %p %p",
			hostEvent[0], hostEvent[1], clientEvent[0], clientEvent[1]);
		LOG::flush();
	}

	// Render one frame into the shared RT.
	//
	// TIER 1 CHANGED THE CONTRACT HERE. This used to be blocking — the host fence-waited its own
	// frame — so the reply implied the frame was GPU-complete and MW's StretchRect could not race
	// the draw. renderScene now waits the PREVIOUS frame's fence at the top of the NEXT frame
	// instead, so this reply returns while the GPU may still be drawing. What replaces the implicit
	// guarantee is params.frameFenceValue below: the value the host signalled on the SHARED D3D12
	// fence for this submit, which the client waits on an imported Vulkan timeline semaphore before
	// its RT copy. 0 ⇒ no shared fence, and the client must fall back to not overlapping.
	// tasks/forge-host-gpu-lane.md.
	// Clamp a list's requested byte count to its mapped window (0 or oversized ⇒ the whole window), so a
	// stale/oversized count can't over-read. An Invalid id or an empty vec resolves to {nullptr, 0}.
	template<typename V>
	static Rec::Blob resolveList(V& vec, std::uint32_t requested) {
		const std::uint32_t avail = vec.size() * static_cast<std::uint32_t>(sizeof(IPC::GeomChunk));
		std::uint32_t bytes = requested;
		if (bytes == 0 || bytes > avail) {
			bytes = avail;
		}
		return { vec.size() ? &vec[0] : nullptr, bytes };
	}

	void Server::renderFrame() {
		auto& params = m_ipcParameters->params.renderFrameParams;
		FrameLists L = {};
		auto list = [&](FrameList ix, VecId id, std::uint32_t requested) {
			if (id != InvalidVector) {
				const Rec::Blob b = resolveList(getVec<IPC::GeomChunk>(id), requested);
				L.ptr[ix] = b.ptr;
				L.bytes[ix] = b.bytes;
			}
		};
		list(kListDraw, params.drawList, params.drawBytes);
		list(kListSkinned, params.skinnedList, params.skinnedBytes);
		list(kListMultiMap, params.multiMapList, params.multiMapBytes);
		list(kListLight, params.lightList, params.lightBytes);
		list(kListSky, params.skyList, params.skyBytes);
		list(kListAlpha, params.alphaList, params.alphaBytes);
		// AT3 captured-alpha geometry: one GeomChunk vec holding [verts][indices] (indices at
		// capturedVertBytes). The host memcpy's the two ranges into pCapAlphaVB/pCapAlphaIB
		// and draws sentinel-slot AlphaDrawWire items from them. Clamp both byte counts to the
		// mapped window so a stale/oversized count can't over-read.
		if (params.capturedAlpha != InvalidVector) {
			auto& cvec = getVec<IPC::GeomChunk>(params.capturedAlpha);
			const std::uint32_t cavail = cvec.size() * static_cast<std::uint32_t>(sizeof(IPC::GeomChunk));
			std::uint32_t capVertBytes = params.capturedVertBytes;
			std::uint32_t capIdxBytes = params.capturedIdxBytes;
			if (capVertBytes > cavail) { capVertBytes = cavail; }
			if (capIdxBytes > cavail - capVertBytes) { capIdxBytes = cavail - capVertBytes; }
			L.ptr[kListCaptured] = cvec.size() ? &cvec[0] : nullptr;
			L.bytes[kListCaptured] = capVertBytes + capIdxBytes;
			L.capVertBytes = capVertBytes;
		}
		// FP1a first-person bundle: resolve the fp vec pointers only when the client enabled the pass
		// this frame (the ids are not promised live otherwise).
		if (params.fpEnabled) {
			list(kListFpDraw, params.fpDrawList, params.fpDrawBytes);
			list(kListFpSkinned, params.fpSkinnedList, params.fpSkinnedBytes);
			list(kListFpAlpha, params.fpAlphaList, params.fpAlphaBytes);
			// FP1e: multi-map FP parts (MultiMapDrawWire[]), same clamp as every other list.
			list(kListFpMM, params.fpMMList, params.fpMMBytes);
		}
		// Host-drawn UI: [verts][indices] in one vec, the two counts clamped to its window.
		if (params.uiList != InvalidVector) {
			list(kListUi, params.uiList, params.uiVertBytes + params.uiIdxBytes + params.uiRectBytes);
		}
		// Probe-GI near emitters: gated on the COUNTS, not the ids (bridge.h pgiEmitList).
		if (params.pgiEmitCount && params.pgiEmitList != InvalidVector) {
			list(kListPgiEmit, params.pgiEmitList, params.pgiEmitBytes);
		}
		if (params.pgiEmitMMCount && params.pgiEmitMMList != InvalidVector) {
			list(kListPgiEmitMM, params.pgiEmitMMList, params.pgiEmitMMBytes);
		}

		static_assert(kFrameListCount <= Rec::kMaxBlobs,
			"a RenderFrame record carries every frame list; the replay reader rejects more than kMaxBlobs");
		if (Rec::active()) {
			Rec::Blob blobs[kFrameListCount];
			for (unsigned i = 0; i < kFrameListCount; ++i) {
				blobs[i] = { L.ptr[i], L.bytes[i] };
			}
			Rec::write(Command::RenderFrame, &params, offsetof(RenderFrameParameters, mapTilePixels), blobs, kFrameListCount);
		}
		renderFrameCore(params, L);
		Rec::frameDone();
	}

	// The body of a RenderFrame RPC once its lists are resolved to plain pointers: shared by the live
	// server and by --forge-replay, which resolves them from a recording instead.
	void renderFrameCore(RenderFrameParameters& params, const FrameLists& L) {
		params.bytesWritten = 0;
		params.renderMs = 0.0;
		params.frameFenceValue = 0;
		params.rtSlot = 0;
		params.giHold = 0;
		params.mipFeedbackSerial = 0;
		// Clear the timing block too: renderScene can bail early (the !ok return below) without
		// ever reaching fillFrameTimings, and a stale block would plot the last GOOD frame's
		// numbers on a frame that never rendered — a lie that reads as a healthy flat line.
		params.hostTimings = {};
		QueryPerformanceCounter(reinterpret_cast<LARGE_INTEGER*>(&params.hostClock[0]));

		LARGE_INTEGER t0; QueryPerformanceCounter(&t0);
		LARGE_INTEGER tScene = t0;
		// Host idle gap: how long this process sat between finishing the previous
		// RenderFrame and this one arriving — the host-side view of the client's
		// frame-ahead runway (idle ≈ 0 ⇒ host-bound; large ⇒ client-bound).
		static LARGE_INTEGER s_lastExit = {};
		const double idleMs = s_lastExit.QuadPart ? msBetween(s_lastExit, t0) : 0.0;
		bool ok;
		if (params.uiOnly) {
			// P3.5: MW presented a frame with no world (loading screen, load menu): its UI over black.
			const std::uint32_t uiBytes = L.bytes[kListUi];
			const std::uint32_t uiVert = (std::min)(params.uiVertBytes, uiBytes);
			const std::uint32_t uiIdx = (std::min)(params.uiIdxBytes, uiBytes - uiVert);
			ForgeRender::setUiList(L.ptr[kListUi], uiVert, uiIdx, (std::min)(params.uiRectBytes, uiBytes - uiVert - uiIdx));
			ForgeRender::setRenderSize(params.renderWidth, params.renderHeight);   // the UI lands in the delivered rect
			ForgeRender::renderUiOnly(params.uiClear);
			ForgeRender::setUiList(nullptr, 0, 0, 0);
			QueryPerformanceCounter(&s_lastExit);
			return;
		}
		// fpEnabled belongs in this test for the same reason it belongs in the client's: the arms
		// are scene data, and a frame whose only content is arms must still take the SCENE path.
		// Without it an FP-only frame fell through to renderFrame() — the bring-up triangle — so
		// the client fix alone would have replaced a frozen world with a debug triangle.
		if (params.drawList != InvalidVector || params.skinnedList != InvalidVector
			|| params.multiMapList != InvalidVector || params.skyList != InvalidVector
			|| params.alphaList != InvalidVector || params.fpEnabled) {
			// M1c/M-Skinning scene path: static DrawItemWire[] (drawList) and/or skinned
			// [SkinnedDrawWire][palette]* (skinnedList) + inline camera. Either may be Invalid.
			static unsigned s_sceneLog = 0;
			const bool logScene = (s_sceneLog++ % 60) == 0;
			// Not flushed (here or at DONE): logline is a direct WriteFile and survives a process
			// crash; a FlushFileBuffers every 60 frames was a disk sync inside the frame RPC.
			if (logScene) {
				LOG::logline(">> [scene] renderScene ENTER frame=%u drawCount=%u bytes=%u skinnedCount=%u skinnedBytes=%u mmCount=%u lightCount=%u",
					params.frameIndex, params.drawCount, L.bytes[kListDraw], params.skinnedCount, L.bytes[kListSkinned], params.multiMapCount, params.lightCount);
			}
			// FP1a first-person bundle: a missing/empty list just leaves that half null.
			ForgeRender::FPScene fpScene;
			const ForgeRender::FPScene* fpPtr = nullptr;
			if (params.fpEnabled) {
				fpScene.viewProj = params.fpViewProj;
				if (params.fpDrawList != InvalidVector) {
					fpScene.drawBlob  = L.ptr[kListFpDraw];
					fpScene.drawCount = params.fpDrawCount;
					fpScene.drawBytes = L.bytes[kListFpDraw];
				}
				if (params.fpSkinnedList != InvalidVector) {
					fpScene.skinnedBlob  = L.ptr[kListFpSkinned];
					fpScene.skinnedCount = params.fpSkinnedCount;
					fpScene.skinnedBytes = L.bytes[kListFpSkinned];
				}
				if (params.fpAlphaList != InvalidVector) {
					fpScene.alphaBlob  = L.ptr[kListFpAlpha];
					fpScene.alphaCount = params.fpAlphaCount;
					fpScene.alphaBytes = L.bytes[kListFpAlpha];
				}
				if (params.fpMMList != InvalidVector) {
					fpScene.mmBlob  = L.ptr[kListFpMM];
					fpScene.mmCount = params.fpMMCount;
					fpScene.mmBytes = L.bytes[kListFpMM];
				}
				fpPtr = &fpScene;
			}
			ForgeRender::setDebugMode(params.debugMode);
			ForgeRender::setDevInput(params.devMouseX, params.devMouseY, params.devMouseButtons,
				params.devMouseWheel, params.devUiVisible);
			ForgeRender::setDevText(params.devText, params.devTextLen, params.devKeys);
			ForgeRender::setDisplayGamma(params.displayGamma);
			ForgeRender::setClientStats(params.devFrameAhead, params.devClientWaitMs,
				params.devClientDtMs, params.devClientMwStartMs, idleMs);
			if (params.devReloadShaders) {
				ForgeRender::reloadComputeShaders();
			}
			if (params.devDistLightsToggle) {
				ForgeRender::toggleDistLights();
			}
			// Arm BEFORE renderScene, so the frame this key was pressed for is the one captured.
			if (params.devGpuCapture) {
				ForgeRender::armGpuCapture(params.devGpuCapture);
			}
			// Same contract, same reason: the dump reads the scene target AFTER this frame's submit,
			// so the arm has to land before the renderScene that fills it.
			if (params.devDumpHdr) {
				ForgeRender::armHdrDump();
			}
			// Live render-scale: set this frame's internal render resolution (clamped to the
			// allocation size host-side). 0,0 ⇒ render at the full allocation. Per-frame viewport
			// move only — no RT reallocation.
			ForgeRender::setRenderSize(params.renderWidth, params.renderHeight);
			// Statics near/far handover: MW's active exterior cell set + how far its own cull
			// reaches. Mask 0 (no centre cell) ⇒ the host keeps its fixed near-cut distance.
			ForgeRender::setNearCells(params.nearCellX, params.nearCellY,
				params.nearCellMask, params.nearCellReach, params.nearRefsVersion, params.nearFwd);
			// NIF FOG_MAP effects (ipc/fogmapwire.h): the rows the fog-map overlay alpha draws read.
			ForgeRender::setFogMaps(params.fogMapCount, params.fogMaps);
			// Tier 1: does the client hold the sync object that makes overlapping this frame's GPU
			// work past our reply safe? Fail-safe — anything but an explicit 1 (semaphore) or 2 (event)
			// makes renderScene settle its own frame before returning, exactly as it did pre-Tier-1.
			ForgeRender::setClientSyncsOnFence(params.clientSyncsOnFence);
			ForgeRender::setDevGpuBurn(params.devGpuBurn);
			ForgeRender::setKeepFrame(params.keepFrame);   // P3.1: this frame into the shared RT   // TEST ONLY (MGE_STALL_TEST host spike)
			// Mode-3 park: the delta the sky payload was pre-cancelled by, so the reflect pass can
			// put its sky mirror plane at the FIRE-time camera height (see bridge.h).
			ForgeRender::setSkyParkEyeDelta(params.skyParkEyeDelta);
			ForgeRender::setMapTileRequest(params.mapTileReq, params.mapTileX, params.mapTileY);
			// G7: the player's grass-crush disc. The host harvests every other crusher from the
			// skinned bone walk; the player rides the wire because in FIRST PERSON there is no
			// skinned draw to harvest (bridge.h playerCrush).
			ForgeRender::setPlayerCrush(params.playerCrush);
			ForgeRender::setOwnLean(params.ownLean);
			// S1 atmosphere: MW's live weather row. The host turns cur/next/transition into physics
			// through its own per-weather table (atmosphere.h) — this is the ONLY place a weather
			// index crosses the wire, and the only place it becomes a medium.
			ForgeRender::setWeather(params.weather);
			ForgeRender::setVista(params.vista);
			const std::uint32_t capBytes = L.bytes[kListCaptured];
			{
				// Host-drawn UI (P1): verts then indices; the vert count is clamped into the list.
				const std::uint32_t uiBytes = L.bytes[kListUi];
				const std::uint32_t uiVert = (std::min)(params.uiVertBytes, uiBytes);
				const std::uint32_t uiIdx = (std::min)(params.uiIdxBytes, uiBytes - uiVert);
				ForgeRender::setUiList(L.ptr[kListUi], uiVert, uiIdx, (std::min)(params.uiRectBytes, uiBytes - uiVert - uiIdx));
			}
			// Probe-GI near emitters: a list with no blob (older recording, empty frame) is count 0.
			ForgeRender::setPgiEmitters(L.ptr[kListPgiEmit], L.ptr[kListPgiEmit] ? params.pgiEmitCount : 0u,
				L.bytes[kListPgiEmit],
				L.ptr[kListPgiEmitMM], L.ptr[kListPgiEmitMM] ? params.pgiEmitMMCount : 0u,
				L.bytes[kListPgiEmitMM]);
			QueryPerformanceCounter(&tScene);
			ok = ForgeRender::renderScene(params.viewProj, params.lighting,
				L.ptr[kListDraw], params.drawCount, L.bytes[kListDraw],
				L.ptr[kListSkinned], params.skinnedCount, L.bytes[kListSkinned],
				L.ptr[kListMultiMap], params.multiMapCount, L.bytes[kListMultiMap],
				L.ptr[kListLight], params.lightCount, L.bytes[kListLight],
				L.ptr[kListSky], params.skyCount, L.bytes[kListSky],
				L.ptr[kListAlpha], params.alphaCount, L.bytes[kListAlpha],
				L.ptr[kListCaptured], L.capVertBytes, capBytes - L.capVertBytes,
				params.waterParams, params.waterEnabled, fpPtr,
				params.actorRipples, params.actorRippleCount);
			if (logScene) {
				LOG::logline(">> [scene] renderScene DONE ok=%d drawn=%u skinned=%u",
					(int)ok, ForgeRender::lastDrawn(), ForgeRender::lastSkinnedDrawn());
			}
		} else {
			ok = ForgeRender::renderFrame(params.frameIndex);
		}
		if (!ok) {
			QueryPerformanceCounter(&s_lastExit);
			return;
		}
		LARGE_INTEGER t1; QueryPerformanceCounter(&t1);

		params.bytesWritten = g_spikeWidth * g_spikeHeight * 4u;
		params.renderMs = msBetween(t0, t1);
		// Tier 1 (tasks/forge-host-gpu-lane.md): forward this frame's CPU/GPU phase split so the
		// client can plot it in Tracy. Cost is 16 float stores into shared memory already being
		// written for bytesWritten/renderMs — no extra sync, no extra RPC.
		ForgeRender::fillFrameTimings(params.hostTimings);
		QueryPerformanceCounter(reinterpret_cast<LARGE_INTEGER*>(&params.hostClock[1]));
		LARGE_INTEGER t2; QueryPerformanceCounter(&t2);
		if (msBetween(t0, t2) > 45.0) {
			LOG::logline("!! [host-late] frame %u: %.1f ms = before the scene %.1f, scene %.1f (its own clock %.1f, of it %.1f waiting for the graphics card), numbers and memory query %.1f",
				params.frameIndex, msBetween(t0, t2), msBetween(t0, tScene), msBetween(tScene, t1), params.hostTimings.totalMs, params.hostTimings.gpuWaitMs, msBetween(t1, t2));
		}
		// Tier 1: the shared-fence value this frame's submit signals. MUST be read after renderScene
		// (it increments per submit) and MUST reach the client, because it is now the only thing
		// standing between the client's RT copy and a half-drawn frame.
		params.frameFenceValue = ForgeRender::lastFrameFenceValue();
		// P3: which RT of the pair (and which frame event) this frame used — the client copies THAT.
		params.rtSlot = ForgeRender::lastRtSlot();
		// The warm hold (pgiWarm): this frame was rendered while a new interior's probe GI was still building.
		params.giHold = ForgeRender::giHold() ? 1u : 0u;
		params.mipFeedbackSerial = ForgeRender::mipFeedback(params.mipFeedbackW);
		params.mapTileReady = (ForgeRender::mapTileReady() ? 1u : 0u) | (ForgeRender::rainReady() ? 2u : 0u);
		ForgeRender::mapTileReply(&params.mapTileRep, params.mapTilePixels);
		s_lastExit = t1;
	}

	// M1b: hand the packed geometry blob to the Forge host, which builds a D3D12
	// VB/IB per part and stores it slot-indexed. The blob is single-window, so
	// &vec[0] is a contiguous pointer to the whole batch (as for the occlusion mask).
	void Server::geomUpload() {
		// Read from the geometry channel's Parameters when present (its own shared region);
		// fall back to the main channel only in the single-channel launch.
		Parameters* pp = (m_geomParameters != nullptr) ? m_geomParameters : m_ipcParameters;
		auto& params = pp->params.geomUploadParams;
		params.partsUploaded = 0;
		if (params.blob == InvalidVector || params.partCount == 0) {
			return;
		}
		auto& vec = getVec<IPC::GeomChunk>(params.blob);
		if (vec.size() == 0) {
			return;
		}
		const std::uint32_t availBytes = vec.size() * static_cast<std::uint32_t>(sizeof(IPC::GeomChunk));
		std::uint32_t bytes = params.byteCount;
		if (bytes == 0 || bytes > availBytes) {
			bytes = availBytes;
		}
		const void* p = &vec[0];
		IPC::GeomPartWire h0 = {};
		if (bytes >= sizeof(h0)) {
			std::memcpy(&h0, p, sizeof(h0));
		}
		// Log BEFORE the call: if the matching "built" line below never appears,
		// uploadGeometry crashed/hung on this input. NOT flushed: logline is a direct WriteFile,
		// so the line survives a process crash; FlushFileBuffers only guards an OS crash, and
		// it cost this client-blocking RPC two disk syncs per logged call (P0 of
		// tasks/forge-crossing-frame.md: the ~10 ms 2-part geom RPCs). Only for multi-part batches
		// (cell-load bursts — the risky path). A single-part upload every frame is the
		// steady animated-mesh re-upload; logging it spammed the host log (partsUploaded
		// is 0 pre-call, so the old `!= partCount` test was always true for partCount=1).
		// Steady-stream guard (NightDaySwitch finding, 2026-07-17): a mod can dirty 200+
		// tiny parts EVERY frame, turning this ENTER/DONE pair + flushes into a per-frame
		// tax on the client-blocking geom RPC (part of the 6.4ms rpc= at night). Cap the
		// stream at ~1 line/s; failures always log.
		static LARGE_INTEGER s_lastLog = {};
		LARGE_INTEGER nowQpc; QueryPerformanceCounter(&nowQpc);
		const bool logThis = (params.partCount > 1)
			&& (s_lastLog.QuadPart == 0 || msBetween(s_lastLog, nowQpc) >= 1000.0);
		if (logThis) {
			s_lastLog = nowQpc;
			LOG::logline(">> [geom] geomUpload ENTER: partCount=%u size=%u availBytes=%u byteCount=%u bytes=%u p0{slot=%u rev=%u v=%u i=%u}",
				params.partCount, vec.size(), availBytes, params.byteCount, bytes,
				h0.slot, h0.revisionID, h0.vertexCount, h0.indexCount);
		}
		if (Rec::active()) {
			const Rec::Blob b = { p, bytes };
			Rec::write(Command::GeomUpload, &params.partCount, 4, &b, 1);
		}
		params.partsUploaded = ForgeRender::uploadGeometry(p, bytes, params.partCount);
		if (logThis || params.partsUploaded != params.partCount) {
			LOG::logline(">> [geom] geomUpload DONE: built %u/%u", params.partsUploaded, params.partCount);
		}
	}

	void Server::texUpload() {
		Parameters* pp = (m_geomParameters != nullptr) ? m_geomParameters : m_ipcParameters;
		auto& params = pp->params.texUploadParams;
		params.texturesUploaded = 0;
		if (params.blob == InvalidVector || params.texCount == 0) {
			return;
		}
		auto& vec = getVec<IPC::GeomChunk>(params.blob);
		if (vec.size() == 0) {
			return;
		}
		const std::uint32_t availBytes = vec.size() * static_cast<std::uint32_t>(sizeof(IPC::GeomChunk));
		std::uint32_t bytes = params.byteCount;
		if (bytes == 0 || bytes > availBytes) {
			bytes = availBytes;
		}
		if (Rec::active()) {
			const Rec::Blob b = { &vec[0], bytes };
			Rec::write(Command::TexUpload, &params.texCount, 4, &b, 1);
		}
		params.texturesUploaded = ForgeRender::uploadTextures(&vec[0], bytes, params.texCount);
		// No per-call log + FlushFileBuffers here: this RPC BLOCKS the client, and a disk sync on
		// every one (201 on one Balmora -> Caldera walk) was paid inside its wait — the same per-call
		// tax uploadGeometry's tail log was (tasks/forge-async-texture-stream.md). A short count is
		// the only thing worth saying; slow calls get their split from [texup] (forgerender.cpp).
		if (params.texturesUploaded != params.texCount) {
			LOG::logline("!! [tex] texUpload built %u/%u (%u bytes)",
				params.texturesUploaded, params.texCount, bytes);
		}
	}

	// Async stream batch: hand it to ForgeRender's worker and return at once. The client's window
	// (the vec) stays the worker's until streamUploadFinish signals completion — the client only
	// reuses it after its poll sees that. Rejected/not-ready batches complete immediately.
	void Server::streamUploadStart() {
		auto& params = m_streamParameters->params.streamUploadParams;
		if (m_streamParameters->command != Command::StreamUpload) {
			LOG::logline("Stream channel received unexpected command %u", m_streamParameters->command);
			SetEvent(m_streamRpcCompleteEvent);
			return;
		}
		if (m_streamPending) {
			// The client kicks only after completion, so this is a protocol bug: refuse it whole.
			LOG::logline("!! [texstream] stream start while a batch is still in flight — refused");
			params.built = 0;
			params.failedMask = 0xFFFFFFFFu;
			SetEvent(m_streamRpcCompleteEvent);
			return;
		}
		params.built = 0;
		params.failedMask = 0;
		const void* blob = nullptr;
		std::uint32_t bytes = 0;
		if (params.blob != InvalidVector && params.blob < m_vecs.size() && params.texCount != 0) {
			auto& vec = getVec<IPC::GeomChunk>(params.blob);
			const std::uint32_t availBytes = vec.size() * static_cast<std::uint32_t>(sizeof(IPC::GeomChunk));
			bytes = params.byteCount;
			if (bytes == 0 || bytes > availBytes) {
				bytes = availBytes;
			}
			if (vec.size() != 0) {
				blob = &vec[0];   // the host maps the whole reservation: stable for the worker
			}
		}
		if (Rec::active() && blob != nullptr) {
			const Rec::Blob b = { blob, bytes };
			Rec::write(Command::StreamUpload, &params.texCount, 4, &b, 1);
		}
		if (ForgeRender::streamTexturesBegin(blob, bytes, params.texCount, &params.built, &params.failedMask)) {
			m_streamPending = true;   // completion comes from the worker's done event
			return;
		}
		SetEvent(m_streamRpcCompleteEvent);
	}

	void Server::streamUploadFinish() {
		if (!m_streamPending) {
			return;   // a stray signal (e.g. a batch abandoned at re-init): nothing to answer
		}
		auto& params = m_streamParameters->params.streamUploadParams;
		if (!ForgeRender::streamTexturesFinish(&params.built, &params.failedMask)) {
			return;   // not finished after all (spurious wake) — keep waiting
		}
		m_streamPending = false;
		SetEvent(m_streamRpcCompleteEvent);
	}
}