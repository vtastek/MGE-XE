#pragma once

#include "support/winheader.h"
#include "ipc/bridge.h"
#include "ipc/view.h"

#include <atomic>
#include <mutex>
#include <cassert>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace IPC {
	/**
	* @class Client
	* @brief An interface to the 64-bit server for the 32-bit client.
	* 
	* Client provides an interface to RPC to the server process. The current main purpose of the server is to host the
	* distant land QuadTrees and search them for visible meshes, providing the visible set to the client. To support
	* this, the server provides an API to allocate shared vectors in which the visible sets (or other data) can be
	* stored and shared with the client.
	* 
	* Because rendering is done on the client side, D3D resources must be allocated on the client side. However, the
	* server's distant land structures contain references to these resources. The server therefore provides APIs for
	* the client to push resource information to the server during distant land initialization. The remainder of the
	* API deals with controlling settings related to visible distant meshes and searching the QuadTrees for currently
	* visible meshes.
	* 
	* The server process must be started by the client via the startServer method. This method blocks until the server
	* signals that it has finished initializing and is ready to accept RPCs.
	* 
	* To provide opportunities for parallelism, all RPC methods are asynchronous except the ones that contain the word
	* "blocking". For asynchronous calls that return a value, there will be a corresponding `await` method that will
	* block until the result is available and return it. For asynchronous calls that don't return a value, you can use
	* the generic `waitForCompletion` method to wait for the RPC to complete. The blocking methods will return the
	* result directly.
	* 
	* Only one RPC may be active at a time. If an attempt is made to start another RPC while a previous one is still
	* active, the new RPC will block until the previous RPC is complete. This means that it's not necessary to
	* explicitly wait for RPC completion if you don't care about the results. You can fire off an asynchronous call and
	* move on, and the next RPC request will block if necessary before starting.
	*/
	class Client {
		HANDLE m_sharedMem;
		HANDLE m_rpcStartEvent;
		union {
			struct {
				HANDLE m_process;
				HANDLE m_rpcCompleteEvent;
			};
			HANDLE m_waitHandles[2];
		};
		Parameters* m_ipcParameters;
		bool m_isRpcPending;
		// Async-frame window: true between renderSceneKickoff and renderSceneFinish.
		// While open, ANY other RPC (main OR geom channel) is refused loudly — it would
		// either steal the RenderFrame completion (main) or serialize behind the whole
		// host frame on the single host service thread (geom). See client.cpp.
		bool m_frameWindowOpen;
		bool m_frameParamsLive = false;   // the parameter block still holds the last kicked world frame (renderSceneAgain)
		std::vector<unsigned char> m_lastFrameParams;   // ...and a copy of it, for after another RPC has used the block
		// THE WARM HOLD (bridge.h giHold): the last completed RenderFrame's flag — the host is still building a new
		// interior's probe GI, so the frame is not shown.
		std::atomic<bool> m_giHold{ false };
		std::mutex                 m_mipMx;
		std::atomic<std::uint32_t> m_mipSerial{ 0 };
		std::uint16_t              m_mipW[kMipFeedbackSlots] = {};   // written by the finish (a worker under off-main produce), read at Present
		// Local-map tiles (bridge.h mapTile*): the request rides every kick until it changes; the answer is copied out by
		// the finish, like the mip feedback.
		std::uint32_t              m_mapReq = 0;
		std::int32_t               m_mapX = 0, m_mapY = 0;
		std::atomic<bool>          m_mapReady{ false };
		std::atomic<bool>          m_rainReady{ false };
		std::atomic<std::uint32_t> m_mapRep{ 0 };
		std::vector<std::uint8_t>  m_mapPixels;
		// Cumulative count of RPCs refused because the window was open (either channel).
		// Must stay 0 — nonzero means an unaudited call site fired mid-window (surfaced
		// as refuse= in the client's [hb] heartbeat, critical under frame-ahead where
		// the window spans the whole MW frame).
		unsigned m_windowRefusals;

		// Live render-scale: the current internal render resolution stamped into every render
		// RPC (kickoff / blocking). 0 ⇒ render at the host allocation size (default). Set by the
		// seam whenever the panel render-scale slider changes; persists across frames.
		std::uint32_t m_renderWidth = 0;
		std::uint32_t m_renderHeight = 0;

		// Statics near/far handover: MW's active exterior cell set + its cull reach, stamped into
		// every render RPC. Mask 0 (no centre cell) ⇒ the host keeps its old near-cut distance.
		std::int32_t m_nearCellX = 0;
		std::int32_t m_nearCellY = 0;
		std::uint32_t m_nearCellMask = 0;
		float m_nearCellReach = 0.0f;
		std::uint32_t m_nearRefsVersion = 0;
		float m_nearFwd[3] = { 0.0f, 1.0f, 0.0f };
		float m_ownLean[4] = {};
		std::uint32_t m_fogMapCount = 0;
		FogMapWire m_fogMaps[kFogMapMax] = {};
		VecId m_uiList = InvalidVector;
		std::uint32_t m_uiVertBytes = 0, m_uiIdxBytes = 0, m_uiRectBytes = 0;
		std::uint32_t m_keepFrame = 0;
		VecId m_pgiEmitList = InvalidVector, m_pgiEmitMMList = InvalidVector;
		std::uint32_t m_pgiEmitCount = 0, m_pgiEmitBytes = 0, m_pgiEmitMMCount = 0, m_pgiEmitMMBytes = 0;
		// Tier 1 overlap consent — see setClientSyncsOnFence. 0 = host must keep fence-waiting,
		// 1 = semaphore, 2 = event.
		std::uint32_t m_clientSyncsOnFence = 0;
		// TEST ONLY: bridge.h devGpuBurn for the next RenderFrame (MGE_STALL_TEST's host spike).
		std::uint32_t m_devGpuBurn = 0;
		// Mode-3 park sky re-anchor delta — see setSkyParkEyeDelta. 0 on the serial paths.
		float m_skyParkEyeDelta[4] = {};
		// G7: the player's grass-crush disc — see setPlayerCrush / bridge.h playerCrush. w = 0 by
		// default, which the host reads as "no player disc this frame".
		float m_playerCrush[4] = {};
		// S1 ATMOSPHERE: MW's live weather as parameters — see setWeather / bridge.h WeatherWire.
		// Zero-initialised, and `valid` 0 is exactly the "interior / no weather" answer, so a client
		// that never calls the setter ships a row the host correctly ignores.
		WeatherWire m_weather = {};
		float m_vista[16] = {};
		std::int64_t m_kicked = 0;      // the frame under way
		std::int64_t m_clock[4] = {};   // the last frame: kicked, taken up by the host, replied, collected here

		// Dev FSL hot-reload watcher: a child launched alongside the host and killed with it, opt-in
		// per install via an untracked mgeXE_fslwatch.txt next to Morrowind.exe (see startWatcher —
		// no dev path is compiled in). INVALID when not spawned, which is every shipped install.
		HANDLE m_watcherProcess;
		// Job object owning the watcher, with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: when THIS process
		// (Morrowind) dies — even on a hard exit where ~Client never runs — the OS closes the job
		// handle and kills the watcher. Belt-and-suspenders with stopWatcher's explicit Terminate.
		HANDLE m_watcherJob;

		// Dedicated GEOMETRY channel: a SECOND shared-mem Parameters + start/complete
		// events to the SAME host process. Bulk geometry uploads run here so they never
		// contend with the one-at-a-time cull/scene RPCs on the main channel — that
		// contention starved the upload flush at present time and left exteriors black
		// (draw list referenced slots whose geometry never shipped). One user only (the
		// present-thread flush), so no cross-thread races on this channel; the host
		// services both channels on a single thread (WFMO), so uploadGeometry never races
		// renderScene. Separate Parameters union ⇒ no interleaved-completion clobber.
		HANDLE m_geomSharedMem;
		HANDLE m_geomRpcStartEvent;
		HANDLE m_geomRpcCompleteEvent;
		HANDLE m_geomWaitHandles[2];   // {m_process, m_geomRpcCompleteEvent}
		Parameters* m_geomParameters;
		bool m_geomRpcPending;

		// Third channel: async texture STREAM (tasks/forge-async-texture-stream.md). Its own
		// Parameters + events, one batch in flight, polled — never waited on in a frame. Not
		// subject to the RenderFrame window rule: the host does not run the batch on its service
		// thread (a worker does), so a kick cannot serialise behind the host frame.
		HANDLE m_streamSharedMem;
		HANDLE m_streamRpcStartEvent;
		HANDLE m_streamRpcCompleteEvent;
		HANDLE m_streamWaitHandles[2];   // {m_process, m_streamRpcCompleteEvent}
		Parameters* m_streamParameters;
		bool m_streamRpcPending;

		bool beginRpc(Command command);
		bool beginGeomRpc(Command command);
		WakeReason waitGeomCompletion(DWORD ms = MaxWait);
		void startWatcher();   // dev FSL hot-reload watcher; no-op without the marker file
		void stopWatcher();

	public:
		// While another thread draws with this client alone (renderprocess.cpp, the fly-by): called before anyone else's RPC, returns once the line is free.
		static std::atomic<void (*)()> s_gate;
		static std::atomic<DWORD> s_gateOwner;
		static void passGate() { if (auto g = s_gate.load(); g && GetCurrentThreadId() != s_gateOwner.load()) { g(); } }
		// ...or in turns with it (s_shared). Every call that uses the main or the geometry channel holds a Turn from its first look at
		// the channel to its last look at the answer; the other thread draws in between. It takes the line only when nobody waits for
		// it, or (s_overdue) when it has had nothing for too long: a picture must not wait behind a hundred uploads in a row.
		static std::atomic<bool> s_shared, s_overdue;
		static std::atomic<int> s_asking;
		static std::atomic<DWORD> s_lineOwner;
		static std::recursive_mutex s_line;
		class Turn {
			bool m_held = false;
			DWORD m_before = 0;
		public:
			Turn() {
				passGate();
				if (!s_shared.load()) { return; }
				const DWORD me = GetCurrentThreadId();
				m_before = s_lineOwner.load();
				if (m_before != me) {
					for (int i = 0; i < 40 && s_overdue.load(); ++i) { Sleep(1); }
					m_before = 0;
				}
				s_asking.fetch_add(1);
				s_line.lock();
				s_asking.fetch_sub(1);
				s_lineOwner.store(me);
				m_held = true;
			}
			~Turn() { if (m_held) { s_lineOwner.store(m_before); s_line.unlock(); } }
			Turn(const Turn&) = delete;
			Turn& operator=(const Turn&) = delete;
		};
		bool frameWindowOpen() const { return m_frameWindowOpen; }
		Client();
		~Client();
		Client(const Client&) = delete;
		Client& operator=(const Client&) = delete;

		bool startServer(const char* executable);
		bool isServerActive();
		// True once a started host process has exited. Unlike isServerActive it keeps the handle open:
		// m_process is also slot 0 of the RPC wait arrays, so closing it under them would break every wait.
		bool serverExited() const {
			return m_process != INVALID_HANDLE_VALUE && WaitForSingleObject(m_process, 0) == WAIT_OBJECT_0;
		}

		// Async-window observability: total RPCs refused because the RenderFrame window
		// was open. Must read 0 in every run (see m_windowRefusals).
		unsigned windowRefusals() const { return m_windowRefusals; }

		/**
		* @brief Asynchronously allocate a shared vector.
		* @param elementSize The size in bytes of the type of element that will be stored in the vector.
		* @param windowSizeInElements The number of elements that will be visible in a single window of the client view.
		*                             The size of the window will be rounded up to a multiple of the system allocation granularity.
		* @param maxSizeInElements The maximum number of elements to reserve memory for in the vector. The size of the
		*                          reservation will be rounded up to a multiple of the system allocation granularity.
		* @param initialCapacity Number of elements to initially commit memory for.
		* @return Whether the RPC was issued successfully.
		*/
		bool allocVec(std::size_t elementSize, std::size_t windowSizeInElements, std::size_t maxSizeInElements, std::size_t initialCapacity);

		/**
		* @brief Await the result of a previous asynchronous vector allocation.
		* @return A VecView with a view into the vector on success, or std::nullopt on failure.
		*/
		template<typename T>
		std::optional<VecView<T>> awaitAllocVec() {
			assert(m_ipcParameters->command == Command::AllocVec);

			auto result = waitForCompletion();
			if (result != WakeReason::Complete) {
				LOG::logline("Vec allocation RPC failed");
				return std::nullopt;
			}

			auto& params = m_ipcParameters->params.allocVecParams;
			if (params.id == InvalidVector) {
				LOG::logline("Vec allocation rejected by server");
				return std::nullopt;
			}

			assert(sizeof(T) == params.elementSize);

			// recalculate elements per window
			auto windowElements = params.windowBytes / sizeof(T);
			VecView<T> view(params.id, static_cast<VecBase::VecShare*>(params.header32), static_cast<std::size_t>(windowElements), static_cast<std::size_t>(params.windowBytes),
				static_cast<std::size_t>((params.reservedBytes / params.windowBytes) * windowElements), static_cast<std::size_t>(params.reservedBytes), static_cast<std::size_t>(params.headerBytes));
			if (!view.init()) {
				return std::nullopt;
			}

			return view;
		}

		/**
		* @brief Synchronously allocate a shared vector.
		* @param windowSizeInElements The number of elements that will be visible in a single window of the client view.
		*                             The size of the window will be rounded up to a multiple of the system allocation granularity.
		* @param maxSizeInElements The maximum number of elements to reserve memory for in the vector. The size of the
		*                          reservation will be rounded up to a multiple of the system allocation granularity.
		* @param initialCapacity Number of elements to initially commit memory for.
		* @return A VecView with a view into the vector on success, or std::nullopt on failure.
		*/
		template<typename T>
		std::optional<VecView<T>> allocVecBlocking(std::size_t windowSizeInElements, std::size_t maxSizeInElements, std::size_t initialCapacity) {
			Turn turn;
			if (!allocVec(sizeof(T), windowSizeInElements, maxSizeInElements, initialCapacity)) {
				return std::nullopt;
			}

			return awaitAllocVec<T>();
		}

		/**
		* @brief Asynchronously deallocate a shared vector.
		* 
		* Make sure any VecViews of the vector are destroyed prior to this call, otherwise the deallocation will fail.
		* 
		* @param id The ID of the vector to deallocate.
		* @return Whether the RPC was issued successfully.
		*/
		bool freeVec(VecId id);

		/**
		* @brief Await the result of a previous vector deallocation request.
		* @return Whether the vector was actually freed.
		*/
		bool awaitFreeVec();

		/**
		* @brief Synchronously deallocate a shared vector.
		*
		* Make sure any VecViews of the vector are destroyed prior to this call, otherwise the deallocation will fail.
		*
		* @param id The ID of the vector to deallocate.
		* @return Whether the vector was actually freed.
		*/
		bool freeVecBlocking(VecId id);

		/**
		* @brief Asynchronously update mesh dynamic visibility flags.
		* @param flags ID of a shared vector which the client has filled with flags to be updated.
		* @return Whether the RPC was issued successfully.
		*/
		bool updateDynVis(VecId flags);
		bool updateNearRefs(VecId refs, std::uint32_t count, std::uint32_t version);

		/**
		* @brief Inform the server of distant static D3D resources.
		* @param distantStatics ID of a shared vector of DistantStatic objects.
		* @param distantSubsets ID of a shared vector of DistantSubset objects.
		* @return Whether the RPC was issued successfully.
		*/
		bool initDistantStatics(VecId distantStatics, VecId distantSubsets);

		/**
		* @brief Inform the server of distant landscape D3D resources.
		* @param landscapeBuffers ID of a shared vector of LandscapeBuffers objects. The server expects to process this
		*                         vector in parallel with the client, so the client must use start_write/end_write and
		*                         begin filling the vector after calling this method.
		* @return Whether the RPC was issued successfully.
		*/
		bool initLandscape(VecId landscapeBuffers);

		/**
		* @brief Update the current worldspace by informing the server of the player's current cell.
		* @param cellname The name of the player's current cell.
		* @return Whether the RPC was successful.
		*/
		bool setWorldSpaceBlocking(const std::string& cellname);

		/**
		* @brief Ask the Forge host to load its distant-land residency now rather than on the first
		*        exterior frame (DlPrewarm). The host acknowledges before doing the work, so this returns
		*        at once; the next RPC on any channel queues behind the load.
		* @return Whether the RPC was issued successfully.
		*/
		bool dlPrewarm();

		/**
		* @brief Asynchronously do a coarse search for visible meshes.
		* @param visibleSet ID of a shared vector of RenderMesh objects which will be populated with the results of the search.
		* @param viewFrustum The camera's current view frustum.
		* @param setFlags Flags indicating which types of meshes to search for. One or more of VIS_NEAR, VIS_FAR, VIS_VERY_FAR,
		*                 VIS_STATIC (= all 3 of the preceding flags), VIS_GRASS, or VIS_LAND.
		* @param sort The desired sorting of the result set, if any. If no sorting is requested (the default), the server will
		*             enable parallel writing on the vector, allowing the client to iterate over the results as they're
		*             populated, if desired (@ref VecView::start_read).
		* @return Whether the RPC was issued successfully.
		*/
		bool getVisibleMeshesCoarse(VecId visibleSet, const ViewFrustum& viewFrustum, DWORD setFlags, VisibleSetSort sort = VisibleSetSort::None);

		/**
		* @brief Asynchronously search for visible meshes.
		* @param visibleSet ID of a shared vector of RenderMesh objects which will be populated with the results of the search.
		* @param viewFrustum The camera's current view frustum.
		* @param viewSphere A sphere defining the region within the draw distance.
		* @param setFlags Flags indicating which types of meshes to search for. One or more of VIS_NEAR, VIS_FAR, VIS_VERY_FAR,
		*                 VIS_STATIC (= all 3 of the preceding flags), VIS_GRASS, or VIS_LAND.
		* @param sort The desired sorting of the result set, if any. If no sorting is requested (the default), the server will
		*             enable parallel writing on the vector, allowing the client to iterate over the results as they're
		*             populated, if desired (@ref VecView::start_read).
		* @return Whether the RPC was issued successfully.
		*/
		bool getVisibleMeshes(VecId visibleSet, const ViewFrustum& viewFrustum, const D3DXVECTOR4& viewSphere, DWORD setFlags, VisibleSetSort sort = VisibleSetSort::None);

		/**
		* @brief Batched 3-range variant of getVisibleMeshes. Runs all
		*        active range queries plus the sort in a single RPC so
		*        the server-side work can overlap with main-thread work
		*        between kick-off and the matching waitForCompletion.
		* @param rangeCount Number of active entries in the arrays (1..3).
		*                   Entries with setFlags=0 are skipped server-side.
		* @param reflSet Output vec for an optional piggybacked reflection-statics
		*                query, run independently of the 3 statics ranges into its
		*                own vec. reflFlags=0 (the default) disables it, leaving
		*                existing callers unchanged.
		*/
		bool getVisibleMeshesAllRanges(VecId visibleSet, std::uint8_t rangeCount,
			const ViewFrustum (&frustums)[3], const D3DXVECTOR4 (&spheres)[3],
			const DWORD (&setFlags)[3], VisibleSetSort sort,
			VecId reflSet = InvalidVector, DWORD reflFlags = 0,
			const ViewFrustum* reflFrustum = nullptr,
			const D3DXVECTOR4* reflSphere = nullptr,
			VisibleSetSort reflSort = VisibleSetSort::None);

		/**
		* @brief Asynchronously sort an already-populated visible set.
		* @param visibleSet ID of a filled shared vector of RenderMesh objects.
		* @param sort The type of sort desired.
		* @return Whether the RPC was issued successfully.
		*/
		bool sortVisibleSet(VecId visibleSet, VisibleSetSort sort);

		/**
		* @brief Present-seam spike: initialize the host-side renderer.
		* @param width Target width in pixels.
		* @param height Target height in pixels.
		* @param sharedTexture0 D3D9Ex shared RT handle for zero-copy (Milestone B); null ⇒ CPU readback (A).
		* @param sharedTexture1 Second shared RT handle to double-buffer (Milestone C); null ⇒ single-buffered.
		* @param outFramebufferHandle A path only: receives a file-mapping HANDLE for the W*H*4 pixel blob (null on B).
		* @param outFrameFenceHandle Tier 1: receives the host's SHARED D3D12 frame-fence NT handle
		*        (this process's value), or null if the host has none. Optional.
		* @param outFrameEventHandle Tier 1: receives the host's frame-complete EVENT handle (this
		*        process's value; set by the host when the frame's fence value is reached), or null. Optional.
		* @return Whether the host renderer initialized successfully (blocking).
		*/
		// outFramebufferHandle1 / outFrameEventHandle1 (P3): slot 1 of the host's shared RT + event
		// pair; the two above are slot 0's. The RenderFrame reply's rtSlot says which one a frame used.
		bool renderInitBlocking(std::uint32_t width, std::uint32_t height, std::uint32_t sampleCount,
			std::uint32_t anisoLevel, HANDLE sharedTexture0, HANDLE sharedTexture1, HANDLE* outFramebufferHandle,
			HANDLE* outFrameFenceHandle = nullptr, HANDLE* outFrameEventHandle = nullptr,
			HANDLE* outFramebufferHandle1 = nullptr, HANDLE* outFrameEventHandle1 = nullptr,
			std::uint32_t upscaleMode = 0, HANDLE* outKeptHandle = nullptr);

		/**
		* @brief Present-seam spike: render one frame into shared buffer targetIndex.
		* @param frameIndex Frame counter (for logging only).
		* @param targetIndex Which shared buffer to render into (0/1 for double-buffering).
		* @param outRenderMs Optional out-param: host-side render time in ms.
		* @return Whether the frame was rendered successfully (blocking).
		*/
		bool renderFrameBlocking(std::uint32_t frameIndex, std::uint32_t targetIndex, double* outRenderMs = nullptr);
		// P3.5: a frame with no world (loading screen, load menu): the host draws the UI list set by setNextUiList into
		// shared slot 0 and finishes before returning (D3D11 takeover only). Blocking (loading is not a hot path).
		bool renderUiOnlyBlocking(std::uint32_t uiClear);   // uiClear: RenderFrameParameters::uiClear

		/**
		* @brief M1c: render the cached opaque scene into the shared RT.
		* @param frameIndex Frame counter (logging).
		* @param viewProj 16 floats (D3DXMATRIX bytes, row-major) — the camera view*proj.
		* @param drawList Byte VecId of DrawItemWire[] (slot + world[16]); InvalidVector ⇒ triangle.
		* @param drawCount Number of draw items.
		* @param drawBytes Total bytes used in drawList.
		* @param outRenderMs Optional out: host render time (ms).
		* @return Whether the frame rendered (blocking).
		*/
		bool renderSceneBlocking(std::uint32_t frameIndex, const float* viewProj,
			const float* lighting,
			VecId drawList, std::uint32_t drawCount, std::uint32_t drawBytes,
			VecId skinnedList, std::uint32_t skinnedCount, std::uint32_t skinnedBytes,
			VecId multiMapList, std::uint32_t multiMapCount, std::uint32_t multiMapBytes,
			VecId lightList, std::uint32_t lightCount, std::uint32_t lightBytes,
			VecId skyList, std::uint32_t skyCount, std::uint32_t skyBytes,
			VecId alphaList = InvalidVector, std::uint32_t alphaCount = 0, std::uint32_t alphaBytes = 0,
			VecId capturedAlpha = InvalidVector, std::uint32_t capturedVertBytes = 0, std::uint32_t capturedIdxBytes = 0,
			std::uint32_t debugMode = 0,
			const DevInput* devInput = nullptr,
			const float* waterParams = nullptr, std::uint32_t waterEnabled = 0,
			const FPFrame* fp = nullptr,
			const float* actorRipples = nullptr, std::uint32_t actorRippleCount = 0,
			double* outRenderMs = nullptr);

		/**
		* @brief Async-frame split: copy the frame params into shared memory and start the
		*        host RenderFrame WITHOUT waiting. The host renders frame N while the caller
		*        continues MW's own frame-N work. Opens the IPC-free window: until the paired
		*        renderSceneFinish, every other RPC on either channel is refused loudly.
		*        Same arguments as renderSceneBlocking (minus outRenderMs, which the finish
		*        returns). All pointer args are copied before return — no lifetime coupling.
		* @return Whether the RPC was issued (host running). On false, no window is open.
		*/
		bool renderSceneKickoff(std::uint32_t frameIndex, const float* viewProj,
			const float* lighting,
			VecId drawList, std::uint32_t drawCount, std::uint32_t drawBytes,
			VecId skinnedList, std::uint32_t skinnedCount, std::uint32_t skinnedBytes,
			VecId multiMapList, std::uint32_t multiMapCount, std::uint32_t multiMapBytes,
			VecId lightList, std::uint32_t lightCount, std::uint32_t lightBytes,
			VecId skyList, std::uint32_t skyCount, std::uint32_t skyBytes,
			VecId alphaList = InvalidVector, std::uint32_t alphaCount = 0, std::uint32_t alphaBytes = 0,
			VecId capturedAlpha = InvalidVector, std::uint32_t capturedVertBytes = 0, std::uint32_t capturedIdxBytes = 0,
			std::uint32_t debugMode = 0,
			const DevInput* devInput = nullptr,
			const float* waterParams = nullptr, std::uint32_t waterEnabled = 0,
			const FPFrame* fp = nullptr,
			const float* actorRipples = nullptr, std::uint32_t actorRippleCount = 0);

		/**
		* @brief Async-frame split: wait for the RenderFrame started by renderSceneKickoff.
		*        The host fence-waits before replying, so on return the shared RT is
		*        GPU-complete and quiescent (safe to copy). Closes the IPC-free window
		*        unconditionally, even on failure.
		* @param outRenderMs Optional out: host-side render time in ms.
		* @return Whether the frame rendered (bytesWritten > 0).
		*/
		// outTimings (optional): the host's CPU/GPU phase split for the frame just drained, for
		// Tracy plots — see ipc/hostframetimings.h. Zeroed by the host on a failed frame.
		// outFrameFenceValue (Tier 1): the SHARED frame-fence value the host signalled for this
		// frame's submit. Since the host stopped fence-waiting its own frame, the completion no
		// longer implies the GPU has finished — the caller must wait this value on the imported
		// timeline semaphore before reading the shared RT. 0 ⇒ no sync object available.
		// outRtSlot (P3): which of the host's two shared RTs (and frame events) this frame used.
		bool renderSceneFinish(double* outRenderMs = nullptr, HostFrameTimings* outTimings = nullptr,
			std::uint64_t* outFrameFenceValue = nullptr, std::uint32_t* outRtSlot = nullptr,
			bool keepWindow = false);

		// KEEP-ALIVE FRAMES (tasks/forge-mw-loader.md): the last kicked frame once more, from the parameters and lists still
		// in shared memory, with a new clock and camera. Only between a renderSceneFinish(keepWindow = true) and
		// closeFrameWindow(): the IPC-free window stays up throughout, so an RPC from another thread is refused, as it is
		// under any frame in flight. False = no such frame any more (another RPC used the parameter block).
		struct AgainPatch {
			float viewProj[16];
			float shadeEye[3];         // lighting[20..22]
			float simTime;             // lighting[32]
			float skyParkEyeDelta[3];
			float playerStep[2];       // added to the grass-crush disc
		};
		bool renderSceneAgain(const AgainPatch& patch);
		void closeFrameWindow() { m_frameWindowOpen = false; }

		// The warm hold (bridge.h giHold) of the last RenderFrame that completed.
		bool giHold() const { return m_giHold.load(std::memory_order_relaxed); }
		// Local-map tiles (bridge.h mapTile*), main thread. One request at a time: ask again once mapTileDone() has answered.
		bool rainReady() const { return m_rainReady.load(std::memory_order_relaxed); }   // the host draws the rain itself
		bool mapTileReady() const { return m_mapReady.load(std::memory_order_relaxed); }
		void requestMapTile(std::uint32_t serial, std::int32_t x, std::int32_t y) { m_mapReq = serial; m_mapX = x; m_mapY = y; }
		const std::uint8_t* mapTileDone(std::uint32_t serial) const {   // null until the host's answer to this request is here
			return (serial != 0u && m_mapRep.load(std::memory_order_acquire) == serial) ? m_mapPixels.data() : nullptr;
		}
		// Mip feedback (bridge.h mipFeedbackW): the last window's sampled widths. Returns the window serial (0 = none);
		// copies into out (kMipFeedbackSlots entries) only when it differs from haveSerial.
		std::uint32_t mipFeedback(std::uint32_t haveSerial, std::uint16_t* out) {
			const std::uint32_t s = m_mipSerial.load(std::memory_order_acquire);
			if (s == 0u || s == haveSerial) { return s; }
			std::lock_guard<std::mutex> lk(m_mipMx);
			std::memcpy(out, m_mipW, sizeof(m_mipW));
			return m_mipSerial.load(std::memory_order_relaxed);
		}

		/**
		* @brief M1b: upload a batch of static opaque meshes to the Forge host.
		* @param blob A byte VecId filled with partCount packed parts (GeomPartWire+verts+indices).
		* @param partCount Number of parts packed in the blob.
		* @param byteCount Total bytes used in the blob.
		* @param outUploaded Optional out: parts the host actually built.
		* @return True if the host built every part (blocking).
		*/
		bool geomUploadBlocking(VecId blob, std::uint32_t partCount, std::uint32_t byteCount, std::uint32_t* outUploaded = nullptr);
		bool texUploadBlocking(VecId blob, std::uint32_t texCount, std::uint32_t byteCount, std::uint32_t* outUploaded = nullptr);

		// Async stream lane (third channel). Kick refuses while a batch is in flight. Poll never
		// blocks: false = still in flight (or nothing pending); true = the batch completed and
		// built/failedMask hold its receipt. Drain blocks until any pending batch completes (shutdown,
		// device re-init) and discards the receipt. False from Kick/Drain = host gone or channel down.
		bool streamUploadKick(VecId blob, std::uint32_t texCount, std::uint32_t byteCount);
		bool streamUploadPoll(std::uint32_t* outBuilt, std::uint32_t* outFailedMask);
		bool streamUploadDrain();
		bool streamUploadPending() const { return m_streamRpcPending; }

		// True if an RPC has been issued and not yet awaited. Use this to avoid
		// issuing a blocking RPC that would drain (steal) a pending async RPC's
		// completion — e.g. the geometry flush defers a frame rather than clobber
		// the shared Parameters union mid-pairing.
		bool isRpcPending() const { return m_isRpcPending; }

		// Live render-scale: stamp the current internal render resolution into every subsequent
		// render RPC. Persists until changed. 0,0 ⇒ host renders at its full allocation size.
		void setNextRenderSize(std::uint32_t w, std::uint32_t h) { m_renderWidth = w; m_renderHeight = h; }

		// Statics near/far handover: stamp MW's active exterior cell set (centre grid coords +
		// a 9-bit LOADED mask, bit (dy+1)*3 + (dx+1)) and its cull reach into every subsequent
		// render RPC. Refreshed per frame by the seam; mask 0 disables the host's ownership gate.
		void setNextNearCells(std::int32_t cx, std::int32_t cy, std::uint32_t mask, float reach,
		                      std::uint32_t nearRefsVersion, const float fwd[3]) {
			m_nearCellX = cx; m_nearCellY = cy; m_nearCellMask = mask; m_nearCellReach = reach;
			m_nearRefsVersion = nearRefsVersion;
			m_nearFwd[0] = fwd[0]; m_nearFwd[1] = fwd[1]; m_nearFwd[2] = fwd[2];
		}

		// FP3: the lean of the payload about to be kicked (bridge.h ownLean).
		void setNextOwnLean(const float lean[4]) { for (int i = 0; i < 4; ++i) { m_ownLean[i] = lean[i]; } }

		// NIF FOG_MAP effects of the payload about to be kicked (bridge.h fogMaps); count 0 = none.
		void setNextFogMaps(std::uint32_t count, const FogMapWire* maps) {
			m_fogMapCount = count < kFogMapMax ? count : kFogMapMax;
			for (std::uint32_t i = 0; i < m_fogMapCount; ++i) { m_fogMaps[i] = maps[i]; }
		}

		// Tier 1: tell the host which sync object we will wait before copying the shared RT, i.e.
		// whether it may return from renderScene without settling its own frame: 0 = none (host
		// settles), 1 = imported timeline semaphore, 2 = CPU wait on the host's frame event. Set once
		// at seam bring-up and stamped into every render RPC. Defaults 0 so a client that never calls
		// it can never be handed a half-drawn frame.
		void setClientSyncsOnFence(std::uint32_t mode) { m_clientSyncsOnFence = mode; }
		void setDevGpuBurn(std::uint32_t copies) { m_devGpuBurn = copies; }
		void setNextKeepFrame(std::uint32_t mode) { m_keepFrame = mode; }   // P3.1 (bridge.h keepFrame: 0/1/2)

		// Host-drawn UI (tasks/forge-host-ui.md P1): the vec holding this kick's captured UI and its
		// two byte counts. Stamped into the NEXT render RPC only, then cleared, so a frame that
		// captured no UI never re-ships a stale list.
		void setNextUiList(VecId id, std::uint32_t vertBytes, std::uint32_t idxBytes, std::uint32_t rectBytes = 0) {
			m_uiList = id; m_uiVertBytes = vertBytes; m_uiIdxBytes = idxBytes; m_uiRectBytes = rectBytes;
		}
		// Probe-GI near emitters (bridge.h pgiEmitList): stamped into the NEXT render RPC only,
		// then cleared, the same contract as the UI list.
		void setNextPgiEmitters(VecId list, std::uint32_t count, std::uint32_t bytes,
		                        VecId mmList, std::uint32_t mmCount, std::uint32_t mmBytes) {
			m_pgiEmitList = list; m_pgiEmitCount = count; m_pgiEmitBytes = bytes;
			m_pgiEmitMMList = mmList; m_pgiEmitMMCount = mmCount; m_pgiEmitMMBytes = mmBytes;
		}

		// (eyeNow - bakeEye), the mode-3 park delta the sky payload was pre-cancelled by. The host
		// needs it to place the REFLECT pass's sky mirror plane at the FIRE-time camera height rather
		// than the bake one — see bridge.h's skyParkEyeDelta. A setter rather than another
		// renderSceneKickoff parameter: that signature is already 30 arguments wide, and this is set
		// at exactly one site (the same block that applies the pre-cancel, so the two cannot drift).
		// Defaults zero, which is the correct value for every serial path.
		void setSkyParkEyeDelta(float x, float y, float z) {
			m_skyParkEyeDelta[0] = x; m_skyParkEyeDelta[1] = y; m_skyParkEyeDelta[2] = z;
		}

		// G7: the player's grass-crush point (world position + a PRESENCE flag, not a radius — the
		// radius is a host knob; see bridge.h), stamped into every subsequent render RPC. A setter
		// for the same reason setSkyParkEyeDelta is one — renderSceneKickoff's signature is already
		// 30 arguments wide — and needed at all because IN FIRST PERSON THE PLAYER HAS NO SKINNED
		// DRAWS for the host to harvest a disc from. present = false (the default) is the right
		// answer in interiors and menus.
		void setPlayerCrush(float x, float y, float z, bool present) {
			m_playerCrush[0] = x; m_playerCrush[1] = y;
			m_playerCrush[2] = z; m_playerCrush[3] = present ? 1.0f : 0.0f;
		}

		// S1 ATMOSPHERE: this frame's weather row, stamped into every subsequent render RPC. A
		// setter for the same reason the two above are setters — renderSceneKickoff's signature is
		// already 30 arguments wide — and the whole row travels as ONE struct so a lane can never be
		// half-updated. Call clearWeather() (or ship valid = 0) in interiors and menus; the default
		// is already that.
		void setWeather(const WeatherWire& w) { m_weather = w; }
		// The last finished frame, ms: until the host took it up, in the host, from its reply until collected here.
		void lastFrameLegs(double out[3]) const {
			LARGE_INTEGER f;
			QueryPerformanceFrequency(&f);
			for (int i = 0; i < 3; ++i) { out[i] = 1000.0 * (double)(m_clock[i + 1] - m_clock[i]) / (double)f.QuadPart; }
		}
		void setNextVista(const float v[16]) { std::memcpy(m_vista, v, sizeof m_vista); }   // the next kick only (bridge.h vista)
		// The parameters of the last kicked world frame (a menu vista is saved from them); null before the first.
		// From where a finished picture was seen, by its fence: the frame asked for last is one or two further on than the one on its way to the window.
		struct SeenFrom { std::uint64_t fence = 0; float viewProj[16] = {}; float eye[3] = {}; };
		SeenFrom m_seen[8];
		unsigned m_seenNext = 0;
		const SeenFrom* seenFrom(std::uint64_t fence) const {
			for (const SeenFrom& s : m_seen) { if (fence && s.fence == fence) { return &s; } }
			return nullptr;
		}
		const RenderFrameParameters* lastFrame() const {
			return m_lastFrameParams.size() == sizeof(RenderFrameParameters) ? reinterpret_cast<const RenderFrameParameters*>(m_lastFrameParams.data()) : nullptr;
		}
		void clearWeather() { m_weather = WeatherWire{}; }

		WakeReason waitForCompletion(DWORD ms = MaxWait);

		/**
		* @brief Wait for the current RPC to complete, but only if one is
		*        actually pending. Returns Complete immediately when no RPC
		*        is outstanding. Use this (rather than waitForCompletion) when
		*        an earlier interleaved RPC may already have drained the
		*        completion you were waiting for — otherwise waitForCompletion
		*        blocks on an event nobody will signal and times out at MaxWait.
		*/
		WakeReason tryWaitForCompletion(DWORD ms = MaxWait);
	};
}