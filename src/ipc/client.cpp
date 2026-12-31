#include "../support/xespaths.h"
#include "client.h"
#include "support/log.h"

#include <cassert>
#include <cstdio>
#include <cstring>

extern float g_displayGamma[4];   // proxydx/d3d8device.cpp: MW's gamma slider in software

// ideally this would go in beginRpc, but we can't put it there because we
// need to check that the previous command has finished before we start
// manipulating parameters
//
// ASYNC-FRAME WINDOW GUARD: between renderSceneKickoff and renderSceneFinish the
// RenderFrame RPC is deliberately left pending while the client does its own frame
// work. Any other RPC in that window would drain (steal) the RenderFrame completion
// and clobber the shared Parameters union mid-frame — a silent desync that surfaces
// as a 60s IPC timeout frames later. Fail LOUD instead: refuse the RPC and log.
#define WAIT_FOR_PREVIOUS_COMMAND Turn lineTurn; { \
	if (m_frameWindowOpen) { \
		++m_windowRefusals; \
		LOG::logline("!! IPC RPC attempted inside the async RenderFrame window (would clobber the pending frame)"); \
		return false; \
	} \
	if (tryWaitForCompletion() != WakeReason::Complete) { \
		return false; \
	} \
}

namespace IPC {
	std::atomic<void (*)()> Client::s_gate{ nullptr };
	std::atomic<DWORD> Client::s_gateOwner{ 0 };
	std::atomic<bool> Client::s_shared{ false }, Client::s_overdue{ false };
	std::atomic<int> Client::s_asking{ 0 };
	std::atomic<DWORD> Client::s_lineOwner{ 0 };
	std::recursive_mutex Client::s_line;
	Client::Client() :
		m_process(INVALID_HANDLE_VALUE),
		m_sharedMem(INVALID_HANDLE_VALUE),
		m_rpcStartEvent(INVALID_HANDLE_VALUE),
		m_rpcCompleteEvent(INVALID_HANDLE_VALUE),
		m_ipcParameters(nullptr),
		m_isRpcPending(false),
		m_frameWindowOpen(false),
		m_windowRefusals(0),
		m_watcherProcess(INVALID_HANDLE_VALUE),
		m_watcherJob(NULL),
		m_geomSharedMem(INVALID_HANDLE_VALUE),
		m_geomRpcStartEvent(INVALID_HANDLE_VALUE),
		m_geomRpcCompleteEvent(INVALID_HANDLE_VALUE),
		m_geomParameters(nullptr),
		m_geomRpcPending(false),
		m_streamSharedMem(INVALID_HANDLE_VALUE),
		m_streamRpcStartEvent(INVALID_HANDLE_VALUE),
		m_streamRpcCompleteEvent(INVALID_HANDLE_VALUE),
		m_streamParameters(nullptr),
		m_streamRpcPending(false)
	{
		m_geomWaitHandles[0] = INVALID_HANDLE_VALUE;
		m_geomWaitHandles[1] = INVALID_HANDLE_VALUE;
		m_streamWaitHandles[0] = INVALID_HANDLE_VALUE;
		m_streamWaitHandles[1] = INVALID_HANDLE_VALUE;
	}

	Client::~Client() {
		stopWatcher();
		if (m_process != INVALID_HANDLE_VALUE) {
			TerminateProcess(m_process, 0);
			CloseHandle(m_process);
			m_process = INVALID_HANDLE_VALUE;
		}

		if (m_ipcParameters != nullptr) {
			UnmapViewOfFile(m_ipcParameters);
			m_ipcParameters = nullptr;
		}

		CleanupHandle(m_sharedMem);
		CleanupHandle(m_rpcStartEvent);
		CleanupHandle(m_rpcCompleteEvent);

		if (m_geomParameters != nullptr) {
			UnmapViewOfFile(m_geomParameters);
			m_geomParameters = nullptr;
		}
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

	bool Client::isServerActive() {
		if (m_process != INVALID_HANDLE_VALUE) {
			if (WaitForSingleObject(m_process, 0) == WAIT_OBJECT_0) {
				// the host process was started but is no longer running
				CloseHandle(m_process);
				m_process = INVALID_HANDLE_VALUE;
				return false;
			}

			return true;
		}

		return false;
	}

	void Client::startWatcher() {
		// Dev-only FSL hot-reload watcher: recompiles + deploys shaders on save so the host's
		// dxil-mtime auto-reload makes edit->live automatic.
		//
		// Opt-in PER INSTALL via a marker file next to the running Morrowind.exe:
		//
		//     fslwatch.txt   — one line, the command to run, e.g.
		//     "<...>\python.exe" "<repo>\mgeHost64\shaders\watch_shaders.py" "<install>\DIRECT3D12"
		//
		// So every machine-specific path — and every developer's user name — lives in an UNTRACKED
		// file on the dev box, not in this source and not in the shipped mgexes.dll. It used to be a
		// pair of hardcoded absolute paths, which meant `strings mgexes.dll` handed every player the
		// build machine's profile path. A shipped install has no marker file and starts nothing; and
		// because the marker is per-DIRECTORY, a release install on the same dev machine stays quiet
		// without this code having to pattern-match install paths (the old gate (2)).
		//
		// Not new attack surface: anything that can write next to Morrowind.exe can already replace
		// mgexes.dll outright.
		char cmd[1024] = { 0, };
		{
			char marker[MAX_PATH];
			DWORD n = GetModuleFileNameA(NULL, marker, MAX_PATH);
			if (n == 0 || n >= MAX_PATH) { return; }
			char* slash = std::strrchr(marker, '\\');
			if (slash == nullptr) { return; }
			static const char kMarkerName[] = XES_DIR "fslwatch.txt";
			if (std::size_t(slash + 1 - marker) + sizeof(kMarkerName) > MAX_PATH) { return; }
			std::strcpy(slash + 1, kMarkerName);

			HANDLE f = CreateFileA(marker, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
			                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
			if (f == INVALID_HANDLE_VALUE) { return; }   // no marker → not a dev install, no watcher
			DWORD got = 0;
			const BOOL read = ReadFile(f, cmd, sizeof(cmd) - 1, &got, NULL);
			CloseHandle(f);
			if (!read) { return; }
			cmd[got] = 0;
			for (DWORD i = 0; i < got; ++i) {          // first line only
				if (cmd[i] == '\r' || cmd[i] == '\n') { cmd[i] = 0; break; }
			}
		}
		char* run = cmd;
		while (*run != 0 && (unsigned char)*run <= ' ') { ++run; }
		for (std::size_t len = std::strlen(run); len > 0 && (unsigned char)run[len - 1] <= ' '; --len) {
			run[len - 1] = 0;
		}
		if (*run == 0) { return; }   // empty marker = deliberately disabled

		// Job object so the watcher dies with us even on a hard exit (~Client may not run): the OS
		// kills every process in the job when the last handle to it closes, i.e. when WE terminate.
		m_watcherJob = CreateJobObjectA(NULL, NULL);
		if (m_watcherJob) {
			JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli = {};
			jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
			SetInformationJobObject(m_watcherJob, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
		}
		STARTUPINFOA si = {}; si.cb = sizeof(si);
		// Start the console MINIMIZED and WITHOUT activating it, so it never steals focus from the game
		// or sits on top of it (CREATE_NEW_CONSOLE alone made a normal foreground window).
		si.dwFlags     = STARTF_USESHOWWINDOW;
		si.wShowWindow = SW_SHOWMINNOACTIVE;
		PROCESS_INFORMATION pi = {};
		// lpApplicationName = NULL: the marker line IS the command line, quotes and all, so the
		// interpreter and its arguments are the dev's choice and nothing is assumed here.
		// CREATE_NEW_CONSOLE keeps the watcher's own log window (minimized, per si above). Suspended so
		// we can assign it to the job BEFORE it runs.
		if (CreateProcessA(NULL, run, NULL, NULL, FALSE, CREATE_NEW_CONSOLE | CREATE_SUSPENDED, NULL, NULL, &si, &pi)) {
			if (m_watcherJob) { AssignProcessToJobObject(m_watcherJob, pi.hProcess); }
			ResumeThread(pi.hThread);
			m_watcherProcess = pi.hProcess;
			CloseHandle(pi.hThread);
			LOG::logline("FSL hot-reload watcher started (PID %u, minimized)", pi.dwProcessId);
		} else {
			LOG::winerror("Failed to start FSL hot-reload watcher");
			if (m_watcherJob) { CloseHandle(m_watcherJob); m_watcherJob = NULL; }
		}
	}

	void Client::stopWatcher() {
		if (m_watcherProcess != INVALID_HANDLE_VALUE) {
			TerminateProcess(m_watcherProcess, 0);
			CloseHandle(m_watcherProcess);
			m_watcherProcess = INVALID_HANDLE_VALUE;
		}
		if (m_watcherJob) {
			CloseHandle(m_watcherJob);   // KILL_ON_JOB_CLOSE finishes off the watcher if Terminate missed it
			m_watcherJob = NULL;
		}
	}

	bool Client::startServer(const char* executable) {
		STARTUPINFO startupInfo = {};
		PROCESS_INFORMATION processInfo = {};
		char strHandles[256] = { 0, };

		if (isServerActive()) {
			TerminateProcess(m_process, 0);
			CloseHandle(m_process);
			m_process = INVALID_HANDLE_VALUE;
			stopWatcher();   // kill the old watcher too; startWatcher() re-spawns below
		}

		CleanupHandle(m_sharedMem);
		CleanupHandle(m_rpcStartEvent);
		CleanupHandle(m_rpcCompleteEvent);

		// make the mapping handle inheritable
		SECURITY_ATTRIBUTES attrsAllowInherit = {
			sizeof(SECURITY_ATTRIBUTES), NULL, TRUE
		};
		m_sharedMem = CreateFileMappingA(INVALID_HANDLE_VALUE, &attrsAllowInherit, PAGE_READWRITE, 0, sizeof(Parameters), NULL);
		if (m_sharedMem == NULL) {
			LOG::winerror("Failed to create shared memory region");
			goto failedOnCreateMapping;
		}

		m_ipcParameters = static_cast<Parameters*>(MapViewOfFile(m_sharedMem, FILE_MAP_ALL_ACCESS, 0, 0, 0));
		if (m_ipcParameters == nullptr) {
			LOG::winerror("Failed to map shared memory region");
			goto failedOnMap;
		}

		ZeroMemory(m_ipcParameters, sizeof(Parameters));

		// get other handles the server will need
		HANDLE thisProcess;
		if (!DuplicateHandle(GetCurrentProcess(), GetCurrentProcess(), GetCurrentProcess(), &thisProcess, 0, TRUE, DUPLICATE_SAME_ACCESS)) {
			LOG::winerror("Failed to duplicate current process handle");
			goto failedOnProcessHandle;
		}

		m_rpcStartEvent = CreateEventA(&attrsAllowInherit, FALSE, FALSE, NULL);
		if (m_rpcStartEvent == NULL) {
			LOG::winerror("Failed to create RPC start event");
			goto failedOnCreateEvent;
		}

		m_rpcCompleteEvent = CreateEventA(&attrsAllowInherit, FALSE, FALSE, NULL);
		if (m_rpcCompleteEvent == NULL) {
			LOG::winerror("Failed to create RPC complete event");
			goto failedOnCreateCompleteEvent;
		}

		// --- Dedicated geometry channel: second Parameters region + start/complete events ---
		m_geomSharedMem = CreateFileMappingA(INVALID_HANDLE_VALUE, &attrsAllowInherit, PAGE_READWRITE, 0, sizeof(Parameters), NULL);
		if (m_geomSharedMem == NULL) {
			LOG::winerror("Failed to create geometry shared memory region");
			goto failedOnGeomMapping;
		}
		m_geomParameters = static_cast<Parameters*>(MapViewOfFile(m_geomSharedMem, FILE_MAP_ALL_ACCESS, 0, 0, 0));
		if (m_geomParameters == nullptr) {
			LOG::winerror("Failed to map geometry shared memory region");
			goto failedOnGeomMap;
		}
		ZeroMemory(m_geomParameters, sizeof(Parameters));
		m_geomRpcStartEvent = CreateEventA(&attrsAllowInherit, FALSE, FALSE, NULL);
		if (m_geomRpcStartEvent == NULL) {
			LOG::winerror("Failed to create geometry RPC start event");
			goto failedOnGeomStartEvent;
		}
		m_geomRpcCompleteEvent = CreateEventA(&attrsAllowInherit, FALSE, FALSE, NULL);
		if (m_geomRpcCompleteEvent == NULL) {
			LOG::winerror("Failed to create geometry RPC complete event");
			goto failedOnGeomCompleteEvent;
		}

		// --- Async texture STREAM channel: third Parameters region + start/complete events ---
		m_streamSharedMem = CreateFileMappingA(INVALID_HANDLE_VALUE, &attrsAllowInherit, PAGE_READWRITE, 0, sizeof(Parameters), NULL);
		if (m_streamSharedMem == NULL) {
			LOG::winerror("Failed to create stream shared memory region");
			goto failedOnStreamMapping;
		}
		m_streamParameters = static_cast<Parameters*>(MapViewOfFile(m_streamSharedMem, FILE_MAP_ALL_ACCESS, 0, 0, 0));
		if (m_streamParameters == nullptr) {
			LOG::winerror("Failed to map stream shared memory region");
			goto failedOnStreamMap;
		}
		ZeroMemory(m_streamParameters, sizeof(Parameters));
		m_streamRpcStartEvent = CreateEventA(&attrsAllowInherit, FALSE, FALSE, NULL);
		if (m_streamRpcStartEvent == NULL) {
			LOG::winerror("Failed to create stream RPC start event");
			goto failedOnStreamStartEvent;
		}
		m_streamRpcCompleteEvent = CreateEventA(&attrsAllowInherit, FALSE, FALSE, NULL);
		if (m_streamRpcCompleteEvent == NULL) {
			LOG::winerror("Failed to create stream RPC complete event");
			goto failedOnStreamCompleteEvent;
		}
		m_streamRpcPending = false;

		std::sprintf(strHandles, "%p %p %p %p %p %p %p %p %p %p", m_sharedMem, thisProcess, m_rpcStartEvent, m_rpcCompleteEvent,
			m_geomSharedMem, m_geomRpcStartEvent, m_geomRpcCompleteEvent,
			m_streamSharedMem, m_streamRpcStartEvent, m_streamRpcCompleteEvent);
		if (!CreateProcessA(executable, strHandles, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &startupInfo, &processInfo)) {
			LOG::winerror("Failed to start 64-bit host process %s", executable);
			goto failedOnCreateProcess;
		}

		m_process = processInfo.hProcess;
		// don't care about thread handle
		CloseHandle(processInfo.hThread);
		m_geomWaitHandles[0] = m_process;
		m_geomWaitHandles[1] = m_geomRpcCompleteEvent;
		m_streamWaitHandles[0] = m_process;
		m_streamWaitHandles[1] = m_streamRpcCompleteEvent;

		LOG::logline("64-bit host process started (PID %u)", processInfo.dwProcessId);

		startWatcher();   // dev: FSL hot-reload watcher rides the host's lifecycle (no-op in shipped tree)

		// wait for the server to finish bootstrapping
		if (waitForCompletion() == WakeReason::Complete) {
			return true;
		}

		LOG::logline("Failed waiting for 64-bit host process to initialize");

	failedOnCreateProcess:
		CleanupHandle(m_streamRpcCompleteEvent);
	failedOnStreamCompleteEvent:
		CleanupHandle(m_streamRpcStartEvent);
	failedOnStreamStartEvent:
		UnmapViewOfFile(m_streamParameters);
		m_streamParameters = nullptr;
	failedOnStreamMap:
		CloseHandle(m_streamSharedMem);
		m_streamSharedMem = INVALID_HANDLE_VALUE;
	failedOnStreamMapping:
		CleanupHandle(m_geomRpcCompleteEvent);
	failedOnGeomCompleteEvent:
		CleanupHandle(m_geomRpcStartEvent);
	failedOnGeomStartEvent:
		UnmapViewOfFile(m_geomParameters);
		m_geomParameters = nullptr;
	failedOnGeomMap:
		CloseHandle(m_geomSharedMem);
		m_geomSharedMem = INVALID_HANDLE_VALUE;
	failedOnGeomMapping:
		CleanupHandle(m_rpcCompleteEvent);
	failedOnCreateCompleteEvent:
		CleanupHandle(m_rpcStartEvent);
	failedOnCreateEvent:
		CloseHandle(thisProcess);
	failedOnProcessHandle:
		UnmapViewOfFile(m_ipcParameters);
		m_ipcParameters = nullptr;
	failedOnMap:
		CloseHandle(m_sharedMem);
	failedOnCreateMapping:
		m_sharedMem = INVALID_HANDLE_VALUE;
		return false;
	}

	bool Client::beginRpc(Command command) {
		if (m_isRpcPending) {
			LOG::logline("Attempted RPC while another RPC was still in progress");
			return false;
		}

		// clear any unprocessed completion events
		ResetEvent(m_rpcCompleteEvent);

		m_frameParamsLive = false;   // the parameter block is a union: renderSceneKickoff/Again set it again
		m_ipcParameters->command = command;
		if (!SetEvent(m_rpcStartEvent)) {
			LOG::winerror("Failed to set RPC start event");
			return false;
		}

		m_isRpcPending = true;
		return true;
	}

	bool Client::allocVec(std::size_t elementSize, std::size_t windowSizeInElements, std::size_t maxSizeInElements, std::size_t initialCapacity) {
		WAIT_FOR_PREVIOUS_COMMAND;

		auto& params = m_ipcParameters->params.allocVecParams;
		params.elementSize = elementSize;
		params.windowSizeInElements = windowSizeInElements;
		params.maxCapacityInElements = maxSizeInElements;
		params.initialCapacity = initialCapacity;
		return beginRpc(Command::AllocVec);
	}

	bool Client::freeVec(VecId id) {
		WAIT_FOR_PREVIOUS_COMMAND;

		m_ipcParameters->params.freeVecParams.id = id;
		return beginRpc(Command::FreeVec);
	}

	bool Client::awaitFreeVec() {
		assert(m_ipcParameters->command == Command::FreeVec);

		if (waitForCompletion() != WakeReason::Complete) {
			LOG::logline("Vec free RPC failed");
			return false;
		}

		return m_ipcParameters->params.freeVecParams.wasFreed;
	}

	bool Client::freeVecBlocking(VecId id) {
		Turn turn;
		if (!freeVec(id)) {
			return false;
		}

		return awaitFreeVec();
	}

	bool Client::updateDynVis(VecId id) {
		WAIT_FOR_PREVIOUS_COMMAND;

		m_ipcParameters->params.dynVisParams.id = id;
		return beginRpc(Command::UpdateDynVis);
	}

	bool Client::updateNearRefs(VecId id, std::uint32_t count, std::uint32_t version) {
		WAIT_FOR_PREVIOUS_COMMAND;

		m_ipcParameters->params.nearRefsParams.id = id;
		m_ipcParameters->params.nearRefsParams.count = count;
		m_ipcParameters->params.nearRefsParams.version = version;
		return beginRpc(Command::UpdateNearRefs);
	}

	bool Client::initDistantStatics(VecId distantStatics, VecId distantSubsets) {
		WAIT_FOR_PREVIOUS_COMMAND;

		auto& params = m_ipcParameters->params.distantStaticParams;
		params.distantStatics = distantStatics;
		params.distantSubsets = distantSubsets;
		return beginRpc(Command::InitDistantStatics);
	}

	bool Client::initLandscape(VecId landscapeBuffers) {
		WAIT_FOR_PREVIOUS_COMMAND;

		m_ipcParameters->params.initLandscapeParams.buffers = landscapeBuffers;
		return beginRpc(Command::InitLandscape);
	}

	bool Client::setWorldSpaceBlocking(const std::string& cellname) {
		WAIT_FOR_PREVIOUS_COMMAND;

		auto& params = m_ipcParameters->params.worldSpaceParams;
		strncpy(params.cellname, cellname.c_str(), sizeof(params.cellname));
		params.cellname[sizeof(params.cellname) - 1] = 0;
		if (!beginRpc(Command::SetWorldSpace)) {
			return false;
		}

		if (waitForCompletion() != WakeReason::Complete) {
			return false;
		}

		return params.cellFound;
	}

	bool Client::dlPrewarm() {
		WAIT_FOR_PREVIOUS_COMMAND;

		return beginRpc(Command::DlPrewarm);
	}

	bool Client::getVisibleMeshesCoarse(VecId visibleSet, const ViewFrustum& viewFrustum, DWORD setFlags, VisibleSetSort sort) {
		WAIT_FOR_PREVIOUS_COMMAND;

		auto& params = m_ipcParameters->params.meshParams;
		params.visibleSet = visibleSet;
		params.viewFrustum = viewFrustum;
		params.sort = sort;
		params.setFlags = setFlags;
		return beginRpc(Command::GetVisibleMeshesCoarse);
	}

	bool Client::getVisibleMeshes(VecId visibleSet, const ViewFrustum& viewFrustum, const D3DXVECTOR4& viewSphere, DWORD setFlags, VisibleSetSort sort) {
		WAIT_FOR_PREVIOUS_COMMAND;

		auto& params = m_ipcParameters->params.meshParams;
		params.visibleSet = visibleSet;
		params.viewFrustum = viewFrustum;
		params.viewSphere = viewSphere;
		params.sort = sort;
		params.setFlags = setFlags;
		return beginRpc(Command::GetVisibleMeshes);
	}

	bool Client::getVisibleMeshesAllRanges(VecId visibleSet, std::uint8_t rangeCount,
		const ViewFrustum (&frustums)[3], const D3DXVECTOR4 (&spheres)[3],
		const DWORD (&setFlags)[3], VisibleSetSort sort,
		VecId reflSet, DWORD reflFlags,
		const ViewFrustum* reflFrustum, const D3DXVECTOR4* reflSphere,
		VisibleSetSort reflSort)
	{
		WAIT_FOR_PREVIOUS_COMMAND;

		auto& params = m_ipcParameters->params.meshAllRangesParams;
		params.visibleSet = visibleSet;
		params.sort = sort;
		params.rangeCount = rangeCount;
		for (std::uint8_t i = 0; i < 3; ++i) {
			params.viewFrustum[i] = frustums[i];
			params.viewSphere[i] = spheres[i];
			params.setFlags[i] = setFlags[i];
		}
		// Optional piggybacked reflection query. reflFlags=0 ⇒ skipped server-side.
		params.reflSet = reflSet;
		params.reflFlags = reflFlags;
		params.reflSort = reflSort;
		if (reflFlags != 0) {
			params.reflFrustum = *reflFrustum;
			params.reflSphere = *reflSphere;
		}
		return beginRpc(Command::GetVisibleMeshesAllRanges);
	}

	bool Client::sortVisibleSet(VecId visibleSet, VisibleSetSort sort) {
		WAIT_FOR_PREVIOUS_COMMAND;

		if (sort == VisibleSetSort::None) {
			SetEvent(m_rpcCompleteEvent);
			return true;
		}

		auto& params = m_ipcParameters->params.meshParams;
		params.visibleSet = visibleSet;
		params.sort = sort;
		return beginRpc(Command::SortVisibleSet);
	}

	bool Client::renderInitBlocking(std::uint32_t width, std::uint32_t height, std::uint32_t sampleCount,
		std::uint32_t anisoLevel, HANDLE sharedTexture0, HANDLE sharedTexture1, HANDLE* outFramebufferHandle,
		HANDLE* outFrameFenceHandle, HANDLE* outFrameEventHandle,
		HANDLE* outFramebufferHandle1, HANDLE* outFrameEventHandle1, std::uint32_t upscaleMode, HANDLE* outKeptHandle) {
		WAIT_FOR_PREVIOUS_COMMAND;

		auto& params = m_ipcParameters->params.renderInitParams;
		params.width = width;
		params.height = height;
		params.sampleCount = sampleCount;
		params.anisoLevel = anisoLevel;
		params.upscaleMode = upscaleMode;
#pragma warning(push)
#pragma warning(disable: 4244 4302 4311)
		params.sharedTextureHandles[0] = static_cast<HANDLE32>(sharedTexture0);
		params.sharedTextureHandles[1] = static_cast<HANDLE32>(sharedTexture1);
#pragma warning(pop)
		params.framebufferHandle = nullptr;
		params.frameFenceHandle = nullptr;
		params.frameEventHandle = nullptr;
		params.framebufferHandle1 = nullptr;
		params.frameEventHandle1 = nullptr;
		params.keptFrameHandle = nullptr;
		params.ok = false;
		if (!beginRpc(Command::RenderInit)) {
			return false;
		}

		if (waitForCompletion() != WakeReason::Complete) {
			return false;
		}

		if (params.ok && outFramebufferHandle) {
			*outFramebufferHandle = static_cast<HANDLE>(params.framebufferHandle);
		}
		if (params.ok && outFrameFenceHandle) {
			*outFrameFenceHandle = static_cast<HANDLE>(params.frameFenceHandle);
		}
		if (params.ok && outFrameEventHandle) {
			*outFrameEventHandle = static_cast<HANDLE>(params.frameEventHandle);
		}
		if (params.ok && outFramebufferHandle1) {
			*outFramebufferHandle1 = static_cast<HANDLE>(params.framebufferHandle1);
		}
		if (params.ok && outFrameEventHandle1) {
			*outFrameEventHandle1 = static_cast<HANDLE>(params.frameEventHandle1);
		}
		if (params.ok && outKeptHandle) {
			*outKeptHandle = static_cast<HANDLE>(params.keptFrameHandle);
		}
		return params.ok;
	}

	bool Client::renderFrameBlocking(std::uint32_t frameIndex, std::uint32_t targetIndex, double* outRenderMs) {
		WAIT_FOR_PREVIOUS_COMMAND;

		auto& params = m_ipcParameters->params.renderFrameParams;
		params.frameIndex = frameIndex;
		params.targetIndex = targetIndex;
		params.drawList = InvalidVector;   // triangle path (no scene data)
		params.drawCount = 0;
		params.drawBytes = 0;
		params.skinnedList = InvalidVector;
		params.skinnedCount = 0;
		params.skinnedBytes = 0;
		params.multiMapList = InvalidVector;
		params.multiMapCount = 0;
		params.multiMapBytes = 0;
		params.alphaList = InvalidVector;
		params.alphaCount = 0;
		params.alphaBytes = 0;
		params.capturedAlpha = InvalidVector;
		params.capturedVertBytes = 0;
		params.capturedIdxBytes = 0;
		params.renderWidth = m_renderWidth;
		params.renderHeight = m_renderHeight;
		params.bytesWritten = 0;
		params.renderMs = 0.0;
		params.uiOnly = 0;
		params.uiList = InvalidVector; params.uiVertBytes = 0; params.uiIdxBytes = 0; params.uiRectBytes = 0;
		QueryPerformanceCounter(reinterpret_cast<LARGE_INTEGER*>(&m_kicked));
		if (!beginRpc(Command::RenderFrame)) {
			return false;
		}

		if (waitForCompletion() != WakeReason::Complete) {
			return false;
		}

		if (outRenderMs) {
			*outRenderMs = params.renderMs;
		}
		return params.bytesWritten > 0;
	}

	bool Client::renderUiOnlyBlocking(std::uint32_t uiClear) {
		WAIT_FOR_PREVIOUS_COMMAND;
		auto& params = m_ipcParameters->params.renderFrameParams;
		// No world list of any kind: the server's uiOnly branch runs before the scene test, and nothing else is read.
		params.drawList = params.skinnedList = params.multiMapList = InvalidVector;
		params.lightList = params.skyList = params.alphaList = params.capturedAlpha = InvalidVector;
		params.drawCount = params.skinnedCount = params.multiMapCount = params.lightCount = 0;
		params.skyCount = params.alphaCount = 0;
		params.fpEnabled = 0;
		params.pgiEmitCount = params.pgiEmitMMCount = 0;
		params.pgiEmitList = params.pgiEmitMMList = InvalidVector;
		params.uiList = m_uiList; params.uiVertBytes = m_uiVertBytes; params.uiIdxBytes = m_uiIdxBytes;
		params.uiRectBytes = m_uiRectBytes;
		m_uiList = InvalidVector; m_uiVertBytes = 0; m_uiIdxBytes = 0; m_uiRectBytes = 0;
		params.uiOnly = 1;
		params.uiClear = uiClear;
		// The delivered rect: the slots can be bigger than the window (the D3D11 takeover sizes them to the desktop).
		params.renderWidth = m_renderWidth;
		params.renderHeight = m_renderHeight;
		params.bytesWritten = 0;
		params.renderMs = 0.0;
		const bool begun = beginRpc(Command::RenderFrame);
		const bool ok = begun && waitForCompletion() == WakeReason::Complete;
		params.uiOnly = 0;
		return ok;
	}

	bool Client::renderSceneKickoff(std::uint32_t frameIndex, const float* viewProj,
		const float* lighting,
		VecId drawList, std::uint32_t drawCount, std::uint32_t drawBytes,
		VecId skinnedList, std::uint32_t skinnedCount, std::uint32_t skinnedBytes,
		VecId multiMapList, std::uint32_t multiMapCount, std::uint32_t multiMapBytes,
		VecId lightList, std::uint32_t lightCount, std::uint32_t lightBytes,
		VecId skyList, std::uint32_t skyCount, std::uint32_t skyBytes,
		VecId alphaList, std::uint32_t alphaCount, std::uint32_t alphaBytes,
		VecId capturedAlpha, std::uint32_t capturedVertBytes, std::uint32_t capturedIdxBytes,
		std::uint32_t debugMode,
		const DevInput* devInput,
		const float* waterParams, std::uint32_t waterEnabled,
		const FPFrame* fp,
		const float* actorRipples, std::uint32_t actorRippleCount) {
		WAIT_FOR_PREVIOUS_COMMAND;

		auto& params = m_ipcParameters->params.renderFrameParams;
		params.frameIndex = frameIndex;
		params.targetIndex = 0;
		std::memcpy(params.viewProj, viewProj, 16 * sizeof(float));
		std::memcpy(params.lighting, lighting, sizeof(params.lighting));
		params.drawList = drawList;
		params.drawCount = drawCount;
		params.drawBytes = drawBytes;
		params.skinnedList = skinnedList;
		params.skinnedCount = skinnedCount;
		params.skinnedBytes = skinnedBytes;
		params.multiMapList = multiMapList;
		params.multiMapCount = multiMapCount;
		params.multiMapBytes = multiMapBytes;
		params.lightList = lightList;
		params.lightCount = lightCount;
		params.lightBytes = lightBytes;
		params.skyList = skyList;
		params.skyCount = skyCount;
		params.skyBytes = skyBytes;
		params.alphaList = alphaList;
		params.alphaCount = alphaCount;
		params.alphaBytes = alphaBytes;
		params.capturedAlpha = capturedAlpha;
		params.capturedVertBytes = capturedVertBytes;
		params.capturedIdxBytes = capturedIdxBytes;
		params.debugMode = debugMode;
		// WT1 Forge water: per-frame surface params + the per-cell enable gate (no geometry).
		// sizeof the DESTINATION, so growing bridge.h's array can never leave a stale count here.
		if (waterParams) { std::memcpy(params.waterParams, waterParams, sizeof(params.waterParams)); }
		else { std::memset(params.waterParams, 0, sizeof(params.waterParams)); }
		params.waterEnabled = waterEnabled;
		// R2 actor ripples. Count is CLAMPED here rather than trusted: it is derived from MW's
		// live pool walk, and the copy below is straight into a fixed wire array.
		params.actorRippleCount = (actorRipples && actorRippleCount <= kMaxActorRipples)
		                        ? actorRippleCount : 0;
		if (params.actorRippleCount) {
			std::memcpy(params.actorRipples, actorRipples,
			            params.actorRippleCount * 4 * sizeof(float));
		}
		// FP1a first-person: one optional bundle; null ⇒ fpEnabled=0, host skips the FP pass.
		if (fp) {
			std::memcpy(params.fpViewProj, fp->viewProj, 16 * sizeof(float));
			params.fpDrawList = fp->drawList;
			params.fpDrawCount = fp->drawCount;
			params.fpDrawBytes = fp->drawBytes;
			params.fpSkinnedList = fp->skinnedList;
			params.fpSkinnedCount = fp->skinnedCount;
			params.fpSkinnedBytes = fp->skinnedBytes;
			params.fpAlphaList = fp->alphaList;
			params.fpAlphaCount = fp->alphaCount;
			params.fpAlphaBytes = fp->alphaBytes;
			params.fpMMList = fp->mmList;
			params.fpMMCount = fp->mmCount;
			params.fpMMBytes = fp->mmBytes;
			params.fpEnabled = (fp->drawCount + fp->skinnedCount + fp->alphaCount + fp->mmCount) > 0 ? 1u : 0u;
		} else {
			std::memset(params.fpViewProj, 0, 16 * sizeof(float));
			params.fpDrawList = InvalidVector;
			params.fpDrawCount = params.fpDrawBytes = 0;
			params.fpSkinnedList = InvalidVector;
			params.fpSkinnedCount = params.fpSkinnedBytes = 0;
			params.fpAlphaList = InvalidVector;
			params.fpAlphaCount = params.fpAlphaBytes = 0;
			params.fpMMList = InvalidVector;
			params.fpMMCount = params.fpMMBytes = 0;
			params.fpEnabled = 0;
		}
		const DevInput di = devInput ? *devInput : DevInput{};
		params.devMouseX = di.x;
		params.devMouseY = di.y;
		params.devMouseButtons = di.buttons;
		params.devMouseWheel = di.wheel;
		params.devUiVisible = di.uiVisible;
		params.devReloadShaders = di.reloadShaders;
		params.devDistLightsToggle = di.distLightsToggle;
		params.devGpuCapture = di.gpuCapture;
		params.devDumpHdr = di.dumpHdr;
		params.devFrameAhead = di.frameAhead;
		params.devClientWaitMs = di.clientWaitMs;
		params.devClientDtMs = di.clientDtMs;
		params.devClientMwStartMs = di.clientMwStartMs;
		params.devTextLen = di.textLen;
		std::memcpy(params.devText, di.text, sizeof(params.devText));
		params.devKeys = di.keys;
		// MW's gamma slider in software (proxydx/d3d8device.cpp SetGammaRamp).
		std::memcpy(params.displayGamma, ::g_displayGamma, sizeof(params.displayGamma));
		// Live render-scale: the current internal render resolution (0 ⇒ full allocation size).
		params.renderWidth = m_renderWidth;
		params.renderHeight = m_renderHeight;
		// Statics near/far handover: MW's active exterior cell set + cull reach (mask 0 ⇒ gate off).
		params.nearCellX = m_nearCellX;
		params.nearCellY = m_nearCellY;
		params.nearCellMask = m_nearCellMask;
		params.nearCellReach = m_nearCellReach;
		params.nearRefsVersion = m_nearRefsVersion;
		params.nearFwd[0] = m_nearFwd[0]; params.nearFwd[1] = m_nearFwd[1]; params.nearFwd[2] = m_nearFwd[2];
		for (int i = 0; i < 4; ++i) { params.ownLean[i] = m_ownLean[i]; }
		params.fogMapCount = m_fogMapCount;
		for (std::uint32_t i = 0; i < kFogMapMax; ++i) { params.fogMaps[i] = m_fogMaps[i]; }
		params.uiList = m_uiList; params.uiVertBytes = m_uiVertBytes; params.uiIdxBytes = m_uiIdxBytes;
		params.uiRectBytes = m_uiRectBytes;
		m_uiList = InvalidVector; m_uiVertBytes = 0; m_uiIdxBytes = 0; m_uiRectBytes = 0;
		params.pgiEmitList = m_pgiEmitList; params.pgiEmitCount = m_pgiEmitCount; params.pgiEmitBytes = m_pgiEmitBytes;
		params.pgiEmitMMList = m_pgiEmitMMList; params.pgiEmitMMCount = m_pgiEmitMMCount; params.pgiEmitMMBytes = m_pgiEmitMMBytes;
		m_pgiEmitList = m_pgiEmitMMList = InvalidVector;
		m_pgiEmitCount = m_pgiEmitBytes = m_pgiEmitMMCount = m_pgiEmitMMBytes = 0;
		// Tier 1: whether the host may overlap frame N's GPU work past its reply (see bridge.h).
		params.clientSyncsOnFence = m_clientSyncsOnFence;
		params.devGpuBurn = m_devGpuBurn;
		params.uiOnly = 0;   // shared memory persists: a UI-only frame's flag must not ride a world kick
		params.keepFrame = m_keepFrame;
		params.mapTileReq = m_mapReq; params.mapTileX = m_mapX; params.mapTileY = m_mapY;
		// Mode-3 park: the delta the sky payload was pre-cancelled by, for the reflect mirror plane.
		std::memcpy(params.skyParkEyeDelta, m_skyParkEyeDelta, sizeof(params.skyParkEyeDelta));
		// G7: the player's grass-crush disc. Needed because the player has NO skinned draws in first
		// person, which is exactly where a missing footprint shows (bridge.h playerCrush).
		std::memcpy(params.playerCrush, m_playerCrush, sizeof(params.playerCrush));
		// S1 atmosphere: MW's live weather as parameters (bridge.h WeatherWire). valid == 0 is the
		// interior / no-weather row and the host reads nothing else when it sees that.
		params.weather = m_weather;
		std::memcpy(params.vista, m_vista, sizeof(params.vista));
		std::memset(m_vista, 0, sizeof(m_vista));
		params.bytesWritten = 0;
		params.renderMs = 0.0;
		params.frameFenceValue = 0;
		m_lastFrameParams.assign(reinterpret_cast<const unsigned char*>(&params), reinterpret_cast<const unsigned char*>(&params + 1));
		QueryPerformanceCounter(reinterpret_cast<LARGE_INTEGER*>(&m_kicked));
		if (!beginRpc(Command::RenderFrame)) {
			return false;
		}

		// The host is now rendering frame N while we return to MW's own frame-N work.
		// The window guard stays up until renderSceneFinish drains the completion —
		// see WAIT_FOR_PREVIOUS_COMMAND.
		m_frameWindowOpen = true;
		m_frameParamsLive = true;
		return true;
	}

	bool Client::renderSceneAgain(const AgainPatch& patch) {
		Turn turn;
		// (m_isRpcPending can also be a call whose completion nobody has collected yet: every kick waits for it first.)
		if (m_frameWindowOpen ? m_isRpcPending : tryWaitForCompletion() != WakeReason::Complete) {
			return false;
		}
		auto& params = m_ipcParameters->params.renderFrameParams;
		if (!m_frameParamsLive) {
			if (m_lastFrameParams.size() != sizeof(params)) { return false; }
			std::memcpy(&params, m_lastFrameParams.data(), sizeof(params));
		}
		std::memcpy(params.viewProj, patch.viewProj, sizeof(params.viewProj));
		for (int i = 0; i < 3; ++i) { params.lighting[20 + i] = patch.shadeEye[i]; }
		params.lighting[32] = patch.simTime;
		params.lighting[33] = params.lighting[34] = 0.0f;   // nothing uploaded for this frame
		for (int i = 0; i < 3; ++i) { params.skyParkEyeDelta[i] = patch.skyParkEyeDelta[i]; }
		params.playerCrush[0] += patch.playerStep[0];
		params.playerCrush[1] += patch.playerStep[1];
		// One-shot inputs belong to the frame that carried them.
		for (std::uint32_t i = 0; i < params.actorRippleCount; ++i) { params.actorRipples[i * 4 + 3] = 0.0f; }   // births
		params.devMouseWheel = 0;
		params.devReloadShaders = params.devDistLightsToggle = params.devGpuCapture = params.devDumpHdr = 0;
		params.devTextLen = 0;
		params.devKeys = 0;
		params.keepFrame = 0;
		params.bytesWritten = 0;
		params.renderMs = 0.0;
		params.frameFenceValue = 0;
		QueryPerformanceCounter(reinterpret_cast<LARGE_INTEGER*>(&m_kicked));
		if (!beginRpc(Command::RenderFrame)) {
			return false;
		}
		m_frameWindowOpen = true;
		m_frameParamsLive = true;
		return true;
	}

	bool Client::renderSceneFinish(double* outRenderMs, HostFrameTimings* outTimings,
		std::uint64_t* outFrameFenceValue, std::uint32_t* outRtSlot, bool keepWindow) {
		Turn turn;
		// ALWAYS drop the window guard, even on failure — a stale guard would refuse
		// every subsequent RPC forever (fail-loud, not fail-dead).
		// keepWindow: the keep-alive thread, which kicks again or closes the window itself.
		if (!keepWindow) { m_frameWindowOpen = false; }

		if (outFrameFenceValue) {
			// Tier 1: default to 0 = "no sync object". A failed completion must not leave the
			// caller holding the PREVIOUS frame's value, which it would then wait on and treat as
			// proof that THIS frame is drawn.
			*outFrameFenceValue = 0;
		}
		if (outRtSlot) {
			*outRtSlot = 0;
		}
		if (waitForCompletion() != WakeReason::Complete) {
			return false;
		}

		auto& params = m_ipcParameters->params.renderFrameParams;
		m_clock[0] = m_kicked; m_clock[1] = params.hostClock[0]; m_clock[2] = params.hostClock[1];
		QueryPerformanceCounter(reinterpret_cast<LARGE_INTEGER*>(&m_clock[3]));
		if (params.frameFenceValue) {
			SeenFrom& s = m_seen[m_seenNext++ % 8u];
			s.fence = params.frameFenceValue;
			std::memcpy(s.viewProj, params.viewProj, sizeof(s.viewProj));
			for (int i = 0; i < 3; ++i) { s.eye[i] = params.lighting[24 + i] + params.lighting[20 + i]; }
		}
		if (outRenderMs) {
			*outRenderMs = params.renderMs;
		}
		if (outTimings) {
			*outTimings = params.hostTimings;
		}
		if (outFrameFenceValue) {
			*outFrameFenceValue = params.frameFenceValue;
		}
		if (outRtSlot) {
			*outRtSlot = params.rtSlot & 1u;   // masked: it indexes a 2-entry array on this side
		}
		m_giHold = params.giHold != 0u;
		if (params.mipFeedbackSerial != 0u && params.mipFeedbackSerial != m_mipSerial.load(std::memory_order_relaxed)) {
			std::lock_guard<std::mutex> lk(m_mipMx);
			std::memcpy(m_mipW, params.mipFeedbackW, sizeof(m_mipW));
			m_mipSerial.store(params.mipFeedbackSerial, std::memory_order_release);
		}
		m_mapReady.store((params.mapTileReady & 1u) != 0u, std::memory_order_relaxed);
		m_rainReady.store((params.mapTileReady & 2u) != 0u, std::memory_order_relaxed);
		if (params.mapTileRep != 0u && params.mapTileRep != m_mapRep.load(std::memory_order_relaxed)) {
			m_mapPixels.assign(params.mapTilePixels, params.mapTilePixels + sizeof(params.mapTilePixels));
			m_mapRep.store(params.mapTileRep, std::memory_order_release);
		}
		return params.bytesWritten > 0;
	}

	bool Client::renderSceneBlocking(std::uint32_t frameIndex, const float* viewProj,
		const float* lighting,
		VecId drawList, std::uint32_t drawCount, std::uint32_t drawBytes,
		VecId skinnedList, std::uint32_t skinnedCount, std::uint32_t skinnedBytes,
		VecId multiMapList, std::uint32_t multiMapCount, std::uint32_t multiMapBytes,
		VecId lightList, std::uint32_t lightCount, std::uint32_t lightBytes,
		VecId skyList, std::uint32_t skyCount, std::uint32_t skyBytes,
		VecId alphaList, std::uint32_t alphaCount, std::uint32_t alphaBytes,
		VecId capturedAlpha, std::uint32_t capturedVertBytes, std::uint32_t capturedIdxBytes,
		std::uint32_t debugMode,
		const DevInput* devInput,
		const float* waterParams, std::uint32_t waterEnabled,
		const FPFrame* fp,
		const float* actorRipples, std::uint32_t actorRippleCount,
		double* outRenderMs) {
		// Fused kickoff+finish — the exact pre-split serial behaviour (A/B reference).
		if (!renderSceneKickoff(frameIndex, viewProj, lighting,
			drawList, drawCount, drawBytes,
			skinnedList, skinnedCount, skinnedBytes,
			multiMapList, multiMapCount, multiMapBytes,
			lightList, lightCount, lightBytes,
			skyList, skyCount, skyBytes,
			alphaList, alphaCount, alphaBytes,
			capturedAlpha, capturedVertBytes, capturedIdxBytes,
			debugMode, devInput, waterParams, waterEnabled, fp,
			actorRipples, actorRippleCount)) {
			return false;
		}

		return renderSceneFinish(outRenderMs);
	}

	bool Client::geomUploadBlocking(VecId blob, std::uint32_t partCount, std::uint32_t byteCount, std::uint32_t* outUploaded) {
		// Geometry rides its OWN channel — wait only for the previous GEOM RPC, never the
		// main cull/scene channel. This is the whole point: bulk uploads no longer contend
		// with the one-at-a-time cull RPCs (which starved this at present time → exterior
		// black). The host services this channel on the same single thread via WFMO, so it
		// can never race renderScene.
		//
		// It CAN however queue behind an async RenderFrame (single host service thread) —
		// a mid-window upload silently blocks until the whole host frame completes,
		// defeating the overlap. The async window must be IPC-free on BOTH channels.
		Turn turn;
		if (m_frameWindowOpen) {
			++m_windowRefusals;
			LOG::logline("!! IPC geom upload attempted inside the async RenderFrame window (would serialize behind the host frame)");
			return false;
		}
		if (m_geomRpcPending && waitGeomCompletion() != WakeReason::Complete) {
			return false;
		}

		auto& params = m_geomParameters->params.geomUploadParams;
		params.blob = blob;
		params.partCount = partCount;
		params.byteCount = byteCount;
		params.partsUploaded = 0;
		if (!beginGeomRpc(Command::GeomUpload)) {
			return false;
		}

		if (waitGeomCompletion() != WakeReason::Complete) {
			return false;
		}

		if (outUploaded) {
			*outUploaded = params.partsUploaded;
		}
		return params.partsUploaded == partCount;
	}

	bool Client::texUploadBlocking(VecId blob, std::uint32_t texCount, std::uint32_t byteCount, std::uint32_t* outUploaded) {
		// Textures ride the SAME dedicated geometry channel as geomUpload (bulk, off the cull
		// channel). Wait only for the previous geom-channel RPC. Same async-window rule as
		// geomUploadBlocking: IPC-free on both channels while a RenderFrame is in flight.
		Turn turn;
		if (m_frameWindowOpen) {
			++m_windowRefusals;
			LOG::logline("!! IPC tex upload attempted inside the async RenderFrame window (would serialize behind the host frame)");
			return false;
		}
		if (m_geomRpcPending && waitGeomCompletion() != WakeReason::Complete) {
			return false;
		}

		auto& params = m_geomParameters->params.texUploadParams;
		params.blob = blob;
		params.texCount = texCount;
		params.byteCount = byteCount;
		params.texturesUploaded = 0;
		if (!beginGeomRpc(Command::TexUpload)) {
			return false;
		}

		if (waitGeomCompletion() != WakeReason::Complete) {
			return false;
		}

		if (outUploaded) {
			*outUploaded = params.texturesUploaded;
		}
		return params.texturesUploaded == texCount;
	}

	WakeReason Client::waitForCompletion(DWORD ms) {
		auto result = WaitForMultipleObjects(2, m_waitHandles, FALSE, ms);
		switch (result) {
		case WAIT_FAILED:
			LOG::winerror("IPC client wait for RPC completion failed");
			return WakeReason::Error;
		case WAIT_TIMEOUT:
			return WakeReason::Timeout;
		default:
			auto handleIndex = result - WAIT_OBJECT_0;
			switch (handleIndex) {
			case 0:
				return WakeReason::ServerLost;
			case 1:
				m_isRpcPending = false;
				return WakeReason::Complete;
			default:
				return WakeReason::Error;
			}
		}
	}

	WakeReason Client::tryWaitForCompletion(DWORD ms) {
		if (m_isRpcPending) {
			return waitForCompletion(ms);
		}

		return WakeReason::Complete;
	}

	bool Client::beginGeomRpc(Command command) {
		if (m_geomRpcPending) {
			LOG::logline("Attempted geometry RPC while another geometry RPC was still in progress");
			return false;
		}
		ResetEvent(m_geomRpcCompleteEvent);
		m_geomParameters->command = command;
		if (!SetEvent(m_geomRpcStartEvent)) {
			LOG::winerror("Failed to set geometry RPC start event");
			return false;
		}
		m_geomRpcPending = true;
		return true;
	}

	WakeReason Client::waitGeomCompletion(DWORD ms) {
		auto result = WaitForMultipleObjects(2, m_geomWaitHandles, FALSE, ms);
		switch (result) {
		case WAIT_FAILED:
			LOG::winerror("IPC client wait for geometry RPC completion failed");
			return WakeReason::Error;
		case WAIT_TIMEOUT:
			return WakeReason::Timeout;
		default:
			auto handleIndex = result - WAIT_OBJECT_0;
			switch (handleIndex) {
			case 0:   // m_process signalled — host gone
				return WakeReason::ServerLost;
			case 1:   // geometry RPC complete
				m_geomRpcPending = false;
				return WakeReason::Complete;
			default:
				return WakeReason::Error;
			}
		}
	}

	bool Client::streamUploadKick(VecId blob, std::uint32_t texCount, std::uint32_t byteCount) {
		if (m_streamParameters == nullptr || m_streamRpcPending) {
			return false;
		}
		auto& params = m_streamParameters->params.streamUploadParams;
		params.blob = blob;
		params.texCount = texCount;
		params.byteCount = byteCount;
		params.built = 0;
		params.failedMask = 0;
		ResetEvent(m_streamRpcCompleteEvent);
		m_streamParameters->command = Command::StreamUpload;
		if (!SetEvent(m_streamRpcStartEvent)) {
			LOG::winerror("Failed to set stream RPC start event");
			return false;
		}
		m_streamRpcPending = true;
		return true;
	}

	bool Client::streamUploadPoll(std::uint32_t* outBuilt, std::uint32_t* outFailedMask) {
		if (!m_streamRpcPending) {
			return false;
		}
		const DWORD r = WaitForMultipleObjects(2, m_streamWaitHandles, FALSE, 0);
		if (r != WAIT_OBJECT_0 + 1) {
			// Still in flight (timeout), or the host is gone (handle 0) — the latter surfaces on the
			// other channels' next RPC; the batch simply never completes here.
			return false;
		}
		m_streamRpcPending = false;
		const auto& params = m_streamParameters->params.streamUploadParams;
		if (outBuilt) { *outBuilt = params.built; }
		if (outFailedMask) { *outFailedMask = params.failedMask; }
		return true;
	}

	bool Client::streamUploadDrain() {
		if (!m_streamRpcPending) {
			return true;
		}
		const DWORD r = WaitForMultipleObjects(2, m_streamWaitHandles, FALSE, MaxWait);
		m_streamRpcPending = false;   // completed, or the host is gone: either way nothing is in flight
		return r == WAIT_OBJECT_0 + 1;
	}
}