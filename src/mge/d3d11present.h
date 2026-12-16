#pragma once
// D3D11 PRESENT FROM MORROWIND'S PROCESS (G-Sync pass, 2026-12-16; tasks/forge-host-ui.md "G-SYNC RESULT").
//
// NVIDIA's G-Sync engages only for presents from the process that owns the window: the host presenting into
// Morrowind's window from mgeHost64.exe never got VRR (PresentMon + the indicator), this presenter does. So in the
// takeover Morrowind's own process presents, through a plain D3D11 flip swapchain on its window, and it is the
// window's ONLY presenter for the whole session (DXVK presents into the hidden device window, mgedirect3d8.cpp):
//   - world frames: the host renders world + UI into its two shared slots (P1 mode, no hostPresent); here a GPU wait
//     on the host's shared frame fence, one copy, Present (presentHostFrame). When the render rect differs from the
//     back buffer (render scale, SSAA, DLSS output size) the copy is a bilinear fullscreen-triangle draw instead;
//   - UI-only frames (loading screens, main menu, Bink): the host draws them into shared slot 0 and finishes before
//     its RPC returns; presented the same way with no wait;
//   - frames with no host at all (before its first frame, after it died): Morrowind's own back buffer, read back on
//     the CPU (presentPixels). Rare frames, so the simple path.
// The swapchain is never torn down while Morrowind runs: losing the host releases only its slots and fence. So
// there is no handover and nothing to flash black (user 12-16: "I don't want to see a black screen").
//
// Env MGE_D3D11_PRESENT=1 arms it (with MGE_HOST_UI=1); the host reads the same variable (inherited) and switches
// its UI-only frames into the shared slot.
#include <cstdint>
#include <windows.h>

namespace D3D11Present {
    bool enabled();   // MGE_D3D11_PRESENT=1 and MGE_HOST_UI=1 (read once)
    // The host's shared slots + frame fence (the seam owns the handles; D3D11 keeps its own references), and the size
    // of the rendered rect inside them. Opened on the next host present.
    void configureHost(HANDLE sharedRt0, HANDLE sharedRt1, HANDLE hostFence, UINT renderW, UINT renderH);
    // Host frame `hostFenceValue` (0 = already finished, no wait) from slot `slot` into Morrowind's window.
    bool presentHostFrame(HWND window, UINT backW, UINT backH, std::uint64_t hostFenceValue, std::uint32_t slot);
    // Morrowind's own picture (B8G8R8X8 rows) into its window: the frames with no host.
    bool presentPixels(HWND window, const void* bgrx, UINT pitch, UINT w, UINT h);
    // Before the host may draw into a slot again: block until the copy that read it (the copy of F-2) has executed.
    // f1 = the newest finished host frame (as the Vulkan path's waitCopyForSlotReuse).
    void waitSlotReuse(std::uint64_t f1);
    void waitAllCopies();   // before a UI-only frame overwrites slot 0
    // The KEPT FRAME (host keptHandle, the clean world for MW's save picture / the no-UI screenshot): the host frame
    // `hostFence` wrote it; read its top-left w x h into `dst` (B8G8R8A8 rows). Blocking (rare: a save, a screenshot).
    void configureKept(HANDLE kept);
    bool readKept(std::uint64_t hostFence, UINT w, UINT h, void* dst, UINT dstPitch);
    void releaseHost();     // the host is gone (or the seam restarts): slots + fence only, the swapchain stays
    void shutdown();        // everything (process exit)
}
