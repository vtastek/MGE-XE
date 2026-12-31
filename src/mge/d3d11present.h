#pragma once
// D3D11 PRESENT FROM MORROWIND'S PROCESS (G-Sync pass, 2026-12-16; tasks/forge-host-ui.md "G-SYNC RESULT").
//
// NVIDIA's G-Sync engages only for presents from the process that owns the window: the host presenting into
// Morrowind's window from mgexesHost64.exe never got VRR (PresentMon + the indicator), this presenter does. So in the
// takeover Morrowind's own process presents, through a plain D3D11 flip swapchain on its window, and it is the
// window's ONLY presenter for the whole session (DXVK presents into the hidden device window, mgedirect3d8.cpp):
//   - world frames: the host renders world + UI into its two shared slots (P1 mode); here a GPU wait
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
    void saveNextPicture(const char* path);   // the next host picture as it goes to the window: .png, else a BMP
    const float* presentSplit();   // ms of the newest world picture: waiting for the lock, copy, Present
    // FRAME GRAPH: the time between presents, drawn into the window's back buffer at the present itself (DXVK's HUD draws
    // on DXVK's own present, which nobody sees in the takeover). One bar per present, newest at the right: grey = a
    // frame of Morrowind's, blue = a keep-alive frame, yellow = a loading / UI-only picture, red = more than 1.5x the
    // median. Lines at 16.7 and 33.3 ms. MAX MW WORK = Morrowind's main thread
    // without the limiter's wait, FORGE = the longest time between two pictures. On at start with DXVK_HUD=frametimes (or full / 1); the panel toggles it.
    bool& frameGraph();
    enum class Kind : unsigned char { World, KeepAlive, Other };
    void nextKind(Kind k);   // what the next present shows (World unless told)
    // A loading picture (loadpicture.h) from the host's own ring of shared textures. From any thread: every call that touches
    // the D3D11 context takes one lock. `serial` changes when the textures do; the handles are closed once opened.
    bool presentLoadPicture(HWND window, UINT backW, UINT backH, const HANDLE tex[5], unsigned serial, unsigned slot);
    // Morrowind's own interface over the loading pictures: takes what the host just drew into shared slot 0 (colour x alpha).
    // It stays until the next one; false = none (a new screen starts without).
    void setLoadOverlay(bool on);
    void fadeLoadPicture();   // the world is ready: its next pictures come through the last loading picture, for a second
    // THE FLY-BY's last picture (flyby.h) goes on moving while the world behind it is not ready: seen from another place, as if all it
    // shows lay on level ground at groundZ. The world then comes in over it, from the same place, in `seconds`.
    struct Eye { float at[3], right[3], up[3], fwd[3], scaleX, scaleY; };
    // Pictures drawn ahead of their time: out of the host's slot into one of ours, shown when it is their turn.
    constexpr int kStored = 12;
    bool storePicture(int k, HWND window, UINT backW, UINT backH, std::uint64_t hostFenceValue, std::uint32_t slot);
    bool presentStored(int k, HWND window, UINT backW, UINT backH, const Eye& from, float groundZ);
    void keepNextPicture(const Eye& from, float groundZ, bool only);   // the next host picture stays with us; only = it is not shown
    bool presentKept(HWND window, UINT backW, UINT backH, const Eye& now);
    bool pictureDone(std::uint64_t hostFenceValue);   // the card has finished it
    void fadeKeptPicture(double seconds);
    // MGE_PICTURE_TRACE=1: every picture that is announced here goes to mgexes\\pictures.csv: when it was presented, when the graphics
    // card was done with it, what it was and from where it was seen.
    void tracePicture(char what, const Eye& from, float hostMs);
    void keptEye(const Eye& now);    // of the world picture that is presented next; nothing without a fade
    // Every host picture from now on, until (1, 0, 0): this bright (0 = black), with this much rain over it, and lightning (0..1) around a place in it.
    void grade(float brightness, float rain, float seconds, float flash = 0.0f, float x = 0.5f, float y = 0.5f);
    // Small words in the lower right corner of every host picture, in the loading screens' own letters ("Esc to skip"); level 0 = none, 1 = all there.
    void setWords(const char* utf8);
    void words(float level);
    void waitLoadPictureCopy(unsigned slot);   // the host may draw into it again
    // Morrowind's own picture (B8G8R8X8 rows) into its window: the frames with no host.
    bool presentPixels(HWND window, const void* bgrx, UINT pitch, UINT w, UINT h);
    // Before the host may draw into a slot again: block until the copy that read it (the copy of F-2) has executed.
    // f1 = the newest finished host frame (as the Vulkan path's waitCopyForSlotReuse).
    void waitSlotReuse(std::uint64_t f1);
    void waitAllCopies();   // before a UI-only frame overwrites slot 0
    // Read back a host picture: slot 0/1 (a frame with its UI, the screenshot with UI) or 2 = the KEPT FRAME (host
    // keptHandle, the clean world for MW's save picture / the no-UI screenshot). The host frame `hostFence` wrote it;
    // its top-left w x h goes into `dst` (B8G8R8A8 rows). Blocking (rare: a save, a screenshot).
    void configureKept(HANDLE kept);
    bool readSlot(std::uint32_t slot, std::uint64_t hostFence, UINT w, UINT h, void* dst, UINT dstPitch);
    void releaseHost();     // the host is gone (or the seam restarts): slots + fence only, the swapchain stays
    void shutdown();        // everything (process exit)
}
