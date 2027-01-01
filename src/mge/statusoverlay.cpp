
#include "statusoverlay.h"
#include "configuration.h"
#include "mged3d8device.h"
#include "proxydx/d3d9header.h"
#include "renderprocess.h"

#include <algorithm>
#include <cstdio>



namespace StatusOverlay {
    char statusText[512];
    char fpsText[16];
    DWORD statusTimeout;
    DWORD statusMs;   // not 0: the time starts when the text is first shown (it may be set while the game still loads)
    int currentPriority;
    D3DCOLOR statusColour;

    ID3DXFont* font;
    ID3DXSprite* sprite;
    RECT statusRect, shadowRect, fpsRect;
}

const D3DCOLOR colWhite = 0xffffffff, colRed = 0xffff2222, colShadow = 0xc0000000;
const char* fontFace = "Lucida Console";
const int fontHeight = 14;

// THE HOST DRAWS THE PICTURE, so text drawn on Morrowind's device is never seen. The same text as a line of rectangles from one
// texture that holds the letters (32..126, 16 in a row), made once at the size of the screen.
static IDirect3DTexture9* s_letters = nullptr;
static int s_cellW = 0, s_cellH = 0, s_texW = 0, s_texH = 0, s_forHeight = 0;

static bool makeLetters(IDirect3DDevice9* device, int height) {
    if (s_letters && s_forHeight == height) { return true; }
    if (s_letters) { s_letters->Release(); s_letters = nullptr; }
    HDC dc = CreateCompatibleDC(nullptr);
    HFONT f = CreateFontA(height, 0, 0, 0, 400, 0, 0, 0, ANSI_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
                          FIXED_PITCH | FF_DONTCARE, fontFace);
    HGDIOBJ oldFont = SelectObject(dc, f);
    TEXTMETRICA tm = {};
    GetTextMetricsA(dc, &tm);
    s_cellW = tm.tmAveCharWidth + 2; s_cellH = tm.tmHeight + 2;
    s_texW = 16 * s_cellW; s_texH = 6 * s_cellH;
    BITMAPINFO bi = {};
    bi.bmiHeader = { sizeof(BITMAPINFOHEADER), s_texW, -s_texH, 1, 32, BI_RGB };
    void* bits = nullptr;
    HBITMAP bmp = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    bool ok = false;
    if (bmp && bits) {
        HGDIOBJ oldBmp = SelectObject(dc, bmp);
        SetTextColor(dc, RGB(255, 255, 255));
        SetBkColor(dc, 0);
        for (int c = 32; c < 127; ++c) {
            const char ch = (char)c;
            TextOutA(dc, ((c - 32) & 15) * s_cellW + 1, ((c - 32) >> 4) * s_cellH + 1, &ch, 1);
        }
        GdiFlush();
        D3DLOCKED_RECT lr = {};
        if (SUCCEEDED(device->CreateTexture(s_texW, s_texH, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM, &s_letters, nullptr))
            && SUCCEEDED(s_letters->LockRect(0, &lr, nullptr, 0))) {
            for (int y = 0; y < s_texH; ++y) {
                const DWORD* src = (const DWORD*)bits + (size_t)y * s_texW;
                DWORD* dst = (DWORD*)((BYTE*)lr.pBits + (size_t)y * lr.Pitch);
                for (int x = 0; x < s_texW; ++x) { dst[x] = (src[x] & 0xFF) << 24 | 0xFFFFFF; }
            }
            s_letters->UnlockRect(0);
            ok = true;
        }
        SelectObject(dc, oldBmp);
    }
    if (bmp) { DeleteObject(bmp); }
    SelectObject(dc, oldFont);
    DeleteObject(f);
    DeleteDC(dc);
    if (!ok && s_letters) { s_letters->Release(); s_letters = nullptr; }
    s_forHeight = height;
    return ok;
}

// Draws text at x, y and returns the y below it. A line that reaches the right side goes on below.
static float hostText(const char* s, float x, float y, unsigned width, D3DCOLOR colour) {
    const float w = (float)(s_cellW - 2), h = (float)(s_cellH - 2);
    for (int pass = 0; pass < 2; ++pass) {
        const float o = pass ? 0.0f : 1.0f;   // the shadow first
        float cx = x, cy = y;
        for (const char* p = s; *p; ++p) {
            if (cx + w > (float)width) { cx = x; cy += h; }
            const int c = (unsigned char)*p;
            if (c > 32 && c < 127) {
                const float u = (float)(((c - 32) & 15) * s_cellW + 1), v = (float)(((c - 32) >> 4) * s_cellH + 1);
                const float px[4] = { cx + o, cy + o, cx + o + w, cy + o + h };
                const float uv[4] = { u / s_texW, v / s_texH, (u + w) / s_texW, (v + h) / s_texH };
                RenderProcess::addUiQuad(s_letters, px, uv, pass ? colour : colShadow);
            }
            cx += w;
        }
        if (pass) { y = cy + h; }
    }
    return y;
}

bool StatusOverlay::init(IDirect3DDevice9* device) {
    D3DXCreateFont(device, fontHeight, 0, 400, 1, false, ANSI_CHARSET, OUT_DEFAULT_PRECIS,
                   DEFAULT_QUALITY, DEFAULT_PITCH | FF_DONTCARE, fontFace, &font);
    D3DXCreateSprite(device, &sprite);

    statusRect = {8, 10, 635, 25};
    shadowRect = {statusRect.left+1, statusRect.top+1, statusRect.right+1, statusRect.bottom+1};
    fpsRect = {8, 35, 160, 50};
    return true;
}

void StatusOverlay::release() {
    if (s_letters) { s_letters->Release(); s_letters = nullptr; }
    sprite->Release();
    font->Release();
}

void StatusOverlay::show(IDirect3DDevice9* device) {
    if (!(Configuration.MGEFlags & DISPLAY_MESSAGES)) {
        return;
    }
    if (statusMs) {
        statusTimeout = GetTickCount() + statusMs;
        statusMs = 0;
    }

    if (RenderProcess::hostUiActive()) {
        const bool fps = (Configuration.MGEFlags & FPS_COUNTER) != 0, status = statusTimeout && statusText[0];
        unsigned w = 0, h = 0;
        if ((!fps && !status) || !RenderProcess::uiScreen(w, h) || !makeLetters(device, std::max(fontHeight, (int)(fontHeight * h / 768)))) {
            return;
        }
        float y = 10.0f;
        if (status) {
            if (GetTickCount() < statusTimeout) {
                y = hostText(statusText, 8.0f, y, w - 8, statusColour);
            } else {
                statusTimeout = 0;
                currentPriority = 0;
            }
        }
        if (fps) { hostText(fpsText, 8.0f, y + 4.0f, w, colWhite); }
        return;
    }

    if ((Configuration.MGEFlags & FPS_COUNTER) || statusTimeout) {
        sprite->Begin(D3DXSPRITE_ALPHABLEND);
        if (Configuration.MGEFlags & FPS_COUNTER) {
            font->DrawTextA(sprite, fpsText, -1, &fpsRect, DT_NOCLIP, colWhite);
        }

        if (statusText[0] != 0) {
            if (GetTickCount() < statusTimeout) {
                font->DrawTextA(sprite, statusText, -1, &shadowRect, DT_NOCLIP, colShadow);
                font->DrawTextA(sprite, statusText, -1, &statusRect, DT_NOCLIP, statusColour);
            } else {
                statusTimeout = 0;
                currentPriority = 0;
            }
        }
        sprite->End();
    }
}

void StatusOverlay::setStatus(const char* s, int priority) {
    if (priority >= currentPriority) {
        std::snprintf(statusText, sizeof(statusText), "%s", s);
        statusMs = priority * Configuration.StatusTimeout;
        statusTimeout = 1;
        currentPriority = priority;
        statusColour = currentPriority >= Priority::PriorityWarning ? colRed : colWhite;
    }
}

void StatusOverlay::setFPS(float fps) {
    std::snprintf(fpsText, sizeof(fpsText), "%4.0f", fps);
}

void StatusOverlay::showLastStatus() {
    statusTimeout = GetTickCount() + Configuration.StatusTimeout;
}
