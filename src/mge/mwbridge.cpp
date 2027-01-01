// This file contains code from fps optimizer
// Memory layout originally worked out by Alexander Stasenko

#include "mwbridge.h"
#include "support/log.h"
#include "assert.h"

// Ripple activity is read off the decal's own APP_CULLED flag (see getRippleState). Done with
// the typed vtable accessor rather than a raw `flags & 1`, because MWSE publishes the accessor
// but not the bit value, and this file's house style of raw offsets is exactly what made the
// isActive misread survive so long. The header still forward-declares NI to keep SharedSE out
// of every consumer of mwbridge.h; only this .cpp pulls it in.
#include "mge_se_prelude.h"
#include "NIAVObject.h"

#include <cmath>



static MWBridge m_instance;


class VirtualMemWriteAccessor {
    void* address;
    size_t length;
    DWORD oldProtect;

public:
    VirtualMemWriteAccessor(void* addr, size_t len) : address(addr), length(len) {
        VirtualProtect(address, length, PAGE_EXECUTE_READWRITE, &oldProtect);
    }
    ~VirtualMemWriteAccessor() {
        VirtualProtect(address, length, oldProtect, &oldProtect);
    }
};

//-----------------------------------------------------------------------------

MWBridge::MWBridge() {
    memset(this, 0, sizeof(*this));
    m_loaded = false;
    m_version = 0;
    InitStaticMemory();
}

//-----------------------------------------------------------------------------

MWBridge::~MWBridge() {
}

//-----------------------------------------------------------------------------

MWBridge* MWBridge::get() {
    return &m_instance;
}

//-----------------------------------------------------------------------------

void MWBridge::InitStaticMemory() {
    // Bloodmoon v. 1080
    eNoMusicBreak = 0x00403659;
    eMusicVolFunc = 0x00403a10;
    eHaggleUpdate = 0x005A74C0;
    eHaggleAmount = 0x007D287C;
    eTruform = 0x006e4ffc;
    eGetMouseState = 0x00406721;
    eNoWorldFOV = 0x004049fe;
    eXRotSpeed = 0x005692b1;
    eYRotSpeed = eXRotSpeed + 0x11C;
    eScrollScale = 0x006139b6;
    eBookScale = 0x005ac47b;
    eRipplesSwitch = 0x0051C2D4;

    eXMenuHudIn = 0x005f43c4;
    eXMenuNoMouse = 0x00408740;
    eXMenuNoFOV = 0x00404b38;
    eXMenuWnds = 0x00583072;
    eXMenuPopups = 0x005961AC;
    eXMenuLoWnds = 0x00586985;
    eXMenuSubtitles = 0x005f980f;
    eXMenuFPS = 0x0041bc5e;

    dwAlwaysRunOffset = 0x5B4;

    eMaster = 0x007C67DC;
    eEnviro = eMaster + 0x4;
    eLoad = eMaster + 0x1DDC;

    eXMenuHudOut = eXMenuHudIn + 0x448;
    eMenuMouseMove = eXMenuNoMouse + 0xE0;
    eJournalScale = eBookScale + 0xF5;
}

//-----------------------------------------------------------------------------

void MWBridge::Load() {
    // Standard Morrowind
    DWORD dwTruRenderWidthOff = 0x48;
    DWORD dwHRotScaleOff = 0x50;

    eMaster1 = read_dword(eMaster);
    eMaster2 = read_dword(eMaster + 0x500);

    eFPS = eMaster1 + 0x14;
    eTimer = eFPS + 0xC;
    eD3D = eTimer + 0x10;
    ePCRef = eD3D + 0x2C;
    eTruRenderWidth = eD3D + dwTruRenderWidthOff;
    eShadowSlider = eTruRenderWidth + 0xC;
    eCrosshair1 = eShadowSlider + 0x10;
    eAI = eCrosshair1 + 0x4;
    eMenu = eMaster1 + 0xD6;
    eView0 = eAI + dwHRotScaleOff + 0x5C;
    eRenderWidth = eView0 + 0x4;
    eView1 = eRenderWidth + 0x188;
    eCombat = eView1 + 0x80;

    eGamma = eMaster2 + 0x3C;
    eView4 = eGamma + 0x10;
    eLookMenu = eView4 + 0x9C;

    eX = read_dword(eView0 - 0x10) + 0x1C;
    eCos = eX + 0xD4;
    eWorldFOV = eCos + 0x10;
    eView2 = eWorldFOV + 0x14;

    eSkyFOV = read_dword(eRenderWidth + 0x18) + 0x100;
    eMenuFOV = read_dword(eRenderWidth + 0x44) + 0x100;

    eView3 = read_dword(eView1 - 0x10) + 0x114;
    eExt = read_dword(eView1 + 0x10) + 0x10;
    eMouseLim = read_dword(eD3D + 0x20) + 0x24;

    eGammaFunc = read_dword(read_dword(eMaster2) + 0x50);

    eWthrArray = read_dword(eMaster1 + 0x58) + 0x14;
    eCurWthrStruct = eWthrArray + 0x28;  // 0x3c
    eNextWthrStruct = eCurWthrStruct + 0x04;  // 0x40
    eCurSkyCol = eNextWthrStruct + 0x50;  // 0x90
    eCurFogCol = eNextWthrStruct + 0x5c;  // 0x9c
    eWindVector = eNextWthrStruct + 0x78;  // 0xb8
    eSunriseHour = eNextWthrStruct + 0x9c;  // 0xdc
    eSunsetHour = eNextWthrStruct + 0xa0;  // 0xe0
    eSunriseDuration = eNextWthrStruct + 0xa4;  // 0xe4
    eSunsetDuration = eNextWthrStruct + 0xa8;  // 0xe8
    eWeatherRatio = eNextWthrStruct + 0x130;  // 0x170

    eSunDir = read_dword(eWthrArray - 0x14) + 0x30;
    eSunVis = read_dword(read_dword(read_dword(eWthrArray + 0x74)+0x98)+0x24)+0x3;

    m_loaded = true;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::read_dword(const DWORD dwAddress) {
    return *reinterpret_cast<DWORD*>(dwAddress);
}

//-----------------------------------------------------------------------------

WORD MWBridge::read_word(const DWORD dwAddress) {
    return *reinterpret_cast<WORD*>(dwAddress);
}

//-----------------------------------------------------------------------------

BYTE MWBridge::read_byte(const DWORD dwAddress) {
    return *reinterpret_cast<BYTE*>(dwAddress);
}

//-----------------------------------------------------------------------------

float MWBridge::read_float(const DWORD dwAddress) {
    return *reinterpret_cast<float*>(dwAddress);
}

//-----------------------------------------------------------------------------

void MWBridge::write_dword(const DWORD dwAddress, DWORD dword) {
    *reinterpret_cast<DWORD*>(dwAddress) = dword;
}

//-----------------------------------------------------------------------------

void MWBridge::write_word(const DWORD dwAddress, WORD word) {
    *reinterpret_cast<WORD*>(dwAddress) = word;
}

//-----------------------------------------------------------------------------

void MWBridge::write_byte(const DWORD dwAddress, BYTE byte) {
    *reinterpret_cast<BYTE*>(dwAddress) = byte;
}

//-----------------------------------------------------------------------------

void MWBridge::write_float(const DWORD dwAddress, float f) {
    *reinterpret_cast<float*>(dwAddress) = f;
}

//-----------------------------------------------------------------------------

void MWBridge::write_ptr(const DWORD dwAddress, void* ptr) {
    *reinterpret_cast<void**>(dwAddress) = ptr;
}

//-----------------------------------------------------------------------------

bool MWBridge::CanLoad() {
    // reads static address, so game doesn't need to be loaded
    return read_dword(eEnviro) != 0;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::GetAlwaysRun() {
    assert(m_loaded);
    return read_dword(read_dword(read_dword(eD3D + 0x2C) + 0x24)) + dwAlwaysRunOffset;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::GetAutoRun() {
    assert(m_loaded);
    return GetAlwaysRun() + 4;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::GetShadowToggleAddr() {
    assert(m_loaded);
    DWORD addr = read_dword(eView1 + 0xC);
    return addr ?  (addr + 0xC) : 0;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::GetShadowRealAddr() {
    assert(m_loaded);
    DWORD addr = read_dword(eView1 + 0xC);
    return addr ?  (addr + 0x14) : 0;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::GetShadowFovAddr() {
    assert(m_loaded);

    eShadowFOV = read_dword (eView1 + 0xC);
    if (eShadowFOV) {
        eShadowFOV = read_dword (eShadowFOV + 0x8);
        if (eShadowFOV) {
            eShadowFOV += 0x100;
        }
    }
    return eShadowFOV;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::GetCrosshair2() {
    assert(m_loaded);
    return read_dword(eView0 - 0x50) + 0x14;
}

//-----------------------------------------------------------------------------

void MWBridge::SetCrosshairEnabled(bool enabled) {
    assert(m_loaded);
    if (enabled) {
        eCrosshair2 = GetCrosshair2();
        write_byte(eCrosshair2, read_byte(eCrosshair2) & 0xfe);
        write_byte(eCrosshair1, read_byte(eCrosshair1) & 0xfe);
    } else {
        eCrosshair2 = GetCrosshair2();
        write_byte(eCrosshair2, read_byte(eCrosshair2) | 0x01);
        write_byte(eCrosshair1, read_byte(eCrosshair1) | 0x01);
    }
}

//-----------------------------------------------------------------------------

void MWBridge::ToggleCrosshair() {
    assert(m_loaded);
    eCrosshair2 = GetCrosshair2();
    BYTE b = read_byte(eCrosshair2);
    BYTE b2 = read_byte(eCrosshair1);
    write_byte(eCrosshair2, b ^ 0x01);
    write_byte(eCrosshair1, b2 ^ 0x01);
}

//-----------------------------------------------------------------------------

bool MWBridge::IsExterior() {
    assert(m_loaded);
    DWORD addr = read_dword(eEnviro);
    if ( addr != 0 ) {
        return read_dword(addr + 0xAC) == 0;
    } else {
        return false;
    }
}

//-----------------------------------------------------------------------------

bool MWBridge::IsMenu() {
    assert(m_loaded);
    return read_byte(eMenu);
}

//-----------------------------------------------------------------------------

bool MWBridge::IsLoadScreen() {
    return (read_byte(eLoad) != 0);
}

//-----------------------------------------------------------------------------

bool MWBridge::IsCombat() {
    assert(m_loaded);
    return (read_dword(eCombat) & 1) != 0;
}

//-----------------------------------------------------------------------------

bool MWBridge::IsCrosshair() {
    assert(m_loaded);
    return (read_dword(eCrosshair1) & 1) == 0;
}

//-----------------------------------------------------------------------------

bool MWBridge::IsAlwaysRun() {
    assert(m_loaded);
    return  read_byte(GetAlwaysRun()+3) != 0;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::GetNextTrack() {
    assert(m_loaded);
    return read_dword(eD3D + 0x4) + 0x8;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::GetMusicVol() {
    assert(m_loaded);
    return GetNextTrack() + 0x28C;
}

//-----------------------------------------------------------------------------

void MWBridge::SkipToNextTrack() {
    assert(m_loaded);
    BYTE* flags = (BYTE*)GetNextTrack();
    *flags &= ~2;
}

//-----------------------------------------------------------------------------

void MWBridge::DisableMusic() {
    assert(m_loaded);
    eMusicVol = GetMusicVol();
    write_float(eMusicVol, 0.01f);
    write_float(eMusicVol - 0x08, 0.01f);

    typedef void (__thiscall *mmVolumeProc)(DWORD, float);
    const mmVolumeProc mvp = (mmVolumeProc)eMusicVolFunc;

    mvp(eMusicVol - 0x294, 0.01f);
}

//-----------------------------------------------------------------------------

DWORD MWBridge::GetCurrentWeather() {
    assert(m_loaded);
    DWORD weather = read_dword(eCurWthrStruct);
    if (weather == 0) {
        return 0;
    }
    return read_byte(weather + 4);
}

//-----------------------------------------------------------------------------

DWORD MWBridge::GetNextWeather() {
    assert(m_loaded);
    DWORD weather = read_dword(eNextWthrStruct);
    if (weather == 0) {
        return GetCurrentWeather();
    }
    return read_byte(weather + 4);
}

//-----------------------------------------------------------------------------

float MWBridge::GetWeatherRatio() {
    assert(m_loaded);
    return read_float(eWeatherRatio);
}

//-----------------------------------------------------------------------------

const RGBVECTOR* MWBridge::getCurrentWeatherSkyCol() {
    assert(m_loaded);
    return (RGBVECTOR*)eCurSkyCol;
}

//-----------------------------------------------------------------------------

const RGBVECTOR* MWBridge::getCurrentWeatherFogCol() {
    assert(m_loaded);
    return (RGBVECTOR*)eCurFogCol;
}

//-----------------------------------------------------------------------------

// W10 — see the header for why the whole struct is read and where the offsets come from.
// eWthrArray is arrayWeathers (WeatherController+0x14), so the controller base is 0x14 back.
int MWBridge::mwUnderwaterState() {
    if (!m_loaded) { return -1; }
    const DWORD wc = eWthrArray - 0x14;
    return read_byte(wc + 0x199) ? 1 : 0;
}

bool MWBridge::mwUnderwaterBlend(float col[3], float& weight) {
    if (!m_loaded) { return false; }
    const DWORD wc = eWthrArray - 0x14;
    col[0] = read_float(wc + 0x1b4); col[1] = read_float(wc + 0x1b8); col[2] = read_float(wc + 0x1bc);
    weight = read_float(wc + 0x1c0);
    return true;
}

void* MWBridge::moonObject(int which) {
    if (!m_loaded || which < 0 || which > 1) { return nullptr; }
    const DWORD wc = eWthrArray - 0x14;
    return reinterpret_cast<void*>(read_dword(wc + (which == 0 ? 0x44 : 0x48)));
}

void MWBridge::holdPrecipitationRipples(bool hold) {
    static bool s_held = false;
    static bool s_rain = false, s_snow = false;
    if (!m_loaded || (!hold && !s_held)) { return; }
    // TES3::WeatherController::rainRipples / snowRipples (MWSE TES3WeatherController.h)
    bool* const rain = reinterpret_cast<bool*>(eWthrArray - 0x14 + 0x19a);
    bool* const snow = reinterpret_cast<bool*>(eWthrArray - 0x14 + 0x19b);
    if (hold) {
        if (!s_held) { s_rain = *rain; s_snow = *snow; LOG::logline(">> [ripples] Morrowind's own for rain %d, snow %d: held, the host draws them", (int)s_rain, (int)s_snow); }
        *rain = *snow = false;
    } else {
        *rain = s_rain; *snow = s_snow;
    }
    s_held = hold;
}

bool MWBridge::getWeatherState(WeatherState& out) {
    out = WeatherState{};
    out.curWeather = out.nextWeather = -1;
    if (!m_loaded) {
        return false;
    }
    const DWORD wc = eWthrArray - 0x14;

    const DWORD cur  = read_dword(wc + 0x3c);
    const DWORD next = read_dword(wc + 0x40);
    if (cur == 0) {
        // No live weather (interior with no sky, or before the world exists). Everything
        // below would read a null deref, and a caller that logs -1 learns the right thing.
        return false;
    }
    out.curWeather  = read_byte(cur + 0x04);
    out.nextWeather = next ? (int)read_byte(next + 0x04) : out.curWeather;
    out.transition  = read_float(wc + 0x170);

    out.skyCol = *(const RGBVECTOR*)(wc + 0x90);
    out.fogCol = *(const RGBVECTOR*)(wc + 0x9c);
    out.uwCol  = *(const RGBVECTOR*)(wc + 0x1b4);
    out.uwWeight = read_float(wc + 0x1c0);
    for (int i = 0; i < 5; ++i) {
        out.uwFog[i] = read_float(wc + 0x1a0 + 4 * i);
    }

    out.thunderFlash   = read_float(wc + 0x178);
    out.rainParticles  = (int)read_dword(wc + 0x13c);
    out.snowParticles  = (int)read_dword(wc + 0x140);
    {
        // Rain and Thunderstorm carry their drops' numbers (MWSE TES3WeatherRain / TES3WeatherThunder); no other weather rains.
        // Through a change: this weather's rain thins out until ITS SUCCESSOR's threshold, then the successor's builds up.
        const auto drops = [&](DWORD w, float& threshold) {
            const int kind = w ? (int)read_byte(w + 0x04) : -1;
            threshold = kind == 4 ? read_float(w + 0x428) : kind == 5 ? read_float(w + 0x858) : 0.0f;
            return kind == 4 ? (float)(int)read_dword(w + 0x430) : kind == 5 ? (float)(int)read_dword(w + 0x860) : 0.0f;
        };
        float tCur, tNext;
        const float now = drops(cur, tCur), then = next ? drops(next, tNext) : now;
        const float t = next ? out.transition : 0.0f;
        const float at = next && tNext > 0.0f && tNext < 1.0f ? tNext : 0.5f;
        const float n = !next || next == cur ? now : t < at ? now * (1.0f - t / at) : then * (t - at) / (1.0f - at);
        out.rainAmount = std::max(0.0f, std::min(1.0f, n / 650.0f));
        out.rainFall   = std::fabs(read_float(wc + 0x17c));
    }
    out.sunglareVis    = read_float(wc + 0xd0);
    out.sunOccluded    = read_byte(wc + 0x1ec) != 0;
    out.uwSoundState   = read_byte(cur + 0x20d) != 0;

    out.cloudsMaxPercent = read_float(cur + 0xf0);
    out.landFogDay       = read_float(cur + 0xf4);
    out.landFogNight     = read_float(cur + 0xf8);
    out.cloudsSpeed      = read_float(cur + 0xfc);
    out.windSpeed        = read_float(cur + 0x100);
    out.cloudTexture     = reinterpret_cast<const char*>(cur + 0x104);   // inline char[260]

    // The same five off the NEXT weather, so the client can interpolate rather than step at the
    // swap (see the header). `next` is null whenever no transition is running, and then the pair is
    // degenerate — cur == next — which makes the lerp a no-op at every value of `transition`.
    // THE DAY ROW, lerped like the scalars below. Same two base pointers, same struct, two more
    // documented offsets (TES3Weather.h ambientDayCol 0x20 / sunDayCol 0xB0) — Prime Directive 6 is
    // untouched. See the header for why a DENOMINATOR and not a light.
    {
        const DWORD nw = next ? next : cur;
        const RGBVECTOR aC = *(const RGBVECTOR*)(cur + 0x20), aN = *(const RGBVECTOR*)(nw + 0x20);
        const RGBVECTOR sC = *(const RGBVECTOR*)(cur + 0xB0), sN = *(const RGBVECTOR*)(nw + 0xB0);
        const float t = out.transition;
        out.ambDayCol = RGBVECTOR(aC.r + t * (aN.r - aC.r),
                                  aC.g + t * (aN.g - aC.g),
                                  aC.b + t * (aN.b - aC.b));
        out.sunDayCol = RGBVECTOR(sC.r + t * (sN.r - sC.r),
                                  sC.g + t * (sN.g - sC.g),
                                  sC.b + t * (sN.b - sC.b));
    }

    const DWORD nxt = next ? next : cur;
    out.nextCloudsMaxPercent = read_float(nxt + 0xf0);
    out.nextLandFogDay       = read_float(nxt + 0xf4);
    out.nextLandFogNight     = read_float(nxt + 0xf8);
    out.nextCloudsSpeed      = read_float(nxt + 0xfc);
    out.nextWindSpeed        = read_float(nxt + 0x100);

    out.triAtmosphere    = reinterpret_cast<void*>(read_dword(wc + 0x7c));
    out.triCloudsCurrent = reinterpret_cast<void*>(read_dword(wc + 0x80));
    return true;
}

//-----------------------------------------------------------------------------

// R0 — MW's live ripple pool. See the header for the offsets and their MWSE provenance.
//
// The NI offsets used here are AVObject's: worldTransform at 0x40 (Matrix33 0x24 + Point3 0x0c +
// float scale), so world translation is +0x64 and world scale +0x70. NI::TimeController's clock is
// lastScaledTime 0x24 against lowKeyFrame 0x14 / highKeyFrame 0x18.
bool MWBridge::getRippleState(RippleState& out, RippleSource* sources, int max) {
    out = RippleState{};
    if (!m_loaded) {
        return false;
    }
    const DWORD dh = read_dword(eEnviro);
    if (dh == 0) {
        return false;
    }
    const DWORD wtc = read_dword(dh + 0xb4ec);
    if (wtc == 0) {
        return false;
    }

    out.poolSize      = (int)read_dword(wtc + 0x50);
    out.lifetime      = read_float(wtc + 0x34);
    out.scaleBegin    = read_float(wtc + 0x38);
    out.scaleEnd      = read_float(wtc + 0x3c);
    out.alphas[0]     = read_float(wtc + 0x40);
    out.alphas[1]     = read_float(wtc + 0x44);
    out.alphas[2]     = read_float(wtc + 0x48);
    out.rotSpeed      = read_float(wtc + 0x4c);
    out.rippleTexture = reinterpret_cast<const char*>(read_dword(wtc + 0x08));
    out.rippleNode    = reinterpret_cast<void*>(read_dword(wtc + 0xb0));
    out.pixelShaderEnabled = read_byte(wtc + 0x04) != 0;
    out.waterShown         = read_byte(wtc + 0x05) != 0;

    const DWORD pool = read_dword(wtc + 0x54);
    out.poolPtr = reinterpret_cast<void*>(pool);
    if (pool == 0 || out.poolSize <= 0) {
        return true;   // controller exists, pool not built yet — not a failure
    }
    // Sanity bound on a value that comes from an ini (MaxNumberRipples): a garbage pool size
    // would walk arbitrary memory. 4096 is far above anything MW ships and still cheap.
    const int n = (out.poolSize > 4096) ? 4096 : out.poolSize;

    // ⚠ ACTIVITY IS THE DECAL'S APP_CULLED FLAG, NOT Ripple::isActive.
    //
    // MW does not allocate ripples on demand. It builds all MaxNumberRipples quads at load,
    // parents them under rippleNode permanently, and switches one on by UN-CULLING it and
    // restarting its alpha controller. Measured: shapes=75 and nodeKids=75 constant from load,
    // while the un-culled count tracked the player exactly — 0 standing on land, 46 near the
    // shore, 75 (saturated) while swimming.
    //
    // MWSE names the byte at Ripple+0x8 `isActive`, and it reads 0 for every slot at every
    // moment, including while splashes are visibly on screen. Whatever it is, it is not the
    // liveness flag. Trusting the name cost a session: `activeInPool` was flat zero throughout,
    // which read as "MW never ripples for anyone" and nearly got the whole pool written off as
    // the wrong data source. The struct layout was right the entire time; only the FIELD was
    // wrong, and a name is not a measurement.
    for (int i = 0; i < n; ++i) {
        const DWORD r = pool + 0x0c * (DWORD)i;
        const DWORD shape = read_dword(r + 0x00);
        if (shape == 0) {
            continue;
        }
        out.poolShapes++;
        if (read_byte(r + 0x08) != 0) {
            out.legacyIsActive++;           // kept purely as a tripwire; expected to stay 0
        }
        if (reinterpret_cast<const NI::AVObject*>(shape)->getAppCulled()) {
            continue;                       // culled == this slot is idle
        }
        out.activeInPool++;
        if (!sources || out.count >= max) {
            continue;
        }
        RippleSource& s = sources[out.count];
        s.slot  = i;
        s.x     = read_float(shape + 0x64);   // worldTransform.translation.x
        s.y     = read_float(shape + 0x68);
        s.scale = read_float(shape + 0x70);   // worldTransform.scale
        // Age from the controller's own clock. Absent controller or a degenerate key range
        // reports 0 rather than a divide — "just spawned" is the safe reading for a ripple
        // we can see in the pool but cannot time.
        s.age = 0.0f;
        const DWORD ctrl = read_dword(r + 0x04);
        if (ctrl) {
            const float lo = read_float(ctrl + 0x14);
            const float hi = read_float(ctrl + 0x18);
            const float t  = read_float(ctrl + 0x24);
            if (hi > lo) {
                const float a = (t - lo) / (hi - lo);
                s.age = (a < 0.0f) ? 0.0f : (a > 1.0f ? 1.0f : a);
            }
        }
        out.count++;
    }
    return true;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::getScenegraphFogCol() {
    DWORD addr = read_dword(eEnviro) + 0x9c;
    addr = read_dword(addr) + 0x1c;
    return read_dword(addr);
}

//-----------------------------------------------------------------------------

void MWBridge::setScenegraphFogCol(DWORD c) {
    DWORD addr = read_dword(eEnviro) + 0x9c;
    addr = read_dword(addr) + 0x1c;
    write_dword(addr, c);
}

//-----------------------------------------------------------------------------

float MWBridge::getScenegraphFogDensity() {
    DWORD addr = read_dword(eEnviro) + 0x9c;
    addr = read_dword(addr) + 0x18;
    return read_float(addr);
}

//-----------------------------------------------------------------------------

bool MWBridge::CellHasWeather() {
    assert(m_loaded);
    DWORD addr = read_dword(eEnviro);
    if (addr == 0) {
        return true;
    }
    addr = read_dword(addr + 0xAC);
    if (addr != 0) {
        return ((read_byte(addr + 0x18) & 0xF3) == 0x93);
    }
    return true;
}

//-----------------------------------------------------------------------------

float* MWBridge::GetWindVector() {
    assert(m_loaded);
    return (float*)eWindVector;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::GetWthrStruct(int wthr) {
    assert(m_loaded);
    if (wthr >= 0 && wthr <= 9) {
        return read_dword(eWthrArray + 4*wthr);
    }
    return 0;
}

//-----------------------------------------------------------------------------

int MWBridge::GetWthrString(int wthr, int offset, char str[]) {
    assert(m_loaded);
    DWORD addr = GetWthrStruct(wthr);
    int i = 0;

    if (addr != 0) {
        addr += offset;
        while ((str[i] = read_byte(addr)) != 0) {
            ++addr;
            ++i;
        }
    }
    str[i++] = 0;
    return i;
}

//-----------------------------------------------------------------------------

void MWBridge::SetWthrString(int wthr, int offset, char str[]) {
    assert(m_loaded);
    DWORD addr = GetWthrStruct(wthr);
    int i = 0;

    if (addr != 0) {
        char c;
        addr += offset;
        do {
            c = str[i++];
            write_byte(addr++, c);
        } while (c != 0);
    }
}

//-----------------------------------------------------------------------------

bool MWBridge::CellHasWater() {
    assert(m_loaded);
    DWORD addr = IntCurCellAddr();
    if (addr != 0) {
        return ((read_byte(addr + 0x18) & 0x73) == 0x13);
    }
    return true;
}

//-----------------------------------------------------------------------------

bool MWBridge::IsUnderwater(float eyeZ) {
    assert(m_loaded);
    return (CellHasWater() && (eyeZ < WaterLevel() - 1.0f));
}

//-----------------------------------------------------------------------------

bool MWBridge::WaterReflects(float eyeZ) {
    assert(m_loaded);
    return (CellHasWater() && (eyeZ > WaterLevel() - 1.0f));
}

//-----------------------------------------------------------------------------

// simulationTime - Total real time elapsed this session, does not advance in menus
float MWBridge::simulationTime() {
    assert(m_loaded);
    return read_float(0x7c6708);
}

//-----------------------------------------------------------------------------

// frameTime - Duration of last frame in seconds
float MWBridge::frameTime() {
    assert(m_loaded);
    return read_float(eMaster1 + 0x2c);
}

//-----------------------------------------------------------------------------

// getMouseSensitivityYX() - Returns address of mouse sensitivity struct
// data is float[2], Y sensitivity component is first
float* MWBridge::getMouseSensitivityYX() {
    return reinterpret_cast<float*>(eMaster1 + 0xe8);
}

//-----------------------------------------------------------------------------

float MWBridge::GetViewDistance() {
    assert(m_loaded);
    return read_float(eView0);
}

//-----------------------------------------------------------------------------

void MWBridge::SetViewDistance(float dist) {
    assert(m_loaded);
    write_float(eView0, dist);
    write_float(eView1, dist);
    write_float(eView2, dist);
    write_float(eView3, dist);
    write_float(eView4, dist);
}

//-----------------------------------------------------------------------------

float MWBridge::GetAIDistance() {
    assert(m_loaded);
    return read_float(eAI);
}

//-----------------------------------------------------------------------------

void MWBridge::SetAIDistance(float dist) {
    assert(m_loaded);
    write_float(eAI, dist);
}

//-----------------------------------------------------------------------------

void MWBridge::SetFOV(float screenFOV) {
    assert(m_loaded);

    // Recalculate FOV values
    float fovtan = std::tan(screenFOV*D3DX_PI/360.0f);

    if ( std::fabs(read_float(eWorldFOV)+fovtan) > 0.001f ) {
        float aspect = read_float(eWorldFOV+1*sizeof(float)) / read_float(eWorldFOV+2*sizeof(float));
        float fovtanaspect = fovtan / aspect;

        write_float(eWorldFOV,-fovtan);
        write_float(eWorldFOV+1*sizeof(float),fovtan);
        write_float(eWorldFOV+2*sizeof(float),fovtanaspect);
        write_float(eWorldFOV+3*sizeof(float),-fovtanaspect);

        write_float(eSkyFOV ,-fovtan);
        write_float(eSkyFOV+1*sizeof(float),fovtan);
        write_float(eSkyFOV+2*sizeof(float),fovtanaspect);
        write_float(eSkyFOV+3*sizeof(float),-fovtanaspect);

        if (!eShadowFOV) {
            GetShadowFovAddr();
        }
        if (eShadowFOV) {
            write_float(eShadowFOV ,-fovtan);
            write_float(eShadowFOV+1*sizeof(float),fovtan);
            write_float(eShadowFOV+2*sizeof(float),fovtanaspect);
            write_float(eShadowFOV+3*sizeof(float),-fovtanaspect);
        }
    }

}

//-----------------------------------------------------------------------------

void MWBridge::GetSunDir(float& x, float& y, float& z) {
    // Note: Previous method caused significant jitter with moving view
    // This now returns the exact offset which was in the same scenegraph node
    assert(m_loaded);
    x = read_float(eSunDir);
    y = read_float(eSunDir + 0x4);
    z = read_float(eSunDir + 0x8);
}

//-----------------------------------------------------------------------------

BYTE MWBridge::GetSunVis() {
    assert(m_loaded);
    return read_byte(eSunVis);
}

//-----------------------------------------------------------------------------

// setSunriseSunset - Sets sunrise and sunset time and duration
void MWBridge::setSunriseSunset(float rise_time, float rise_dur, float set_time, float set_dur) {
    write_float(eSunriseHour, rise_time);
    write_float(eSunriseDuration, rise_dur);
    write_float(eSunsetHour, set_time);
    write_float(eSunsetDuration, set_dur);
}

//-----------------------------------------------------------------------------

DWORD MWBridge::IntCurCellAddr() {
    assert(m_loaded);

    DWORD addr = read_dword(eEnviro);
    if (addr != 0) {
        return read_dword(addr + 0xAC);
    }
    return 0;
}

//-----------------------------------------------------------------------------

const char* MWBridge::getInteriorName() {
    assert(m_loaded);
    DWORD addr = IntCurCellAddr();

    if (addr) {
        return (const char*)read_dword(addr + 0x10);
    } else {
        return nullptr;
    }
}

//-----------------------------------------------------------------------------

bool MWBridge::IntLikeExterior() {
    assert(m_loaded);
    DWORD addr = IntCurCellAddr();
    if (addr != 0) {
        return ((read_byte(addr + 0x18) & 0xF3) == 0x93);
    }
    return false;
}

//-----------------------------------------------------------------------------

bool MWBridge::IntIllegSleep() {
    assert(m_loaded);
    DWORD addr = IntCurCellAddr();
    if (addr != 0) {
        return ((read_byte(addr + 0x18) & 0x75) == 0x15);
    }
    return false;
}

//-----------------------------------------------------------------------------

bool MWBridge::IntHasWater() {
    assert(m_loaded);
    DWORD addr = IntCurCellAddr();
    if (addr != 0) {
        return ((read_byte(addr + 0x18) & 0xF3) == 0x13);
    }
    return false;
}

//-----------------------------------------------------------------------------

float MWBridge::WaterLevel() {
    assert(m_loaded);
    DWORD addr = IntCurCellAddr();
    if (addr != 0 && ((read_byte(addr + 0x18) & 0xF3) == 0x13)) {
        return read_float(addr + 0x90);
    }
    return 0.0f;
}

//-----------------------------------------------------------------------------

void MWBridge::HaggleMore(DWORD num) {
    assert(m_loaded);
    auto updateProc = reinterpret_cast<void (__stdcall*)()>(eHaggleUpdate);

    if (num != 0) {
        int d = (int)read_dword(eHaggleAmount);
        if (d <= 0) {
            d -= num;
        } else {
            d += num;
        }

        write_dword(eHaggleAmount, d);
    }
    updateProc();
}

//-----------------------------------------------------------------------------

void MWBridge::HaggleLess(DWORD num) {
    assert(m_loaded);
    auto updateProc = reinterpret_cast<void (__stdcall*)()>(eHaggleUpdate);

    if (num != 0) {
        int d = (int)read_dword(eHaggleAmount);
        if (d <= 0) {
            d += num;
        } else {
            d -= num;
        }

        write_dword(eHaggleAmount, d);
    }
    updateProc();
}

//-----------------------------------------------------------------------------

const BYTE* MWBridge::getInteriorAmb() {
    assert(m_loaded);
    DWORD addr = IntCurCellAddr();
    if (addr != 0) {
        return (BYTE*)(addr + 0x1C);
    }
    return 0;
}

//-----------------------------------------------------------------------------

const BYTE* MWBridge::getInteriorSun() {
    assert(m_loaded);
    DWORD addr = IntCurCellAddr();
    if (addr != 0) {
        return (BYTE*)(addr + 0x20);
    }
    return 0;
}

//-----------------------------------------------------------------------------

const BYTE* MWBridge::getInteriorFog() {
    assert(m_loaded);
    DWORD addr = IntCurCellAddr();
    if (addr != 0) {
        return (BYTE*)(addr + 0x24);
    }
    return nullptr;
}

//-----------------------------------------------------------------------------

float MWBridge::getInteriorFogDens() {
    assert(m_loaded);
    DWORD addr = IntCurCellAddr();
    if (addr != 0) {
        return read_float(addr + 0x28);
    }
    return 0;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::PlayerPositionPointer() {
    DWORD addr = eMaster1;
    if (addr != 0) {
        addr = read_dword(addr + 0x34);
        if (addr != 0) {
            return addr + 0x2AC;
        }
    }
    return 0;
}

//-----------------------------------------------------------------------------

float MWBridge::PlayerPositionX() {
    DWORD addr = PlayerPositionPointer();
    if (addr != 0) {
        return read_float(addr + 0);
    }
    return 0;
}

//-----------------------------------------------------------------------------

float MWBridge::PlayerPositionY() {
    DWORD addr = PlayerPositionPointer();
    if (addr != 0) {
        return read_float(addr + 4);
    }
    return 0;
}

//-----------------------------------------------------------------------------

float MWBridge::PlayerPositionZ() {
    DWORD addr = PlayerPositionPointer();
    if (addr != 0) {
        return read_float(addr + 8);
    }
    return 0;
}

//-----------------------------------------------------------------------------

float MWBridge::PlayerHeight() { // player eyes height, in CS
    float height = read_float(0x7D39F0); // like "Master", only read, in game PlayerHeight*125.0f
    return (height == 0 ? 1.0f : height);
}

//-----------------------------------------------------------------------------

bool MWBridge::IsPlayerWaiting() { // wait/sleep menu
    DWORD addr = eMaster1;
    if (addr != 0) {
        addr = read_dword(addr + 0x354);
        if (addr != 0) {
            return (read_byte(addr) == 0x01);
        }
    }
    return false;
}

//-----------------------------------------------------------------------------

// getPlayerMACP - Gets main game object holding the player state
DWORD MWBridge::getPlayerMACP() {
    DWORD addr = read_dword(eMaster1 + 0x5c);
    addr = read_dword(addr + 0x24);
    return read_dword(addr);
}

//-----------------------------------------------------------------------------

D3DXVECTOR3* MWBridge::PCam3Offset() {
    // Pointer resolve will fail during load screens
    if (IsLoadScreen()) {
        return nullptr;
    }

    DWORD macp = getPlayerMACP();
    if (macp == 0) {
        return nullptr;
    }

    // Camera control structure
    DWORD node = read_dword(macp + 0x244);
    return (D3DXVECTOR3*)(node + 0xd8);
}

//-----------------------------------------------------------------------------

bool MWBridge::is3rdPerson() {
    // Pointer resolve will fail during load screens
    if (IsLoadScreen()) {
        return false;
    }

    DWORD macp = getPlayerMACP();
    if (macp == 0) {
        return false;
    }

    // Camera control structure
    DWORD node = read_dword(macp + 0x244);
    return read_byte(node + 0xe8);
}

//-----------------------------------------------------------------------------

bool MWBridge::isMouseLookDisabled() {
    DWORD macp = getPlayerMACP();
    return macp != 0 && read_byte(macp + 0x5b2) != 0;   // MWSE: MobilePlayer::mouseLookDisabled
}

//-----------------------------------------------------------------------------

// getPlayer3rdPersonNode - the player reference's scene node (the 3rd-person body).
// MACP -> TES3::MobileObject::reference (+0x14) -> TES3::Object::sceneNode (+0x10).
NI::Node* MWBridge::getPlayer3rdPersonNode() {
    if (IsLoadScreen()) {
        return nullptr;
    }

    DWORD macp = getPlayerMACP();
    if (macp == 0) {
        return nullptr;
    }

    DWORD ref = read_dword(macp + 0x14);
    if (ref == 0) {
        return nullptr;
    }

    return (NI::Node*)read_dword(ref + 0x10);
}

//-----------------------------------------------------------------------------

// getPlayerHeadCamera - MACP -> MobileActor::animationController (+0x244, the
// PlayerAnimationController) -> firstPersonHeadCameraNode (+0xD4). Offsets from
// MWSE's TES3MobileActor.h / TES3PlayerAnimationController.h.
NI::Camera* MWBridge::getPlayerHeadCamera() {
    if (IsLoadScreen()) {
        return nullptr;
    }

    DWORD macp = getPlayerMACP();
    if (macp == 0) {
        return nullptr;
    }

    DWORD controller = read_dword(macp + 0x244);
    if (controller == 0) {
        return nullptr;
    }

    return (NI::Camera*)read_dword(controller + 0xD4);
}

//-----------------------------------------------------------------------------

// FP1a - WorldController lives at *(0x7C67DC); WorldControllerRenderCamera structs are
// INLINE members: worldCamera +0x124, armCamera +0x150 (root +0x8, cameraRoot +0xC,
// CameraData +0x10 {NiCamera* +0, fovDeg +0x8, near +0xC, far +0x10}).

NI::Node* MWBridge::getArmCameraRoot() {
    DWORD wc = read_dword(0x7C67DC);
    if (wc == 0) {
        return nullptr;
    }
    return (NI::Node*)read_dword(wc + 0x150 + 0x8);
}

//-----------------------------------------------------------------------------

NI::Camera* MWBridge::getArmCamera() {
    DWORD wc = read_dword(0x7C67DC);
    if (wc == 0) {
        return nullptr;
    }
    // armCamera CameraData::camera (NiCamera*, derives from NI::Camera) at +0x150+0x10.
    return (NI::Camera*)read_dword(wc + 0x150 + 0x10);
}

//-----------------------------------------------------------------------------

NI::Camera* MWBridge::getWorldCamera() {
    DWORD wc = read_dword(0x7C67DC);
    if (wc == 0) {
        return nullptr;
    }
    // worldCamera CameraData::camera — same layout as the arm camera above, at the
    // which==0 struct base (see getRenderCameraState: 0x124 vs the arm's 0x150).
    return (NI::Camera*)read_dword(wc + 0x124 + 0x10);
}

//-----------------------------------------------------------------------------

bool MWBridge::getRenderCameraState(int which, float pos[3], float dir[3], float up[3],
                                    float right[3], float camData[5]) {
    DWORD wc = read_dword(0x7C67DC);
    if (wc == 0) {
        return false;
    }
    DWORD camStruct = wc + (which == 1 ? 0x150 : 0x124);
    DWORD cam = read_dword(camStruct + 0x10);   // CameraData::camera (NiCamera*)
    if (cam == 0) {
        return false;
    }
    // NiCamera field offsets (SharedSE NICamera.h / NIAVObject.h):
    //   worldTransform.translation +0x40+0x24; worldDirection +0xDC; worldUp +0xE8;
    //   worldRight +0xF4.
    for (int i = 0; i < 3; ++i) {
        pos[i]   = read_float(cam + 0x64  + 4 * i);
        dir[i]   = read_float(cam + 0xDC  + 4 * i);
        up[i]    = read_float(cam + 0xE8  + 4 * i);
        right[i] = read_float(cam + 0xF4  + 4 * i);
    }
    // CameraData (camStruct+0x10): fovDegrees +0x8, near +0xC, far +0x10,
    // viewportWidth +0x14, viewportHeight +0x18 (uints). This is what MW derives its
    // D3D projection from — the NiCamera viewFrustum is Gamebryo cull state and
    // carries DIFFERENT (MGE-patched) values.
    camData[0] = read_float(camStruct + 0x10 + 0x8);
    camData[1] = read_float(camStruct + 0x10 + 0xC);
    camData[2] = read_float(camStruct + 0x10 + 0x10);
    camData[3] = (float)read_dword(camStruct + 0x10 + 0x14);
    camData[4] = (float)read_dword(camStruct + 0x10 + 0x18);
    return true;
}

//-----------------------------------------------------------------------------

bool MWBridge::getRenderCameraFrustum(int which, float frustum[6], float port[4]) {
    DWORD wc = read_dword(0x7C67DC);
    if (wc == 0) {
        return false;
    }
    DWORD cam = read_dword(wc + (which == 1 ? 0x150 : 0x124) + 0x10);
    if (cam == 0) {
        return false;
    }
    // NiCamera::viewFrustum +0x100 {l,r,t,b,n,f}, port +0x118 (SharedSE NICamera.h).
    for (int i = 0; i < 6; ++i) {
        frustum[i] = read_float(cam + 0x100 + 4 * i);
    }
    for (int i = 0; i < 4; ++i) {
        port[i] = read_float(cam + 0x118 + 4 * i);
    }
    return true;
}

//-----------------------------------------------------------------------------

// getSceneSunlight - the live scene-graph sunlight: TES3DataHandler+0x98 =
// NI::DirectionalLight* sgSunlight (SharedSE NILight.h: dimmer +0xA8, ambient +0xAC,
// diffuse +0xB8, direction +0xD0). This is the object MW programs D3D light 6 from, so
// reading it is always fresh even when MW hasn't re-sent light state (a static interior
// scene under full Forge ownership can go many frames with zero SetLight calls).
bool MWBridge::getSceneSunlight(float dir[3], float diffuse[3], float ambient[3], float* dimmer) {
    assert(m_loaded);
    DWORD dh = read_dword(eEnviro);
    if (dh == 0) {
        return false;
    }
    DWORD light = read_dword(dh + 0x98);
    if (light == 0) {
        return false;
    }
    *dimmer = read_float(light + 0xA8);
    for (int i = 0; i < 3; ++i) {
        ambient[i] = read_float(light + 0xAC + 4 * i);
        diffuse[i] = read_float(light + 0xB8 + 4 * i);
        dir[i]     = read_float(light + 0xD0 + 4 * i);
    }
    return true;
}

//-----------------------------------------------------------------------------

DWORD MWBridge::getPlayerTarget() {
    return read_dword(eLookMenu);
}

//-----------------------------------------------------------------------------

// getPlayerWeapon - Gets player weapon type
int MWBridge::getPlayerWeapon() {
    DWORD macp = getPlayerMACP();
    if (macp == 0) {
        return 0;
    }

    // Check active weapon
    DWORD weapon = read_dword(macp + 0x388);
    if (weapon == 0) {
        return -1;
    }

    weapon = read_dword(weapon);
    return read_byte(weapon + 0x5c);
}

//-----------------------------------------------------------------------------

// playerHandsUp - The hands MW shows in 1st person. The offsets are MWSE's: MobileObject::actorFlags (WeaponDrawn, SpellReadied),
// ActionData::animStateAttack (8, 9 a weapon on its way out or back; 10-13 a spell), the readied shield.
unsigned MWBridge::playerHandsUp() {
    DWORD macp = getPlayerMACP();
    if (macp == 0) {
        return 0;
    }

    const DWORD flags = read_dword(macp + 0x10);
    const BYTE anim = read_byte(macp + 0xdd);
    if ((flags & 0x4000) != 0 || (anim >= 10 && anim <= 13)) {
        return 3;
    }
    if ((flags & 0x2000) == 0 && anim != 8 && anim != 9) {
        return 0;
    }

    // One-handed: short blade, long blade, blunt, axe, thrown. No weapon: fists.
    const int type = getPlayerWeapon();
    const bool one = type == 0 || type == 1 || type == 3 || type == 7 || type == 11;
    return one && read_dword(macp + 0x390) == 0 ? 2 : 3;
}

//-----------------------------------------------------------------------------

// isPlayerCasting - Tests is the player is currently casting
bool MWBridge::isPlayerCasting() {
    DWORD macp = getPlayerMACP();
    if (macp == 0) {
        return false;
    }

    // Check animation state machine for casting
    BYTE anim = read_byte(macp + 0xdd);
    return anim == 0x0a;
}

//-----------------------------------------------------------------------------

// isPlayerAimingWeapon - Tests if the player is in the drawing stage of attacking with a ranged weapon
bool MWBridge::isPlayerAimingWeapon() {
    DWORD macp = getPlayerMACP();
    if (macp == 0) {
        return 0;
    }

    // Check animation state machine for weapon pullback
    BYTE anim = read_byte(macp + 0xdd);
    if (anim != 2) {
        return false;
    }

    // Check weapon type (bow, crossbow, thrown)
    DWORD weapon = read_dword(macp + 0x388);
    if (weapon == 0) {
        return false;
    }

    weapon = read_dword(weapon);
    return read_byte(weapon + 0x5c) >= 9;
}

//-----------------------------------------------------------------------------

// getPlayerCell - Gets pointer to player cell
void* MWBridge::getPlayerCell() {
    DWORD addr = read_dword(eEnviro);
    return (void*)read_dword(addr + 0xB540);
}

//-----------------------------------------------------------------------------

// toggleRipples - Turns off ripple generation from all sources
void MWBridge::toggleRipples(BOOL enabled) {
    DWORD addr = eRipplesSwitch;
    DWORD code = read_dword(addr);
    if ((enabled && code == 0x33504D8B) || (!enabled && code == 0x3390C931)) {
        return;
    }
    code = enabled ? 0x33504D8B : 0x3390C931;

    VirtualMemWriteAccessor vw((void*)addr, 4);
    write_dword(addr, code);
}

//-----------------------------------------------------------------------------

// markWaterNode
// Edits the water material to set (normally unused) specular power to a recognizable value
void MWBridge::markWaterNode(float k) {
    // Get water node
    DWORD addr = read_dword(eEnviro);
    addr = read_dword(addr + 0xb4ec);
    addr = read_dword(addr + 0xb4);

    // Look for NiMaterialProperty in property list (skipping first property)
    DWORD linknode;
    for (linknode = read_dword(addr + 0x8c); linknode; linknode = read_dword(linknode + 4)) {
        if (read_dword(read_dword(linknode)) == 0x75036c) {
            break;
        }
    }

    // Write to specular power member
    if (linknode) {
        write_float(read_dword(linknode) + 0x4c, k);
    }
}

//-----------------------------------------------------------------------------

// markMoonNodes
// Edits the material for both moons to set (normally unused) specular power to a recognizable value
void MWBridge::markMoonNodes(float k) {
    DWORD addr = read_dword(eMaster);
    addr = read_dword(addr + 0x58);

    // Get masser node
    DWORD moon = read_dword(addr + 0x48);
    moon = read_dword(moon + 0x10);

    // Look for NiMaterialProperty in first property slot
    DWORD node = read_dword(moon + 0x88);

    // Write to specular power member
    if (node && read_dword(node) == 0x75036c) {
        write_float(node + 0x4c, k);
    }

    // Get secunda node
    moon = read_dword(addr + 0x44);
    moon = read_dword(moon + 0x10);

    // Look for NiMaterialProperty in first property slot
    node = read_dword(moon + 0x88);

    // Write to specular power member
    if (node && read_dword(node) == 0x75036c) {
        write_float(node + 0x4c, k);
    }
}

//-----------------------------------------------------------------------------

// getMoonRootNodes
// Returns the Masser/Secunda moon root scene-graph nodes (either null when the
// weather controller isn't live yet). Same offset chain as markMoonNodes.
void MWBridge::getMoonRootNodes(NI::Node** masser, NI::Node** secunda) {
    if (masser)  *masser  = nullptr;
    if (secunda) *secunda = nullptr;

    DWORD addr = read_dword(eMaster);
    if (!addr) return;
    addr = read_dword(addr + 0x58);   // weather controller
    if (!addr) return;

    // moonObj+0x10 is the 'Moon Shadow' NiTriShape — a leaf TWO levels below the moon
    // root. Climb two NiAVObject::parentNode links (+0x18): Moon Shadow -> 'Shadow Node'
    // -> moon root ('Textures\tx_masser' / '...tx_secunda'), which parents BOTH the
    // 'Shadow Node' (dark-side cutout) and the 'Moon Node' (lit disc) billboards.
    auto moonRoot = [this](DWORD moonObj) -> NI::Node* {
        if (!moonObj) return nullptr;
        DWORD geom = read_dword(moonObj + 0x10);   // 'Moon Shadow' geom
        if (!geom) return nullptr;
        DWORD shadowNode = read_dword(geom + 0x18);   // parentNode
        if (!shadowNode) return nullptr;
        return reinterpret_cast<NI::Node*>(read_dword(shadowNode + 0x18));   // moon root
    };

    if (masser)  *masser  = moonRoot(read_dword(addr + 0x48));
    if (secunda) *secunda = moonRoot(read_dword(addr + 0x44));
}

//-----------------------------------------------------------------------------

// disableScreenshotFunc
// Stops Morrowind from taking its own screenshots, or displaying an error message, when PrtScr is pressed
void MWBridge::disableScreenshotFunc() {
    DWORD addr = 0x41b08a;

    // Replace jz short with jmp (74 -> eb)
    VirtualMemWriteAccessor vw((void*)addr, 4);
    write_byte(addr, 0xeb);
}

//-----------------------------------------------------------------------------

// disableSunglare - Turns off the sunglare billboard and fullscreen glare that appears when looking at the sun
void MWBridge::disableSunglare() {
    DWORD addr = 0x4404fb;

    // Replace jz short with nop (74 xx -> 90 90)
    VirtualMemWriteAccessor vw((void*)addr, 4);
    write_byte(addr, 0x90);
    write_byte(addr+1, 0x90);
}

//-----------------------------------------------------------------------------

// disableIntroMovies - Skips playing both intro movies
void MWBridge::disableIntroMovies() {
    DWORD addr = 0x418ef0;
    BYTE patch[] = { 0xeb, 0x16 };

    VirtualMemWriteAccessor vw0((void*)addr, 2);
    memcpy((void*)addr, patch, sizeof(patch));

    addr = 0x5fc8f7;
    VirtualMemWriteAccessor vw1((void*)addr, 2);
    memcpy((void*)addr, patch, sizeof(patch));
}

//-----------------------------------------------------------------------------

// isIntroDone - Tests if both intro movies are finished, and main menu is about to display
bool MWBridge::isIntroDone() {
    return read_byte(0x7d5005) != 0;
}

//-----------------------------------------------------------------------------

// isLoadingBar - Tests if a loading bar is shown
bool MWBridge::isLoadingBar() {
    return read_byte(0x7d4294) != 0;
}

//-----------------------------------------------------------------------------

// showLoadingBar - Displays the loading progress bar with text and fill amount
void MWBridge::showLoadingBar(const char* text, float amount) {
    const auto showLoadingMenu = reinterpret_cast<void(__cdecl*)(const char*, float)>(0x5ded20);
    showLoadingMenu(text, amount);

    const auto renderNextFrame = reinterpret_cast<void(__thiscall*)(void*, int)>(0x41be90);
    renderNextFrame(reinterpret_cast<void*>(eMaster2), 0);
}

//-----------------------------------------------------------------------------

// destroyLoadingBar - Destroys loading bar menu element
void MWBridge::destroyLoadingBar() {
    const auto destroyLoadingMenu = reinterpret_cast<void(__cdecl*)()>(0x5deea0);
    destroyLoadingMenu();
}

//-----------------------------------------------------------------------------

// getWindowHandle - Gets window handle of windowed mode frame
HWND MWBridge::getWindowHandle() {
    return (HWND)read_dword(read_dword(0x7C67DC) + 0xC8);
}

//-----------------------------------------------------------------------------

// getGameOptionsStruct - Gets TES3Game struct
void* MWBridge::getGameOptionsStruct() {
    return (void*)read_dword(0x7C6CDC);
}

//-----------------------------------------------------------------------------

// patchGameLoading - Patch in a callback to allow MGE to load before the first frame of world rendering
void MWBridge::patchGameLoading(void (__cdecl* newfunc)()) {
    // addr1 - At end of game loading and init function
    // addr2 - After renderer restart
    DWORD addr1 = 0x41A052;
    DWORD addr2 = 0x41AA31;

    // Insert call before function epilogue
    VirtualMemWriteAccessor vw1((void*)addr1, 0x1E);
    memmove((void*)(addr1 + 5), (void*)addr1, 0x18);
    write_byte(addr1, 0xE8);
    write_dword(addr1 + 1, (DWORD)newfunc - (addr1+5));

    // Replace existing function call
    VirtualMemWriteAccessor vw2((void*)addr2, 5);
    write_dword(addr2 + 1, (DWORD)newfunc - (addr2+5));
}

//-----------------------------------------------------------------------------

// redirectMenuBackground - Redirects splash screen scenegraph draw call to another function
void MWBridge::redirectMenuBackground(void (_stdcall* func)(int)) {
    DWORD addr = 0x04589fb;

    // Reset to original if null is passed
    DWORD calladdr = func ? (DWORD)func : 0x6cc7b0;

    // Replace jump address
    VirtualMemWriteAccessor vw((void*)addr, 4);
    write_dword(addr, calladdr - (addr+4));
}

//-----------------------------------------------------------------------------

// getUIScale - Get the scaling of Morrowind's UI system.
//              MWBridge is not required to be loaded for this function.
float MWBridge::getUIScale() {
    DWORD worldController = read_dword(eMaster);

    // Read renderer and viewport sizes
    DWORD renderer = read_dword(worldController + 0x30);
    DWORD backBufferInfo = read_dword(renderer + 0x544);
    int w = read_dword(backBufferInfo);
    int vw = read_dword(worldController + 0x78);

    // Calculate scale factor
    return float(w) / float(vw);
}

//-----------------------------------------------------------------------------

// setUIScale - Configures the scaling of Morrowind's UI system.
//              MWBridge is not required to be loaded for this function.
void MWBridge::setUIScale(float scale) {
    DWORD worldController = read_dword(eMaster);
    int w, h;

    // Read renderer width and height
    DWORD renderer = read_dword(worldController + 0x30);
    DWORD backBufferInfo = read_dword(renderer + 0x544);
    w = read_dword(backBufferInfo);
    h = read_dword(backBufferInfo + 4);
    // Calculate a smaller viewport that will be scaled up by Morrowind
    w = (int)(w / scale);
    h = (int)(h / scale);
    // Write new viewport size
    write_dword(worldController + 0x78, w);
    write_dword(worldController + 0x7c, h);

    // Call UI configuration method to update scaling
    typedef void (__thiscall *uiproc1)(DWORD, DWORD);
    const uiproc1 ui_configureUIScale = (uiproc1)0x40f2a0;

    ui_configureUIScale(worldController, w);

    // Call UI configuration method to update mouse bounds
    typedef void (__thiscall *uiproc2)(DWORD, int, int, int, int);
    const uiproc2 ui_configureUIMouseArea = (uiproc2)0x408740;

    int w_half = (w+1) / 2, h_half = (h+1) / 2;
    ui_configureUIMouseArea(read_dword(worldController + 0x50), -w_half, -h_half, w_half, h_half);

    // Patch raycast system to use UI viewport size instead of D3D viewport size
    DWORD addr = 0x6f5157;
    const BYTE patch[] = {
        0xa1, 0xdc, 0x67, 0x7c, 0x00,       // mov eax, eMaster
        0x8b, 0x78, 0x78,                   // mov edi, [eax+0x78]
        0x8b, 0x40, 0x7c,                   // mov eax, [eax+0x7c]
        0x90, 0x90, 0x90                    // nops
    };

    VirtualMemWriteAccessor vw((void*)addr, sizeof(patch));
    memcpy((void*)addr, patch, sizeof(patch));
}

//-----------------------------------------------------------------------------

// patchUIConfigure - Patches the normal call to ui_configureUIScale to redirect to a new function.
//                    MWBridge is not required to be loaded for this function.
void MWBridge::patchUIConfigure(void (_stdcall* newfunc)()) {
    DWORD addr = 0x40e554;
    BYTE patch[] = {
        0xb8, 0xff, 0xff, 0xff, 0xff,       // mov eax, newfunc
        0xff, 0xd0,                         // call eax
        0xeb, 0x06                          // jmp past rest of block
    };

    VirtualMemWriteAccessor vw((void*)addr, sizeof(patch));
    memcpy((void*)addr, patch, sizeof(patch));
    write_ptr(addr + 1, reinterpret_cast<void*>(newfunc));
}

//-----------------------------------------------------------------------------

// patchSplashScreen - Patches the splash screen quad so that it renders without
//                     gaps at the screen edge when multisampling is on.
void MWBridge::patchSplashScreen(unsigned int width, unsigned int height) {
    const float dx = -0.5 / width, dy = 0.5 / height;

    // Patch screen quad vertex coordinates with half pixel offset
    DWORD addr = 0x458E89;
    VirtualMemWriteAccessor vw((void*)addr, 0x5A);
    write_float(0x458E89 + 6, dx);
    write_float(0x458E93 + 6, dy);
    write_float(0x458EA4 + 3, 1.0 + dx);
    write_float(0x458EAB + 3, dy);
    write_float(0x458EB9 + 3, 1.0 + dx);
    write_float(0x458EC0 + 3, 1.0 + dy);
    write_float(0x458ECE + 3, dx);
    write_float(0x458ED5 + 3, 1.0 + dy);

    // Patch texture wrap mode to clamp
    DWORD addr2 = 0x4595E1;
    VirtualMemWriteAccessor vw2((void*)addr2, 4);
    write_dword(addr2, 0);
}

//-----------------------------------------------------------------------------

static int (__cdecl* patchFrameTimerTarget)();

// patchFrameTimer - Patches certain calls to timeGetTime to redirect to a new function.
void MWBridge::patchFrameTimer(int (__cdecl* newfunc)()) {
    DWORD addrs[] = { 0x403b52, 0x4535fd, 0x453615, 0x453638 };

    patchFrameTimerTarget = newfunc;

    for (int i = 0; i != sizeof(addrs)/sizeof(addrs[0]); ++i) {
        VirtualMemWriteAccessor vw((void*)addrs[i], sizeof(&patchFrameTimerTarget));
        write_dword(addrs[i], reinterpret_cast<DWORD>(&patchFrameTimerTarget));
    }
}

//-----------------------------------------------------------------------------

static void (__cdecl* patchResolveDuringInitFunc)();

static void __fastcall patchResolveDuringInitShim(void* worldController) {
    // Call original function.
    const auto resolveScriptInternalIDs = reinterpret_cast<void (__thiscall*)(void*)>(0x40FC40);
    resolveScriptInternalIDs(worldController);

    patchResolveDuringInitFunc();
}

// patchResolveDuringInit - Inserts a callback where game data is initialized or re-initialized.
void MWBridge::patchResolveDuringInit(void (__cdecl* newfunc)()) {
    DWORD addrs[] = { 0x419AC4, 0x4C601D, 0x5FB11A, 0x5FE929 };

    patchResolveDuringInitFunc = newfunc;

    for (int i = 0; i != sizeof(addrs)/sizeof(addrs[0]); ++i) {
        VirtualMemWriteAccessor vw((void*)addrs[i], 5);
        write_dword(addrs[i] + 1, reinterpret_cast<DWORD>(&patchResolveDuringInitShim) - addrs[i] - 5);
    }
}

//-----------------------------------------------------------------------------

struct NiDX8Renderer {
    void* vtbl;
    int unknown_0x4[8];
    IDirect3DDevice8* d3dDevice;
    int unknown_0x28[414];
};
static_assert(sizeof(NiDX8Renderer) == 0x6A0);

struct NiSourceTexture {
    void* vtbl;
    int unknown_0x4[10];
    const char* filename;
    const char* filenameOnPC;
    void* pixelData;
    bool isStatic;
};
static_assert(sizeof(NiSourceTexture) == 0x3C);

struct NiDX8RendererTextureData {
    void* vtbl;
    void* unknown_0x4;
    NiSourceTexture* sourceTexture;
    void* unknown_0xC;
    NiDX8Renderer* renderer;
    int pixelFormat[10];
    void* d3dPalette;
    int d3dPaletteRevision;
    unsigned int width, height;
    unsigned int levels;
    bool bMipmap;
    int unknown_0x54;
    void* sourcePalette;
    int sourcePaletteRevision;
    IDirect3DTexture8* d3dTexture;
    int sourceRevision;
};
static_assert(sizeof(NiDX8RendererTextureData) == 0x68);

static HRESULT __stdcall patchLoadTexture2DCreate(IDirect3DDevice8* device, NiDX8RendererTextureData* sourceTextureData, D3DFORMAT d3dFormat) {
    // Static texture: Create staging texture in system memory pool
    // Dynamic texture: Create texture in managed pool
    auto width = sourceTextureData->width, height = sourceTextureData->height, levels = sourceTextureData->levels;
    auto pool = sourceTextureData->sourceTexture->isStatic ? D3DPOOL_SYSTEMMEM : D3DPOOL_MANAGED;

    void* d3d8Vtbl = *reinterpret_cast<void**>(device);
    auto d3d8CreateTexture = *reinterpret_cast<HRESULT(__stdcall**)(IDirect3DDevice8*, UINT, UINT, UINT, DWORD, DWORD, DWORD, IDirect3DTexture8**)>((char*)d3d8Vtbl + 0x50);

    return d3d8CreateTexture(device, width, height, levels, 0, d3dFormat, pool, &sourceTextureData->d3dTexture);
}

static void __stdcall patchLoadTexture2DUpload(NiDX8RendererTextureData* sourceTextureData, D3DFORMAT d3dFormat) {
    // This upload step is only needed if it is a static texture
    if (sourceTextureData->sourceTexture->isStatic) {
        auto width = sourceTextureData->width, height = sourceTextureData->height, levels = sourceTextureData->levels;
        IDirect3DDevice8* device = sourceTextureData->renderer->d3dDevice;
        IDirect3DTexture8* stagingTexture = sourceTextureData->d3dTexture;
        IDirect3DTexture8* texture = nullptr;

        // Create texture in default pool
        void* d3d8Vtbl = *reinterpret_cast<void**>(device);
        auto d3d8CreateTexture = *reinterpret_cast<HRESULT(__stdcall**)(IDirect3DDevice8*, UINT, UINT, UINT, DWORD, DWORD, DWORD, IDirect3DTexture8**)>((char*)d3d8Vtbl + 0x50);
        auto d3d8UpdateTexture = *reinterpret_cast<HRESULT(__stdcall**)(IDirect3DDevice8*, IDirect3DTexture8*, IDirect3DTexture8*)>((char*)d3d8Vtbl + 0x74);

        if (SUCCEEDED(d3d8CreateTexture(device, width, height, levels, 0, d3dFormat, D3DPOOL_DEFAULT, &texture))) {
            // Move texture from staging into final texture
            d3d8UpdateTexture(device, stagingTexture, texture);
            sourceTextureData->d3dTexture = texture;
            reinterpret_cast<IUnknown*>(stagingTexture)->Release();
        }
    }
}

// patchLoadTexture2D - Changes texture creation from D3DPOOL_MANAGED to D3DPOOL_DEFAULT, by loading through a staging texture
// This should reduce process memory footprint by removing managed textures.
void MWBridge::patchLoadTexture2D() {
    DWORD addr1 = 0x6BFC4B, addr2 = 0x6BFD3B, addr3 = 0x6BFCC1;
    BYTE patch1[] = {
        0x52,                               // push edx (d3dFormat)
        0x56,                               // push esi (sourceTextureData)
        0x53,                               // push ebx (d3dDevice)
        0xb8, 0xff, 0xff, 0xff, 0xff,       // mov eax, newfunc
        0xff, 0xd0,                         // call eax
        0xeb, 0x0f                          // jmp past rest of block
    };
    BYTE patch2[] = {
        0x8b, 0x54, 0x24, 0x10,             // mov edx, [esp+d3dFormat]
        0x52,                               // push edx (d3dFormat)
        0x56,                               // push esi (sourceTextureData)
        0xb8, 0xff, 0xff, 0xff, 0xff,       // mov eax, newfunc
        0xff, 0xd0,                         // call eax
        0xeb, 0x09                          // jmp past rest of block
    };

    // Initially load texture into a staging texture if static
    VirtualMemWriteAccessor vw1((void*)addr1, 1);
    memcpy((void*)addr1, patch1, sizeof(patch1));
    write_ptr(addr1 + 4, reinterpret_cast<void*>(patchLoadTexture2DCreate));

    // Overwrite some useless code path with a call to upload the staging texture to a default pool texture
    VirtualMemWriteAccessor vw2((void*)addr2, sizeof(patch2));
    memcpy((void*)addr2, patch2, sizeof(patch2));
    write_ptr(addr2 + 7, reinterpret_cast<void*>(patchLoadTexture2DUpload));

    // Make this code re-use another dead stack variable instead of the d3dFormat variable which is still needed
    VirtualMemWriteAccessor vw3((void*)addr3, 0x40);
    write_byte(0x6BFCC7, 0x18);
    write_byte(0x6BFCD7, 0x18);
    write_byte(0x6BFCE3, 0x24);
}

//-----------------------------------------------------------------------------

// patchLightParticleMaterialModifier - Fix code that quenches light particles to stop affecting shared emissive materials
// In conjunction with per-pixel lighting, an engine bug causes fire particles from lights to be weak and transparent
void MWBridge::patchLightParticleMaterialModifier() {
    DWORD addr = 0x4D2789;

    // Jump over code that affects the particle emissive material
    VirtualMemWriteAccessor vw((void*)addr, 1);
    write_byte(addr, 0xEB);
}

//-----------------------------------------------------------------------------

static void __fastcall patchCameraClick(void* camera, int edx, bool dontFinishAccumulating) {
    const auto NiCamera_Click = reinterpret_cast<void (__thiscall*)(void*, bool)>(0x6CC7B0);

    if (dontFinishAccumulating) {
        // Call original code.
        NiCamera_Click(camera, true);
    }
    else {
        auto scenePtr = *reinterpret_cast<char**>(reinterpret_cast<char*>(camera) + 0x128);
        WORD *flagsPtr = reinterpret_cast<WORD*>(scenePtr + 0x14);

        // Render, but split accumulation to a new scene.
        NiCamera_Click(camera, true);

        // Hide scene and only render accumulator contents.
        auto previousFlags = *flagsPtr;
        *flagsPtr = 0x9; // AppCulled + IsVisual
        NiCamera_Click(camera, false);
        *flagsPtr = previousFlags;
    }
}

// patchWorldRenderingAccumulation - Alter rendering of cells without water, so that alphas are deferred to a new scene, enabling detection
void MWBridge::patchWorldRenderingAccumulation() {
    DWORD addr = 0x41C654;

    // Patch main scene rendering function.
    VirtualMemWriteAccessor vw((void*)addr, 4);
    write_dword(addr + 1, reinterpret_cast<DWORD>(&patchCameraClick) - addr - 5);
}

//-----------------------------------------------------------------------------

// getGMSTPointer - Gets a pointer directly to the data of a GMST (of any type)
void* MWBridge::getGMSTPointer(DWORD id) {
    DWORD addr = read_dword(eEnviro);
    addr = read_dword(addr);
    addr = read_dword(addr + 0x18);
    addr = read_dword(addr + 4 * id);
    return (void*)(addr + 0x10);
}

//-----------------------------------------------------------------------------

// getKeybindCode - Gets the scancode that an action is bound to
// action -> the keybind order in the Morrowind controls menu
DWORD MWBridge::getKeybindCode(DWORD action) {
    DWORD addr = read_dword(eMaster1 + 0x4c) + 0x1b3c;
    return read_dword(addr + 16*action);
}

//-----------------------------------------------------------------------------

// getPlayerName - Returns the player's name, or null if not loaded
const char* MWBridge::getPlayerName() {
    DWORD macp = getPlayerMACP();
    if (macp == 0) {
        return nullptr;
    }

    // Get name from base NPC
    DWORD npcClone = read_dword(macp + 0x560);
    DWORD npcBase = read_dword(npcClone + 0x6c);
    return reinterpret_cast<const char*>(read_dword(npcBase + 0x70));
}

//-----------------------------------------------------------------------------

// getGameHour - Returns the value of the script global GameHour
float MWBridge::getGameHour() {
    DWORD gvar = read_dword(eMaster1 + 0xa8);
    return read_float(gvar + 0x34);
}

//-----------------------------------------------------------------------------

// getDaysPassed - Returns the value of the script global DaysPassed
int MWBridge::getDaysPassed() {
    DWORD gvar = read_dword(eMaster1 + 0xb8);
    return int(read_float(gvar + 0x34));
}

//-----------------------------------------------------------------------------

// getFrameBeginMillis - Returns timer millis measured at start of frame
int MWBridge::getFrameBeginMillis() {
    return read_dword(eMaster1 + 0x20);
}

//-----------------------------------------------------------------------------

// getGlobalVar - Get global variable record
void* MWBridge::getGlobalVar(const char *id) {
    const auto RecordsHandler_getGlobal = reinterpret_cast<void* (__thiscall*)(DWORD, const char *)>(0x4BA820);

    DWORD addr = read_dword(eEnviro);
    addr = read_dword(addr);
    return RecordsHandler_getGlobal(addr, id);
}

float MWBridge::getGlobalVarValue(const void* globalVar) {
    const char *p = reinterpret_cast<const char*>(globalVar);
    return *reinterpret_cast<const float*>(p + 0x34);
}

// getDialogue - Get dialogue record
void* MWBridge::getDialogue(const char *id) {
    const auto RecordsHandler_getDialogue = reinterpret_cast<void* (__thiscall*)(DWORD, const char *)>(0x4BA8D0);

    DWORD addr = read_dword(eEnviro);
    addr = read_dword(addr);
    return RecordsHandler_getDialogue(addr, id);
}

int MWBridge::getJournalIndex(const void* dialogue) {
    const char *p = reinterpret_cast<const char*>(dialogue);
    return *reinterpret_cast<const int*>(p + 0x2C);
}

// findFirstReferenceById - Find first reference to object
void* MWBridge::findFirstReferenceById(const char *id) {
    const auto RecordsHandler_findFirstReferenceById = reinterpret_cast<void* (__thiscall*)(DWORD, const char *)>(0x4B8F50);

    DWORD addr = read_dword(eEnviro);
    addr = read_dword(addr);
    return RecordsHandler_findFirstReferenceById(addr, id);
}

unsigned int MWBridge::getRecordFlags(const void* record) {
    const char *p = reinterpret_cast<const char*>(record);
    return *reinterpret_cast<const unsigned int*>(p + 8);
}
