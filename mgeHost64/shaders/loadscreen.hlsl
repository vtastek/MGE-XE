// The loading screens (loadscreen.cpp): creatures drawn once, shown two ways. FIG draws the lit figure and, from the same
// geometry, the pen strokes; COMP lays both over the parchment, the front (figure space, broken up by large noise) deciding
// which. IMG = the logo, names, text. Display-referred throughout, like the game's own splash art. Compiled at load
// (D3DCompile, 5.1), so an edit needs no build.

cbuffer Frame : register(b0) {
    float4 gOut;        // output size in pixels, supersampling factor, parchment index
    float4 gInk;        // ink colour rgb, strength
    float4 gLine;       // outline radius (px at 1080), depth edge gain, normal edge gain, line wobble (px at 1080)
    float4 gBg;         // parchment uv scale xy, offset zw
    float4 gDodge;      // strength, reach (screen heights), 1 = the dark stage: no paper, no ink
    float4 gMist;       // the dark stage: seconds since the screen came up, how much mist
};
cbuffer Figure : register(b1) {
    row_major float4x4 fClip;    // model -> clip
    row_major float4x4 fView;    // model -> figure view space, 1 unit = the model's height; x right, y up, z to the eye
    float4 fFront;      // front position, softness, noise amount, noise size (in model heights)
    float4 fAxis;       // the front's direction in figure view space, seed
    float4 fFade;       // the figure fades into the paper below: start, end (figure view y), noise amount, how far it is drawn (0..1)
    float4 fHatch;      // stroke spacing (px at 1080), darkness, stroke wobble, how far it is coloured
    float4 fKey;        // light direction (figure view space), strength
    float4 fAmb;        // ambient, contrast, specular, 3D saturation
    float4 fPen;        // how strongly the texture's drawing shows in the ink, its fine and wide mips, brightness
    float4 fKeyColor;   // the dark stage: the first light's colour, 1 = we are on it
    float4 fSecond;     // the other light: its direction, one shadow texel
    float4 fSecondColor; // w: 1 = the figure lies on the ground
    float4 fGround;     // that ground: its normal, distance from the figure's middle (figure view space)
    float4 fRay;        // place on the screen -> direction from the eye, at (0, 0, kEye): scale, middle
    float4 fStroke;     // the pen's way (penWasHere): how many hands, turns from top to bottom, slant (radians), how long the gaps take to fill
    float4 fStroke2;    // the line's thickness (in turns), its softness, how unsteady, how far the hands are apart in time
};
cbuffer Draw : register(b2) { uint dTex; float dAlphaRef; uint dPad0, dPad1; float4 dColor; float4 dRect; };
Texture2D gTex[] : register(t0, space1);
Texture2D<float> gShadow : register(t4, space2);   // both lights' maps, side by side
SamplerState gWrap : register(s0);
SamplerState gClamp : register(s1);

float hash(float3 p) { p = frac(p * 0.3183099f + float3(0.71f, 0.113f, 0.419f)); p *= 17.0f; return frac(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(float3 x) {
    const float3 i = floor(x); float3 f = frac(x); f = f * f * (3.0f - 2.0f * f);
    return lerp(lerp(lerp(hash(i), hash(i + float3(1, 0, 0)), f.x), lerp(hash(i + float3(0, 1, 0)), hash(i + float3(1, 1, 0)), f.x), f.y),
                lerp(lerp(hash(i + float3(0, 0, 1)), hash(i + float3(1, 0, 1)), f.x), lerp(hash(i + float3(0, 1, 1)), hash(i + float3(1, 1, 1)), f.x), f.y), f.z);
}
float fbm(float3 p) { return 0.57f * noise(p) + 0.29f * noise(p * 2.03f + 7.1f) + 0.14f * noise(p * 4.1f + 3.7f); }

// ---- FIG --------------------------------------------------------------------------------------------------------------
struct FigIn  { float3 pos : POSITION; float3 nrm : NORMAL; float2 uv : TEXCOORD0; float3 rest : TEXCOORD1; };
struct FigOut { float4 clip : SV_Position; float3 nrm : NORMAL; float2 uv : TEXCOORD0; float3 rest : TEXCOORD1; float3 view : TEXCOORD2; };
FigOut FigVS(FigIn i) {
    FigOut o;
    o.clip = mul(fClip, float4(i.pos, 1.0f));
    o.view = mul(fView, float4(i.pos, 1.0f)).xyz;
    o.nrm  = mul((float3x3)fView, i.nrm);
    o.uv   = i.uv;
    o.rest = i.rest;
    return o;
}

// One family of pen strokes: lines where the plane family dot(p, axis) = n cuts the surface, so they run round the form.
// Their spacing on screen stays put: every second line thins out before the spacing doubles. duty = how much of it is ink.
float strokes(float s, float perPixel, float spacingPx, float duty) {
    const float lod = log2(max(perPixel * spacingPx, 1e-9f)), base = floor(lod), k = lod - base;
    const float x = s * exp2(-base), n = floor(x + 0.5f), d = abs(x - n);
    const bool odd = frac(n * 0.5f) > 0.25f;
    const float w = 0.5f * duty * (1.0f + k) * (odd ? 1.0f - k : 1.0f);   // (the kept lines take over the ink of the fading ones)
    const float aa = max(perPixel * exp2(-base), 1e-6f);
    return saturate((w - d) / aa + 0.5f) * saturate(w / aa * 2.0f);
}

// Any light into 0..1: straight up to kKnee, then a shoulder that never reaches 1. On the brightest channel, so a strong light
// keeps the colour; what is far over goes to white by itself.
float3 tone3D(float3 c) {
    const float kKnee = 0.7f;
    c = max(c, 0.0f);
    const float m = max(c.r, max(c.g, c.b));
    if (m <= kKnee) { return c; }
    const float to = kKnee + (1.0f - kKnee) * (1.0f - exp(-(m - kKnee) / (1.0f - kKnee)));
    return lerp(c * (to / m), to.xxx, 0.6f * saturate(1.0f - 2.0f / (m + 1.0f)));
}

// The dark stage's two lights cast shadows: hair on a face, an arm on the chest. A map holds a box around the figure as the light sees it.
static const float kReach = 1.05f;   // half its side, in figure heights
float3 inLight(float3 p, float3 l) {   // -1..1 across, 0..1 from the light
    const float3 r = normalize(cross(float3(0, 1, 0), l)), u = cross(l, r);
    return float3(dot(p, r) / kReach, dot(p, u) / kReach, 0.5f - 0.5f * dot(p, l) / kReach);
}
struct ShadowOut { float4 clip : SV_Position; float2 uv : TEXCOORD0; };
ShadowOut ShadowVS(FigIn i) {
    ShadowOut o;
    o.clip = float4(inLight(mul(fView, float4(i.pos, 1.0f)).xyz, normalize(dPad0 ? fSecond.xyz : fKey.xyz)), 1.0f);
    o.uv = i.uv;
    return o;
}
void ShadowPS(ShadowOut i) { if (dAlphaRef >= 0.0f && gTex[dTex].Sample(gWrap, i.uv).a <= dAlphaRef) { discard; } }
float lit2(float3 p, float3 n, float3 l, uint which, float2 pixel) {   // 1 = the light reaches it
    const float3 q = inLight(p + n * 0.004f, l);
    const float2 at = q.xy * float2(0.5f, -0.5f) + 0.5f;
    const float turn = 6.2831853f * frac(52.9829189f * frac(dot(pixel, float2(0.06711056f, 0.00583715f))));
    float sum = 0.0f;
    [unroll] for (int k = 0; k < 16; ++k) {
        const float a = k * 2.3999632f + turn, r = sqrt((k + 0.5f) / 16.0f) * 5.0f * fSecond.w;
        const float2 s = saturate(at + float2(cos(a), sin(a)) * r);
        sum += gShadow.SampleLevel(gClamp, float2((s.x + which) * 0.5f, s.y), 0) + 0.0015f >= q.z ? 1.0f : 0.0f;
    }
    return sum / 16.0f;
}
// The ground under the dead: rough stone in a pool of the first light, with their shadow on it.
static const float kEye = 3.4f;   // (loadscreen.cpp fill)
float3 ground(float2 uv, float2 pixel) {
    const float3 dir = float3((float2(uv.x, 1.0f - uv.y) * 2.0f - 1.0f - fRay.zw) * fRay.xy, -1.0f);
    const float down = dot(dir, fGround.xyz);
    if (down > -1e-4f) { return 0.0f; }
    const float3 p = float3(0, 0, kEye) + dir * ((fGround.w - fGround.z * kEye) / down);
    const float away = length(p - fGround.xyz * fGround.w);
    if (away > 1.0f) { return 0.0f; }
    const float stone = fbm(p * 9.0f + 3.0f), grain = fbm(p * 70.0f), pool = pow(saturate(1.0f - away * away), 2.0f);
    const float3 l = normalize(fKey.xyz);
    const float hit = saturate(dot(fGround.xyz, l) + (grain - 0.5f) * 0.5f + (stone - 0.5f) * 0.6f);
    return tone3D(fKeyColor.rgb * fKey.w * 0.16f * (0.5f + stone) * hit * pool * lit2(p, fGround.xyz, l, 0, pixel));
}
float3 stage(FigOut i, float3 n, float3 albedo) {
    const float3 v = float3(0, 0, 1);
    float3 sum = albedo * fAmb.x * (0.6f * fKeyColor.rgb + 0.4f * fSecondColor.rgb);
    [unroll] for (uint k = 0; k < 2; ++k) {
        const float3 l = normalize(k ? fSecond.xyz : fKey.xyz), c = k ? fSecondColor.rgb : fKeyColor.rgb * fKey.w;
        const float ndl = saturate(dot(n, l));
        if (ndl <= 0.0f) { continue; }
        const float spec = pow(saturate(dot(n, normalize(l + v))), 28.0f) * fAmb.z;
        sum += c * ndl * (albedo + spec) * lit2(i.view, n, l, k, i.clip.xy);
    }
    return tone3D(sum);
}

// The drawing comes the way a hand scribbles: one line that never lifts, swinging from side to side in S after S on its way down, round
// at the turns; a few hands next to each other, each with its own lane. The line is there first, the gaps between its swings fill
// after it. 1 = the pen has been here.
float penWasHere(float2 at, float progress) {
    const float2 bend = float2(noise(float3(at * 4.0f, 31.0f + fAxis.w)), noise(float3(at * 4.0f, 47.0f + fAxis.w))) - 0.5f;
    const float2 p = at + bend * fStroke2.z, side = float2(cos(fStroke.z), sin(fStroke.z));
    const float lanes = max(1.0f, fStroke.x), turns = max(1.0f, fStroke.y);
    const float down = saturate(dot(p, float2(side.y, -side.x)) / 1.35f + 0.5f) * turns, across = clamp(dot(p, side) / 1.35f + 0.5f, 0.0f, 0.9999f) * lanes;
    const float last = turns * (1.0f + fStroke2.w) + fStroke.w * max(0.0f, 0.8f - fStroke2.x) + 1.0f + fStroke2.y;   // (at the turns the swings lie up to 1.6 apart)
    float first = 1e9f;
    [unroll] for (int l = 0; l < 2; ++l) {   // this lane's hand and the nearer neighbour's: they reach a little over
        const float lane = floor(across) + (l ? (frac(across) < 0.5f ? -1.0f : 1.0f) : 0.0f);
        if (lane < 0.0f || lane >= lanes) { continue; }
        const float v = (across - lane - 0.5f) * 2.0f / 1.25f, over = max(0.0f, abs(v) - 1.0f);
        const float swing = asin(clamp(v, -1.0f, 1.0f)) / 3.1415927f, own = hash(float3(lane, 5.0f, fAxis.w));
        const float at0 = floor(down - own);
        [unroll] for (int k = -1; k <= 2; ++k) {   // the line passes here once in every swing: x = sin(pi * way)
            const float n = at0 + k, way = n + own + (frac(n * 0.5f) > 0.25f ? -swing : swing);
            const float away = max(0.0f, abs(down - way) + over * 2.0f - fStroke2.x);
            first = min(first, max(way, 0.0f) + turns * fStroke2.w * hash(float3(lane, 9.0f, fAxis.w)) + fStroke.w * away);
        }
    }
    return smoothstep(first, first + max(fStroke2.y, 1e-3f), progress * last);
}

struct FigPix { float4 color : SV_Target0; float4 aux : SV_Target1; float4 nrm : SV_Target2; };
FigPix FigPS(FigOut i) {
    const float4 tex = gTex[dTex].Sample(gWrap, i.uv);
    if (dAlphaRef >= 0.0f && tex.a <= dAlphaRef) { discard; }
    float3 n = normalize(i.nrm);
    const float3 v = float3(0, 0, 1);
    if (dot(n, v) < 0.0f) { n = -n; }
    const float3 l = normalize(fKey.xyz);
    // The inside of a hood or a robe: little light gets there. Told by the authored normal, the winding is not reliable.
    const float inside = saturate(-dot(normalize(i.nrm), v) * 4.0f);
    const float open = lerp(1.0f, 0.3f, inside), ndl = saturate(dot(n, l)) * open;
    const float spec = pow(saturate(dot(n, normalize(l + v))), 24.0f) * fAmb.z;
    const float light = fAmb.x * (0.75f + 0.25f * n.y) * open + fKey.w * ndl;
    const float3 albedo = tex.rgb * dColor.rgb;
    if (fKeyColor.w > 0.0f) {
        FigPix s;
        s.color = float4(stage(i, n, albedo), 1.0f);
        s.aux = float4(1.0f, smoothstep(fFade.y, fFade.x, i.view.y), 0.0f, 0.0f);
        s.nrm = 0.0f;
        return s;
    }
    float3 lit = albedo * light + spec * ndl;
    lit = lerp(dot(lit, float3(0.3f, 0.59f, 0.11f)).xxx, lit, fAmb.w);
    lit = tone3D(lit);
    lit = lerp(lit, lit * lit * (3.0f - 2.0f * lit), fAmb.y);   // (this curve is only one inside 0..1)

    // The front: ink behind, 3D before it.
    const float3 np = i.view / max(fFront.w, 1e-3f) + fAxis.w;
    const float where = dot(i.view, fAxis.xyz) + (fbm(np) - 0.5f) * 2.0f * fFront.z;
    const float t = smoothstep(fFront.x - fFront.y, fFront.x + fFront.y, where) * penWasHere(i.view.xy, fHatch.w);
    const float fade = penWasHere(i.view.xy, fFade.w) * smoothstep(fFade.y, fFade.x, i.view.y + (fbm(np * 1.7f + 11.0f) - 0.5f) * 2.0f * fFade.z);

    // The pen: the tone is the light on the form with some of the texture's own drawing in it.
    // "Its own drawing" = the texture against its surroundings, so a dark cloth is not a black blot but its folds still are lines.
    const float3 kLuma = float3(0.3f, 0.59f, 0.11f);
    const float lod = gTex[dTex].CalculateLevelOfDetail(gWrap, i.uv);
    const float fine = dot(gTex[dTex].SampleLevel(gWrap, i.uv, lod + fPen.y).rgb, kLuma), wide = dot(gTex[dTex].SampleLevel(gWrap, i.uv, lod + fPen.z).rgb, kLuma);
    const float drawn = (fine + 0.03f) / (wide + 0.03f);
    const float tone = saturate((0.3f * open + 0.8f * ndl) * lerp(1.0f, wide * 2.2f, 0.35f) * pow(max(drawn, 1e-3f), fPen.x) + fPen.w);
    const float px = gOut.y / 1080.0f * gOut.z;
    const float3 a1 = normalize(float3(0.25f, 0.35f, 1.0f)), a2 = normalize(float3(0.8f, -0.55f, 0.45f)), a3 = normalize(float3(-0.5f, 0.75f, 0.35f));
    const float3 fw = float3(length(float2(ddx(dot(i.rest, a1)), ddy(dot(i.rest, a1)))), length(float2(ddx(dot(i.rest, a2)), ddy(dot(i.rest, a2)))),
                             length(float2(ddx(dot(i.rest, a3)), ddy(dot(i.rest, a3)))));
    const float unit = max(fw.x, max(fw.y, fw.z));   // model units per pixel here
    const float bend = (noise(i.rest / max(unit * 40.0f * px, 1e-6f)) - 0.5f) * fHatch.z * fHatch.x * px;
    const float dash = 0.65f + 0.7f * noise(i.rest / max(unit * 14.0f * px, 1e-6f) + 5.0f);   // the pen lifts and presses
    const float d = fHatch.y * dash;
    float ink = 0.0f;
    ink = max(ink, strokes(dot(i.rest, a1) + bend * fw.x, fw.x, fHatch.x * px, saturate((0.55f - tone) * 2.2f * d)));
    ink = max(ink, strokes(dot(i.rest, a2) + bend * fw.y, fw.y, fHatch.x * px, saturate((0.22f - tone) * 3.0f * d)));
    ink = max(ink, strokes(dot(i.rest, a3) + bend * fw.z, fw.z, fHatch.x * px, saturate((0.12f - tone) * 5.0f * d)));

    ink = max(ink, smoothstep(0.10f, 0.02f, tone * dash));   // the darkest places are simply filled in

    FigPix o;
    o.color = float4(lit, 1.0f);
    o.aux   = float4(t, fade, ink, i.view.z + 8.0f);
    o.nrm   = float4(n * 0.5f + 0.5f, tone);
    return o;
}

// ---- COMP -------------------------------------------------------------------------------------------------------------
struct Full { float4 clip : SV_Position; float2 uv : TEXCOORD0; };
Full FullVS(uint id : SV_VertexID) {
    Full o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.clip = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
Texture2D<float4> gColor : register(t0, space2);
Texture2D<float4> gAux   : register(t1, space2);
Texture2D<float4> gNrm   : register(t2, space2);
Texture2D<float>  gCover : register(t3, space2);   // CoverPS

// The original screens dodge the parchment right around what is on it: a pale rim that hugs the outline, blue most, so the paper
// turns less orange there and not only brighter (screens sharing one parchment: blue +21 % at the outline, +8 % a pixel of 200
// further out). Farther out the paper stays as it is. The letters bring their own rim (loadscreen.cpp drawText).
// It is found on a grid of points, 16 pixels apart at 2560x1600: per pixel it took 5 ms there.
// The figures' cover, averaged over each of 320 x 200 places. (Single points of the full picture came and went with every small
// movement of an outline: the paper flickered in patches.)
float CoverPS(Full i) : SV_Target {
    const float2 cell = gOut.xy * gOut.z / float2(320, 200);
    const int2 lo = int2(floor(i.clip.xy) * cell), n = max(1, int2(ceil(cell))), hi = int2(gOut.xy * gOut.z) - 1;
    float sum = 0.0f;
    [loop] for (int y = 0; y < n.y; ++y) {
        [loop] for (int x = 0; x < n.x; ++x) { const int2 q = min(lo + int2(x, y), hi); sum += gColor[q].a * gAux[q].y; }
    }
    return sum / (n.x * n.y);
}
struct Comp { float4 clip : SV_Position; float2 uv : TEXCOORD0; float near : TEXCOORD1; };
Comp CompVS(uint id : SV_VertexID, uint cell : SV_InstanceID) {   // 160 x 100 cells, two triangles each
    static const uint2 corner[6] = { uint2(0, 0), uint2(1, 0), uint2(0, 1), uint2(0, 1), uint2(1, 0), uint2(1, 1) };
    Comp o;
    o.uv = float2(uint2(cell % 160, cell / 160) + corner[id]) / float2(160, 100);
    o.clip = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    float near = 0.0f, sum = 0.0f;
    [loop] for (int k = 0; k < 48 && gDodge.x > 0.0f; ++k) {
        const float r = sqrt((k + 0.5f) / 48.0f), a = k * 2.3999632f, w = exp(-2.0f * r * r);
        near += w * gCover.SampleLevel(gClamp, o.uv + float2(cos(a) * gOut.y / gOut.x, sin(a)) * r * gDodge.y, 0); sum += w;
    }
    o.near = saturate(near / max(sum, 1e-6f) * 2.0f);
    return o;
}
float3 dodged(float3 paper, float2 at, float near) {
    return paper * (1.0f + gDodge.x * near * (0.7f + 0.6f * noise(float3(at / gOut.y * 14.0f, 5.0f))) * float3(0.22f, 0.36f, 0.62f));
}

// Thin mist behind the figure, in the colours of the two lights: dark steel and dark cloth stand out against it as it drifts by.
float3 mist(float2 uv) {
    const float2 p = float2(uv.x * gOut.x / gOut.y, uv.y);
    const float t = gMist.x * 0.055f;
    const float2 bend = float2(fbm(float3(p * 1.7f + float2(t, 0.0f), 0.6f * t)), fbm(float3(p * 1.7f + float2(4.0f, 9.0f - t), 0.6f * t + 5.0f))) - 0.5f;
    const float m = smoothstep(0.34f, 0.72f, fbm(float3(p * float2(1.9f, 2.8f) + bend * 2.2f + float2(-1.6f * t, 0.5f * t), t + 11.0f)));
    // Round the figure's upper half, gone before the words; the light from behind colours its own side.
    const float2 off = p - float2((0.5f * fRay.z + 0.5f) * gOut.x / gOut.y, fSecondColor.w > 0.0f ? 0.62f : 0.42f);
    const float near = exp(-dot(off * float2(1.35f, 0.9f), off * float2(1.35f, 0.9f)) * 2.4f);
    const float side = saturate(0.5f + off.x * sign(fSecond.x) * 1.2f);
    float3 c = lerp(0.35f * fKeyColor.rgb * fKey.w + 0.10f * fSecondColor.rgb, 0.45f * fSecondColor.rgb + 0.05f * fKeyColor.rgb, side);
    c = lerp(dot(c, float3(0.3f, 0.59f, 0.11f)).xxx, c, 0.6f);
    return c * near * (0.05f + 0.31f * m) * gMist.y;
}
float4 CompPS(Comp i) : SV_Target {
    const int n = max(1, (int)ceil(gOut.z - 0.01f));   // samples per axis: the figures' targets are gOut.z times the picture
    if (gDodge.z > 0.0f) {
        float3 under = mist(i.uv);
        if (fSecondColor.w > 0.0f) { under = 0.5f * under + ground(i.uv, i.clip.xy); }
        under += (hash(float3(i.clip.xy, 1.0f)) - 0.5f) / 255.0f;   // (so dark a gradient shows its steps)
        float3 all = 0.0f;
        for (int k = 0; k < n * n; ++k) {
            const int2 q = min(int2((floor(i.clip.xy) + (float2(k % n, k / n) + 0.5f) / n) * gOut.z), int2(gOut.xy * gOut.z) - 1);
            all += lerp(under, gColor[q].rgb, gColor[q].a * gAux[q].y);
        }
        return float4(all / (n * n), 1.0f);
    }
    const float2 size = gOut.xy * gOut.z;
    const int2 hi = int2(size) - 1;
    const float px = gOut.y / 1080.0f * gOut.z;
    const float3 plain = gTex[(uint)gOut.w].SampleLevel(gClamp, i.uv * gBg.xy + gBg.zw, 0).rgb, pale = dodged(plain, i.clip.xy, i.near);
    float3 sum = 0.0f;
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            const int2 c = min(int2((floor(i.clip.xy) + (float2(x, y) + 0.5f) / n) * gOut.z), hi);
            // The pen's hand: the outline is read a little beside itself, by slow noise.
            const float2 wob = (float2(noise(float3(c / (46.0f * px), 3.0f)), noise(float3(c / (46.0f * px), 9.0f))) - 0.5f) * 2.0f * gLine.w * px;
            const int2 e = clamp(c + (int2)round(wob), 0, hi);
            const float4 col = gColor[c], aux = gAux[c], n0 = gNrm[e], a0 = gAux[e];
            const float in0 = gColor[e].a;
            // Only behind the figure: inside the pen's outline the paper stays as dark as it was, or the strokes lose their contrast.
            const float3 paper = lerp(pale, plain, in0 * a0.y);
            const float press = 0.55f + 0.9f * noise(float3(c / (30.0f * px), 17.0f));
            const float rad = gLine.x * px * press;
            float edge = 0.0f, fadeE = a0.y * in0, tE = a0.x * in0, any = in0;
            [unroll] for (int k = 0; k < 8; ++k) {
                const float2 dir = float2(cos(k * 0.7853982f), sin(k * 0.7853982f));
                const int2 q = clamp(e + (int2)round(dir * rad), 0, hi);
                const float inq = gColor[q].a;
                const float4 aq = gAux[q], nq = gNrm[q];
                float ed = abs(inq - in0);
                if (inq > 0.5f && in0 > 0.5f) {
                    ed = saturate((abs(aq.w - a0.w) - 0.02f) * gLine.y);
                    ed = max(ed, saturate((1.0f - dot(nq.xyz * 2.0f - 1.0f, n0.xyz * 2.0f - 1.0f) - 0.35f) * gLine.z));
                }
                edge = max(edge, ed);
                if (inq > any) { any = inq; }
                fadeE = max(fadeE, aq.y * inq); tE = max(tE, aq.x * inq);
            }
            // Ink multiplies the paper. Outside the figure only the outline is left; under the 3D it goes away.
            const float fade = col.a > 0.5f ? aux.y : fadeE, t = col.a > 0.5f ? aux.x : tE;
            const float pen = max(edge * any, col.a * aux.z) * fade * gInk.w * (0.8f + 0.2f * noise(float3(c / (3.0f * px), 2.0f)));
            float3 r = lerp(paper, paper * gInk.rgb, saturate(pen) * (1.0f - 0.85f * t));
            r = lerp(r, col.rgb, col.a * aux.x * aux.y);
            sum += r;
        }
    }
    return float4(sum / (n * n), 1.0f);
}

// ---- VISTA ------------------------------------------------------------------------------------------------------------
// The main menu's view of the land as a pen drawing: outlines and strokes from the finished picture and its depth, on the same
// parchment. The colour comes back by large noise and brightness together, the dark a little before the bright, land and sky
// alike, a pale wash ahead of it.
cbuffer Vista : register(b0) {   // the Frame constants, then:
    float4 vOut, vInk, vLine, vBg;
    float4 vDepth;      // the depth texture's used size
    float4 vNow;        // colour 0..1, 1 (2: the menu is hidden), seed, near plane
    float4 vX, vY, vF;  // the view ray: vF + ndc.x * vX + ndc.y * vY, xyz; vX.w = the water level under the eye,
                        // vF.w = how much of the drawing is gone, 1 = the blank pale page (between two views)
};
Texture2D<float> gDepth : register(t1, space2);

float vistaW(float2 uv) {   // distance along the view, 0 = sky
    const float z = gDepth[min(int2(uv * vDepth.xy), int2(vDepth.xy) - 1)];
    return z > 1e-9f ? vNow.w / z : 0.0f;
}
float3 vistaAt(float2 uv, out float w) {   // where the surface is, from the eye; the sea's surface over its bed
    const float3 ray = vF.xyz + (uv.x * 2.0f - 1.0f) * vX.xyz + (1.0f - uv.y * 2.0f) * vY.xyz;
    w = vistaW(uv);
    const float sea = ray.z < -1e-5f && vX.w < 0.0f ? vX.w / ray.z : 0.0f;
    if (sea > 0.0f && (w <= 0.0f || sea < w)) { w = sea; }
    return ray * w;
}
float vistaLuma(float2 uv) { return dot(gColor.SampleLevel(gClamp, uv, 0).rgb, float3(0.3f, 0.59f, 0.11f)); }

struct VistaIn { float4 clip : SV_Position; float2 uv : TEXCOORD0; nointerpolation float mean : TEXCOORD1; nointerpolation float first : TEXCOORD2; };
VistaIn VistaVS(uint id : SV_VertexID) {
    const Full f = FullVS(id);
    VistaIn o;
    o.clip = f.clip; o.uv = f.uv;
    float first = 1e9f;   // where the land begins: from high above all of it is far, and is drawn as if it were near
    float sum = 0.0f;   // how bright the picture is as a whole: a night's bright is a day's dark
    [loop] for (int k = 0; k < 384; ++k) {
        const float2 at = (float2(k % 24, k / 24) + 0.5f) / float2(24, 16);
        sum += vistaLuma(at);
        const float w = vistaW(at);
        if (w > 0.0f) { first = min(first, w); }
    }
    o.mean = max(sum / 384.0f, 0.01f);
    o.first = first < 1e9f ? max(6000.0f, 1.2f * first) : 6000.0f;
    return o;
}
float4 VistaPS(VistaIn i) : SV_Target {
    const float2 px = 1.0f / vOut.xy;
    const float k = vOut.y / 1080.0f;
    const float2 at = i.clip.xy;
    const float3 col = gColor[int2(at)].rgb;
    const float3 paper = gTex[(uint)vOut.w].SampleLevel(gClamp, i.uv * vBg.xy + vBg.zw, 0).rgb;

    // When the colour comes to this place: the dark first, `bright` 0.5 = as bright as the picture is on the whole.
    const float cloud = fbm(float3(at / (190.0f * k), vNow.z * 13.0f)), fine = fbm(float3(at / (28.0f * k), vNow.z * 7.0f));
    float luma = 2.0f * vistaLuma(i.uv);
    [unroll] for (int c = 0; c < 8; ++c) { luma += vistaLuma(i.uv + float2(cos(c * 0.7853982f), sin(c * 0.7853982f)) * px * k * (c & 1 ? 5.0f : 11.0f)); }
    luma *= 0.1f;
    const float bright = luma / (luma + i.mean);
    const float s = 0.45f * bright + (cloud - 0.5f) * 1.7f + (fine - 0.5f) * 0.15f;
    const float front = lerp(-0.75f, 1.65f, vNow.x);
    const float full = smoothstep(s - 0.12f, s + 0.12f, front - 0.22f), wash = smoothstep(s - 0.06f, s + 0.06f, front);
    if (full >= 1.0f) { return float4(col, 1.0f); }

    // The pen's hand: everything is read a little beside itself, by slow noise.
    const float2 wob = (float2(noise(float3(at / (46.0f * k), 3.0f)), noise(float3(at / (46.0f * k), 9.0f))) - 0.5f) * 2.6f * k;
    const float2 uv = saturate(i.uv + wob * px);
    float w0;
    const float3 p0 = vistaAt(uv, w0);
    const float rad = (0.8f + 0.7f * saturate(1.0f - w0 / 9000.0f) * step(1.0f, w0) + 0.7f * noise(float3(at / (30.0f * k), 17.0f))) * k;

    // Outlines. 1 / distance is linear over a flat surface, so its second difference is 0 there and jumps at an edge.
    float edge = 0.0f;
    const float relief = min(sqrt(i.first / 6000.0f), 3.5f);   // the same ridge is a smaller part of a longer way
    const float q0 = w0 > 0.0f ? 1.0f / w0 : 0.0f;
    [unroll] for (int a = 0; a < 4; ++a) {
        const float2 d = float2(cos(a * 0.7853982f), sin(a * 0.7853982f)) * rad * px;
        float wa, wb;
        vistaAt(uv + d, wa); vistaAt(uv - d, wb);
        const float qa = wa > 0.0f ? 1.0f / wa : 0.0f, qb = wb > 0.0f ? 1.0f / wb : 0.0f;
        const float ref = max(q0, max(qa, qb));
        // Only the nearer side of a step gets the line: the outline belongs to the thing in front.
        const float step2 = relief * (2.0f * q0 - qa - qb) / max(ref, 1e-9f);
        edge = max(edge, saturate((step2 - 0.030f) * 14.0f));
        edge = max(edge, saturate((-step2 - 0.12f) * 6.0f) * 0.7f);
    }

    float ink = 0.0f;
    // Its own drawing: the picture against its surroundings (a dark hill is not a black blot, its folds still are lines).
    float wide = 0.0f, near = 0.0f;
    [unroll] for (int b = 0; b < 8; ++b) {
        const float2 d = float2(cos(b * 0.7853982f + 0.3f), sin(b * 0.7853982f + 0.3f));
        wide += vistaLuma(uv + d * px * 26.0f * k) + vistaLuma(uv + d.yx * px * 11.0f * k);
        near += vistaLuma(uv + d * px * 1.6f * k);
    }
    wide /= 16.0f; near /= 8.0f;
    const float drawn = (near + 0.02f) / (wide + 0.02f);
    if (w0 > 0.0f) {
        float wr, wl, wu, wd;
        const float2 e = px * 1.5f * k;
        const float3 r = vistaAt(uv + float2(e.x, 0), wr), l = vistaAt(uv - float2(e.x, 0), wl);
        const float3 u = vistaAt(uv - float2(0, e.y), wu), dn = vistaAt(uv + float2(0, e.y), wd);
        const float3 dx = abs(wr - w0) < abs(wl - w0) ? r - p0 : p0 - l, dy = abs(wu - w0) < abs(wd - w0) ? u - p0 : p0 - dn;
        float3 n = cross(dx, dy);
        n /= max(length(n), 1e-6f);
        if (dot(n, p0) > 0.0f) { n = -n; }
        const bool sea = abs(p0.z - vX.w) < 1.0f && vX.w < 0.0f;
        const float ndl = saturate(dot(n, normalize(float3(-0.5f, 0.35f, 0.65f))));
        const float haze = saturate(log2(max(w0, i.first) / i.first) / 5.0f);   // far hills: fewer, paler lines
        float tone = saturate((0.25f + 0.85f * ndl) * pow(max(drawn, 1e-3f), 1.6f));
        if (sea) { tone = saturate(0.42f + 0.6f * (drawn - 0.75f)); }
        tone = lerp(tone, 1.0f, 0.75f * haze);
        const float3 a1 = sea ? float3(0, 0, 1) : normalize(float3(0.25f, 0.35f, 1.0f)), a2 = normalize(float3(0.8f, -0.55f, 0.45f)), a3 = normalize(float3(-0.5f, 0.75f, 0.35f));
        const float3 fw = float3(length(float2(dot(dx, a1), dot(dy, a1))), length(float2(dot(dx, a2), dot(dy, a2))), length(float2(dot(dx, a3), dot(dy, a3)))) / (1.5f * k);
        const float bend = (noise(float3(at / (38.0f * k), 21.0f)) - 0.5f) * 1.6f;
        const float dash = 0.6f + 0.8f * noise(float3(at / (13.0f * k), 5.0f)), sp = 4.2f * k;
        if (sea) {   // a few level lines, closer together towards the horizon by themselves
            const float row = at.y + bend * 3.0f, c = abs(frac(row / (7.0f * k)) - 0.5f) * 7.0f * k;
            ink = max(ink, saturate(1.1f - c) * step(0.52f, noise(float3(at.x / (60.0f * k), floor(row / (7.0f * k)) * 3.7f, 2.0f))) * saturate((0.75f - tone) * 3.0f));
        } else {
            // As in the game's concept art: most of the paper stays white. Short strokes only in real shade, a second set
            // across them in the deep of it, undersides and holes solid; open ground gets a few dots.
            const float shade = tone + (noise(float3(at / (24.0f * k), 31.0f)) - 0.5f) * 0.22f;
            // The first set runs down the slope and round the domes: lines of equal sideways position, the direction in steps
            // of 45 degrees so a rough surface does not scramble it.
            const float ang = round(atan2(n.y, n.x) / 0.7853982f) * 0.7853982f;
            const float3 across = float3(-sin(ang), cos(ang), 0.0f);
            const float fa = length(float2(dot(dx, across), dot(dy, across))) / (1.5f * k);
            ink = max(ink, strokes(dot(p0, across) + bend * fa, fa, sp, saturate((0.40f - shade) * 2.4f * dash)));
            ink = max(ink, strokes(dot(p0, a3) + bend * fw.z, fw.z, sp, saturate((0.17f - shade) * 4.0f * dash)));
            ink = max(ink, smoothstep(0.11f, 0.05f, shade));
            const float2 cell = floor(at / (13.0f * k));
            const float2 dot0 = (cell + 0.5f + 0.7f * (float2(hash(float3(cell, 1.3f)), hash(float3(cell, 4.9f))) - 0.5f)) * 13.0f * k;
            const float some = step(0.86f, hash(float3(cell, 8.1f))) * step(0.5f, noise(float3(at / (120.0f * k), 6.0f)));
            ink = max(ink, some * saturate(1.3f * k - length(at - dot0) + 0.5f) * smoothstep(0.6f, 0.85f, n.z) * (1.0f - haze));
        }
        ink *= 1.0f - 0.45f * haze;
        edge *= 1.0f - 0.5f * haze;
        // Creases, and what is drawn on the thing itself (windows, planks, cracks).
        const float3 nr = normalize(cross(r - p0, dn - p0) + 1e-9f), nl = normalize(cross(l - p0, u - p0) + 1e-9f);
        edge = max(edge, saturate((0.80f - abs(dot(nr, nl))) * 2.5f) * 0.8f * (1.0f - haze));
        edge = max(edge, saturate((0.62f - drawn) * 7.0f) * 0.8f * (1.0f - 0.8f * haze));
    } else {
        ink = saturate((0.90f - drawn) * 3.0f) * 0.25f;   // clouds and the moons: a hint
    }
    const float pen = saturate(max(edge, ink)) * vInk.w * (0.78f + 0.22f * noise(float3(at / (3.0f * k), 2.0f)));
    // The drawing trails off into the paper towards the borders.
    const float2 mid = abs(i.uv - float2(0.5f, 0.52f)) * 2.0f;
    const float trail = smoothstep(1.16f, 0.80f, pow(pow(mid.x, 3.0f) + pow(mid.y, 3.0f), 0.3333f) + (fbm(float3(at / (190.0f * k), 4.0f)) - 0.5f) * 0.7f);   // (the same page for every view)
    // Olive under a light hand, nearly black under a heavy one.
    // Behind the menu's own words (middle, lower half) the sheet stays dark and the pen light, so they read.
    const float2 word = (i.uv - float2(0.5f, 0.78f)) / float2(0.13f, 0.27f);
    const float quiet = smoothstep(1.3f, 0.5f, length(word)) * (2.0f - vNow.y);
    const float left = 1.0f - smoothstep(cloud - 0.10f, cloud + 0.10f, lerp(-0.12f, 1.12f, vF.w));
    const float held = pen * trail * (1.0f - 0.55f * quiet) * left;
    // Pale where it is drawn on, as the pages of the art book: the sheet shows its own colour towards the borders.
    const float grey = dot(paper, float3(0.3f, 0.59f, 0.11f));
    const float3 sheet = lerp(paper, saturate(lerp(grey.xxx, paper, 0.55f) * 0.75f + float3(0.42f, 0.38f, 0.28f)), 0.85f * trail * (1.0f - 0.6f * quiet));
    const float3 drawing = lerp(sheet, sheet * lerp(float3(0.36f, 0.42f, 0.14f), vInk.rgb, smoothstep(0.35f, 0.95f, held)), held);
    // The wash: thin colour that lets the paper and the pen through.
    const float3 thin = drawing * lerp(1.0f.xxx, saturate(col * 1.5f + 0.12f), 0.75f);
    return float4(lerp(lerp(drawing, thin, wash), col, full), 1.0f);
}

// ---- IMG --------------------------------------------------------------------------------------------------------------
Full ImgVS(uint id : SV_VertexID) {   // dRect = x, y, w, h in output fractions
    Full o;
    const float2 c = float2(id & 1, id >> 1);
    o.uv = c;
    const float2 p = dRect.xy + c * dRect.zw;
    o.clip = float4(p * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float4 ImgPS(Full i) : SV_Target { return gTex[dTex].Sample(gClamp, i.uv) * dColor; }
// The menu's vista over the loading screen's first pictures, going away (dColor.r = 0..1) in large noise, the dark a little before the bright.
float4 TurnPS(Full i) : SV_Target {
    const float3 c = gTex[dTex].Sample(gClamp, i.uv).rgb;
    const float n = saturate((fbm(float3(i.clip.xy / gOut.y * 4.0f, 23.0f)) - 0.25f) * 2.0f);
    const float when = 0.6f * lerp(n, saturate(dot(c, float3(0.3f, 0.59f, 0.11f)) * 1.4f), 0.35f);
    return float4(c, 1.0f - smoothstep(when, when + 0.4f, dColor.r));
}
