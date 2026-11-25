-- shieldprobe (DEV fixture): reproduce "the Shield spell's capsule is invisible in game, visible (but off)
-- in menu pause". MW does not restore the lingering VFX from a save on a cold boot, so the fixture casts
-- it: `delay` real s after load it forces third person, casts Shield on the player and on the nearest
-- NPC, then dumps every live VFX node (where it hangs, its shapes, their alpha/texture/controller state)
-- to MWSE.log, and screenshots Forge vs MW (F11) with and without the shield (see run()).
--
-- ⚠⚠ INERT UNLESS THE MARKER FILE EXISTS. Driving a session is the harness's business only: no
-- `ACTIVE` beside this file, no event registration, no timer.
local markerPath = "Data Files/MWSE/mods/mgexe/shieldprobe/ACTIVE"
local marker = io.open(markerPath, "r")
if not marker then return end
marker:close()

local cfg = { delay = 10, dumpAfter = 2 }

local function log(fmt, ...) mwse.log("[shieldprobe] " .. fmt, ...) end
mwse.log("[shieldprobe] ARMED - marker present; this session WILL be driven")

local function safe(fn, ...)
    local ok, v = pcall(fn, ...)
    if ok then return v end
    return nil
end

local function propOf(node, field, ptype)
    return safe(function() return node[field] end)
        or safe(function() return node:getProperty(ptype) end)
end

local function describeControllers(obj)
    local out, c, guard = {}, safe(function() return obj.controller end), 0
    while c and guard < 16 do
        guard = guard + 1
        table.insert(out, safe(function() return c.__type and c.__type.name end) or tostring(c))
        c = safe(function() return c.nextController end)
    end
    return (#out > 0) and table.concat(out, ",") or nil
end

local function dumpNode(node, depth)
    if not node or depth > 14 then return end
    local ind = string.rep("  ", depth)
    local name = safe(function() return node.name end) or "(unnamed)"
    local cls = safe(function() return node.__type and node.__type.name end) or "?"
    local culled = safe(function() return node.appCulled end)
    local ctrl = describeControllers(node)
    local isLeaf = safe(function() return node.data ~= nil end) and safe(function() return node.children == nil end)
    if isLeaf then
        local a = propOf(node, "alphaProperty", ni.propertyType.alpha)
        local m = propOf(node, "materialProperty", ni.propertyType.material)
        local t = propOf(node, "texturingProperty", ni.propertyType.texturing)
        local z = propOf(node, "zBufferProperty", ni.propertyType.zBuffer)
        local st = propOf(node, "stencilProperty", ni.propertyType.stencil)
        local skin = safe(function() return node.skinInstance end)
        local maps = {}
        for _, s in ipairs({ "baseMap", "darkMap", "detailMap", "glowMap", "bumpMap", "decal0Map" }) do
            local mp = t and safe(function() return t[s] end)
            local fn = mp and safe(function() return mp.texture.fileName end)
            if fn then table.insert(maps, s .. "=" .. fn) end
        end
        log("%s%s [%s] culled=%s skin=%s verts=%s alphaFlags=%s matA=%s emis=%s zflags=%s stencil=%s ctrl=%s",
            ind, name, cls, tostring(culled), tostring(skin ~= nil),
            tostring(safe(function() return node.data.vertexCount end)),
            a and string.format("0x%X", safe(function() return a.propertyFlags end) or safe(function() return a.flags end) or -1) or "none",
            m and string.format("%.2f", safe(function() return m.alpha end) or -1) or "none",
            m and tostring(safe(function() return m.emissive end)) or "-",
            z and tostring(safe(function() return z.propertyFlags end) or safe(function() return z.flags end)) or "none",
            st and tostring(safe(function() return st.drawMode end)) or "none",
            tostring(ctrl))
        log("%s    maps: %s  texCtrl=%s matCtrl=%s alphaCtrl=%s", ind, table.concat(maps, " "),
            tostring(t and describeControllers(t)), tostring(m and describeControllers(m)), tostring(a and describeControllers(a)))
        return
    end
    log("%s%s [%s] culled=%s ctrl=%s", ind, name, cls, tostring(culled), tostring(ctrl))
    local kids = safe(function() return node.children end)
    if kids then
        for _, c in pairs(kids) do if c then dumpNode(c, depth + 1) end end
    end
end

local function parentChain(node)
    local out, p, guard = {}, node, 0
    while p and guard < 12 do
        guard = guard + 1
        table.insert(out, (safe(function() return p.name end) or "?"))
        p = safe(function() return p.parent end)
    end
    return table.concat(out, " <- ")
end

local function dumpVFX(tag)
    local vm = safe(function() return tes3.worldController.vfxManager end)
    if not vm then log("!! no vfxManager"); return end
    local n = 0
    for _, v in pairs(vm.data) do
        n = n + 1
        local tgt = safe(function() return v.target and v.target.id end)
        local eo = safe(function() return v.effectObject and v.effectObject.id end)
        local mesh = safe(function() return v.effectObject and v.effectObject.mesh end)
        log("[%s] vfx #%d target=%s effect=%s mesh=%s age=%.1f/%.1f", tag, n, tostring(tgt), tostring(eo),
            tostring(mesh), safe(function() return v.age end) or -1, safe(function() return v.maxAge end) or -1)
        local en = safe(function() return v.effectNode end)
        if en then
            log("[%s]   chain: %s", tag, parentChain(en))
            dumpNode(en, 1)
        end
    end
    log("[%s] %d vfx live", tag, n)
end

local function nearestNPC()
    local best, bd
    for ref in tes3.getPlayerCell():iterateReferences(tes3.objectType.npc) do
        if not ref.disabled and not ref.deleted and ref.mobile then
            local d = ref.position:distance(tes3.player.position)
            if not bd or d < bd then best, bd = ref, d end
        end
    end
    return best, bd
end

local function castShield(target)
    local ok, err = pcall(tes3.cast, { reference = target, target = target, spell = "shield", instant = true, alwaysSucceeds = true })
    if ok then return "tes3.cast" end
    log("tes3.cast failed (%s); applyMagicSource", tostring(err))
    local ok2, err2 = pcall(tes3.applyMagicSource, { reference = target, name = "shieldprobe",
        effects = { { id = tes3.effect.shield, min = 20, max = 20, duration = 600 } } })
    return ok2 and "applyMagicSource" or ("FAILED " .. tostring(err2))
end

-- MW-vs-Forge A/B: the client flips the composite (F11) when a one-shot `mge_seam_toggle` file
-- appears in the game folder (polled every 32 frames; a flip re-warms, hence the waits). Four
-- screenshots, no UI: Forge/MW x without/with the shield, so the shell's ADDED light can be
-- measured in both renderers (shot minus its no-shield twin). Files land in hdrdump\.
local function toggleSeam()
    local f = io.open("mge_seam_toggle", "w")
    if f then f:close() end
    log("seam toggle requested")
end

local function shot(name)
    local path = "hdrdump\\shieldab_" .. name .. ".png"
    local ok, err = pcall(mge.saveScreenshot, { path = path, captureWithUI = false })
    log("screenshot %s ok=%s %s", path, tostring(ok), tostring(err or ""))
end

local function at(t, fn) timer.start({ type = timer.real, duration = t, callback = fn }) end

local function run()
    if tes3.menuMode() then log("menu mode at cast time - skipping"); return end
    log("force3rdPerson -> %s", tostring(safe(tes3.force3rdPerson)))
    at(3,  function() shot("forge_off") end)
    at(4,  toggleSeam)
    at(8,  function() shot("mw_off") end)
    at(9,  toggleSeam)
    at(13, function()
        log("player cast: %s", castShield(tes3.player))
        local npc, d = nearestNPC()
        if npc then log("npc %s at %.0f: %s", npc.id, d, castShield(npc)) else log("no npc in cell") end
    end)
    at(13 + cfg.dumpAfter, function() dumpVFX("game") end)
    at(20, function() shot("forge_on") end)
    at(21, toggleSeam)
    at(25, function() shot("mw_on") end)
    at(26, toggleSeam)
    at(28, function() log("done sampling") end)
end

event.register("loaded", function()
    log("loaded - starting in %d s", cfg.delay)
    timer.start({ type = timer.real, duration = cfg.delay, callback = run })
end)
