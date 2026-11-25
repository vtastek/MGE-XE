-- nearrefs (DEV fixture): name what is near the player and how its shapes are coloured. Written for "dark blobs in the
-- ambient view" (mode 7 = material ambient or vertex colour x ambient light): every reference within cfg.radius, its
-- mesh, and per shape the material ambient/diffuse/emissive, whether it carries vertex colours and their mean, and
-- the alpha / vertex-colour property flags. Lines go to MWSE.log as [nearrefs].
--
-- INERT UNLESS THE MARKER FILE EXISTS: no `ACTIVE` beside this file, no event registration, no timer.
local marker = io.open("Data Files/MWSE/mods/mgexe/nearrefs/ACTIVE", "r")
if not marker then return end
marker:close()

local cfg = { delay = 15, radius = 400 }

local function log(fmt, ...) mwse.log("[nearrefs] " .. fmt, ...) end
local function safe(fn) local ok, v = pcall(fn); if ok then return v end; return nil end
local function col(c) return c and string.format("(%.2f,%.2f,%.2f)", c.r, c.g, c.b) or "-" end

local function vcolMean(data)
    local cs = safe(function() return data.colors end)
    if not cs or #cs == 0 then return "none" end
    local r, g, b, n = 0, 0, 0, 0
    for i = 1, #cs do local c = cs[i]; r, g, b, n = r + c.r, g + c.g, b + c.b, n + 1 end
    return string.format("n=%d mean(%.3f,%.3f,%.3f)", n, r / n, g / n, b / n)
end

local function dumpNode(node, depth)
    if not node or depth > 12 then return end
    local ind = string.rep("  ", depth)
    local name = safe(function() return node.name end) or "(unnamed)"
    local cls = safe(function() return node.__type and node.__type.name end) or "?"
    if safe(function() return node.data ~= nil end) and safe(function() return node.children == nil end) then
        local m = safe(function() return node:getProperty(ni.propertyType.material) end)
        local a = safe(function() return node:getProperty(ni.propertyType.alpha) end)
        local vc = safe(function() return node:getProperty(ni.propertyType.vertexColor) end)
        local t = safe(function() return node:getProperty(ni.propertyType.texturing) end)
        local base = t and safe(function() return t.maps[1].texture.fileName end)
        log("%s%s [%s] culled=%s amb=%s dif=%s emis=%s a=%s vcol=%s alphaFlags=%s vcProp=%s/%s base=%s", ind, name, cls,
            tostring(safe(function() return node.appCulled end)),
            col(m and safe(function() return m.ambient end)), col(m and safe(function() return m.diffuse end)),
            col(m and safe(function() return m.emissive end)), tostring(m and safe(function() return m.alpha end)),
            vcolMean(node.data), a and string.format("0x%X", safe(function() return a.propertyFlags end) or -1) or "none",
            tostring(vc and safe(function() return vc.source end)), tostring(vc and safe(function() return vc.lighting end)),
            tostring(base))
        return
    end
    log("%s%s [%s]", ind, name, cls)
    local kids = safe(function() return node.children end)
    if kids then for _, c in pairs(kids) do if c then dumpNode(c, depth + 1) end end end
end

local function run()
    local p = tes3.player.position
    log("player at (%.0f,%.0f,%.0f) cell %s", p.x, p.y, p.z, tostring(tes3.getPlayerCell().id))
    local n = 0
    for ref in tes3.getPlayerCell():iterateReferences() do
        local d = ref.position:distance(p)
        if d <= cfg.radius and not ref.disabled and not ref.deleted and ref ~= tes3.player then
            n = n + 1
            log("REF %s type=%s mesh=%s d=%.0f pos=(%.0f,%.0f,%.0f)", ref.id, tostring(ref.object.objectType),
                tostring(safe(function() return ref.object.mesh end)), d, ref.position.x, ref.position.y, ref.position.z)
            dumpNode(ref.sceneNode, 1)
        end
    end
    log("%d refs within %d", n, cfg.radius)
end

event.register("loaded", function()
    log("loaded - dumping in %d s", cfg.delay)
    timer.start({ type = timer.real, duration = cfg.delay, callback = run })
end)
