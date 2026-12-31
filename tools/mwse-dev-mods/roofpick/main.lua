-- roofpick (DEV fixture): names the reference under picture pixels (2560x1600 coordinates) and prints each shape's alpha property.
-- Inert without the marker file ACTIVE beside it. Lines go to MWSE.log as [roofpick].
local marker = io.open("Data Files/MWSE/mods/mgexe/roofpick/ACTIVE", "r")
if not marker then return end
marker:close()
local pts = { { 680, 280 }, { 650, 330 }, { 500, 150 }, { 380, 430 }, { 580, 440 }, { 830, 40 }, { 380, 180 } }
local function safe(fn) local ok, v = pcall(fn); if ok then return v end end
local function log(...) mwse.log("[roofpick] " .. string.format(...)) end
local seen = {}
local function dump(node)
    if not node then return end
    if safe(function() return node.data ~= nil end) and safe(function() return node.children == nil end) then
        local a = safe(function() return node:getProperty(ni.propertyType.alpha) end)
        local t = safe(function() return node:getProperty(ni.propertyType.texturing) end)
        log("   shape '%s' alpha=%s ref=%s tex=%s verts=%s", tostring(node.name), a and string.format("0x%X", a.propertyFlags) or "none",
            a and tostring(a.alphaTestRef) or "-", tostring(t and safe(function() return t.maps[1].texture.fileName end)), tostring(safe(function() return node.data.vertexCount end)))
        return
    end
    for _, c in pairs(safe(function() return node.children end) or {}) do if c then dump(c) end end
end
event.register("loaded", function()
    timer.start({ type = timer.real, duration = 8, callback = function()
        local w, h = tes3ui.getViewportSize()
        local cam = tes3.worldController.worldCamera.cameraData.camera
        for _, p in ipairs(pts) do
            local o, d = cam:windowPointToRay({ (p[1] / 2560 - 0.5) * w, (0.5 - p[2] / 1600) * h })
            local hit = tes3.rayTest({ position = o, direction = d, root = { tes3.game.worldObjectRoot }, useModelBounds = false, ignore = { tes3.player } })
            local r = hit and hit.reference
            if r then
                log("%d,%d -> %s mesh=%s from=%s cell=%s pos=(%.0f,%.0f,%.0f) d=%.0f", p[1], p[2], r.id, tostring(r.object.mesh), tostring(r.sourceMod), r.cell.id, r.position.x, r.position.y, r.position.z, hit.distance)
                log("   object from %s", tostring(r.object.sourceMod))
                if not seen[r.object.mesh] then seen[r.object.mesh] = true; dump(r.sceneNode) end
            else log("%d,%d -> %s", p[1], p[2], hit and "no reference" or "nothing") end
        end
        log("done")
    end })
end)
