-- AmbInspect (dev aid, knob ambFromDiffuse): walk the meshes whose material ambient is far below their diffuse.
--
-- WHY: MW-authored materials with ambient 0 / 0.1 against diffuse 1 took that fraction of the ambient and the probe GI
-- (black cleats under a beam, 2026-11-25). The host now lifts the ambient to max(ambient, diffuse) on non-glowing
-- materials (panel: "Ambient from diffuse"). This puts each affected object in front of you so the lift can be judged
-- object by object, flipping the slider 0 <-> 1.
--
-- WHAT: [ (Turkish Q: the Ğ key) spawns the NEXT object from list.txt on the floor in front of you, TWICE
-- (Shift+[ = previous); the previous pair is deleted. LEFT = as authored. RIGHT = its shapes carry a cloned
-- material with ambient = max(ambient, diffuse), the lift written into the data. So with the slider at 0 the pair is
-- old MW vs fixed; at 1 both must match (the shader's lift == the data fix). The message names the position, the
-- amb/dif ratio of the mesh's worst material, the object id, the mesh and its plugin. list.txt (beside this file) is the NIF scan's output, worst ratio first: `ratio mesh` per line,
-- non-emissive materials only, actors left out (skinned parts never read the material ambient).
--
-- Stand somewhere dim: the point is the ambient term, so a spot no lamp reaches shows it best (or F12 mode 7).

local kKey      = tes3.scanCode.openSquareBracket   -- [ ; GoboInspect owns ]
local kDistance = 110.0   -- units in front of the player
local kList     = "Data Files\\MWSE\\mods\\mgexe\\ambinspect\\list.txt"

local vanilla = { ["morrowind.esm"] = true, ["tribunal.esm"] = true, ["bloodmoon.esm"] = true }
-- Object types that place a mesh as a plain reference (actors are skinned: never affected).
local kTypes = {
    tes3.objectType.static, tes3.objectType.activator, tes3.objectType.container, tes3.objectType.door,
    tes3.objectType.miscItem, tes3.objectType.weapon, tes3.objectType.armor, tes3.objectType.clothing,
    tes3.objectType.apparatus, tes3.objectType.book, tes3.objectType.ingredient, tes3.objectType.lockpick,
    tes3.objectType.probe, tes3.objectType.repairItem, tes3.objectType.alchemy, tes3.objectType.light,
}

local entries = nil   -- { obj=, ratio=, mesh= }
local cursor  = 0
local spawned = {}    -- the pair: [1] authored (left), [2] lifted (right)

local function build()
    local want, order = {}, {}
    local f = io.open(kList, "r")
    if f then
        for line in f:lines() do
            local r, mesh = line:match("^([%d%.]+)%s+(.+)$")
            if mesh then
                mesh = mesh:lower():gsub("%s+$", "")
                want[mesh] = tonumber(r)
                table.insert(order, mesh)
            end
        end
        f:close()
    end
    local objByMesh = {}
    for _, t in ipairs(kTypes) do
        for obj in tes3.iterateObjects(t) do
            local m = obj.mesh
            if m and m ~= "" then
                m = m:lower():gsub("/", "\\")
                if want[m] and not objByMesh[m] then objByMesh[m] = obj end
            end
        end
    end
    entries = {}
    local missing = 0
    for _, mesh in ipairs(order) do
        local obj = objByMesh[mesh]
        if obj then table.insert(entries, { obj = obj, ratio = want[mesh], mesh = mesh })
        else missing = missing + 1 end
    end
    mwse.log("[AmbInspect] %d meshes in list, %d placeable (%d have no object in the load order)",
             #order, #entries, missing)
end

local function show(e)
    local src = e.obj.sourceMod or "?"
    local msg = string.format("[%d/%d] amb/dif %.2f   LEFT authored | RIGHT lifted\n%s\n%s\n%s (%s)", cursor, #entries, e.ratio, e.obj.id, e.mesh,
                              src, vanilla[src:lower()] and "vanilla" or "mod")
    tes3.messageBox(msg)
    mwse.log("[AmbInspect] %s", (msg:gsub("\n", " | ")))
end

-- The RIGHT copy's fix, in the data: every shape's material swapped for a clone with ambient = max(ambient, diffuse)
-- per channel (the shader's lift; the decode is monotonic, so max before or after it is the same). Glowing materials
-- are left alone, as the shader leaves them. Returns how many materials were lifted.
local function liftMaterials(node)
    local n = 0
    local function walk(o)
        if not o then return end
        local m = o.getProperty and o:getProperty(ni.propertyType.material)
        if m and o.data then
            local e = m.emissive
            if math.max(e.r, e.g, e.b) <= 0.05 then
                local c = m:clone()
                local a, d = c.ambient, c.diffuse
                c.ambient = niColor.new(math.max(a.r, d.r), math.max(a.g, d.g), math.max(a.b, d.b))
                o:detachProperty(ni.propertyType.material)
                o:attachProperty(c)
                o:updateProperties()
                n = n + 1
            end
        end
        if o.children then for _, k in pairs(o.children) do walk(k) end end
    end
    walk(node)
    return n
end

local function clearPair()
    for _, r in ipairs(spawned) do pcall(function() r:delete() end) end
    spawned = {}
end

local function spawn(step)
    if not entries then build() end
    if #entries == 0 then tes3.messageBox("[AmbInspect] nothing to show (list.txt missing?)"); return end
    cursor = ((cursor - 1 + step) % #entries) + 1
    clearPair()
    local e = entries[cursor]
    local p = tes3.player
    local yaw = p.orientation.z
    local fwd  = tes3vector3.new(math.sin(yaw), math.cos(yaw), 0)
    local side = tes3vector3.new(math.cos(yaw), -math.sin(yaw), 0)   -- the viewer's right
    local mk = function(pos)
        return tes3.createReference({ object = e.obj, position = pos,
                                      orientation = tes3vector3.new(0, 0, yaw + math.pi), cell = p.cell })
    end
    local left = mk(p.position + fwd * kDistance)
    -- Side by side with a clear gap: half the pair's spacing is the object's bound radius (+ a margin).
    local r = math.max(16.0, (left.sceneNode and left.sceneNode.worldBoundRadius) or 24.0)
    local half = r * 1.15 + 8.0
    left.position = p.position + fwd * (kDistance + r) - side * half
    local right = mk(p.position + fwd * (kDistance + r) + side * half)
    spawned = { left, right }
    local lifted = right.sceneNode and liftMaterials(right.sceneNode) or 0
    show(e)
    mwse.log("[AmbInspect] pair: left authored, right %d material(s) lifted, spacing %.0f", lifted, 2 * half)
end

event.register(tes3.event.initialized, function()
    event.register(tes3.event.keyDown, function(ev)
        if tes3.menuMode() then return end
        spawn(ev.isShiftDown and -1 or 1)
    end, { filter = kKey })
    event.register(tes3.event.loaded, function()
        spawned = {}   -- a reload took the old pair with the save
        -- AUTO (unattended check, harness only): an `AUTO` file beside this one holding a mesh substring. 15 s after
        -- load the matching entry spawns as a pair and 4 s later a no-UI screenshot lands in hdrdump\ambinspect_auto.png.
        local f = io.open("Data Files\\MWSE\\mods\\mgexe\\ambinspect\\AUTO", "r")
        if not f then return end
        local want = (f:read("*l") or ""):lower():gsub("%s+$", "")
        f:close()
        timer.start({ type = timer.real, duration = 15, callback = function()
            if not entries then build() end
            for i, e in ipairs(entries) do
                if e.mesh:find(want, 1, true) then cursor = i - 1; spawn(1); break end
            end
            timer.start({ type = timer.real, duration = 4, callback = function()
                local ok, err = pcall(mge.saveScreenshot, { path = "hdrdump\\ambinspect_auto.png", captureWithUI = false })
                mwse.log("[AmbInspect] AUTO shot ok=%s %s", tostring(ok), tostring(err or ""))
            end })
        end })
    end)
    mwse.log("[AmbInspect] ready: [ (Turkish Q: Ğ) = next low-ambient object as a pair (left authored, right lifted), Shift+[ = previous")
end)
