-- MGE XE: MAP MARK PROBE (test fixture, NOT a gameplay mod). Reads the map elements of the map menu and the minimap once a
-- frame and logs when the set of marks changes, so late door squares can be timed against a crossing. Changes nothing.
-- INERT unless `ACTIVE` sits beside this file. tasks/forge-mw-loader.md.
local marker = io.open("Data Files/MWSE/mods/mgexe/mapmarkprobe/ACTIVE", "r")
if not marker then return end
marker:close()

local frame, last, dumped = 0, {}, {}
local function walk(e, depth, fn)
    fn(e, depth)
    for _, c in ipairs(e.children) do walk(c, depth + 1, fn) end
end
local function look(menuName, rootName)
    local menu = tes3ui.findMenu(menuName)
    local root = menu and (rootName and menu:findChild(rootName) or menu)
    if not root then return end
    local all, shown, byName = 0, 0, {}
    walk(root, 0, function(e)
        all = all + 1
        if e.visible then
            shown = shown + 1
            local n = tostring(e.name)
            byName[n] = (byName[n] or 0) + 1
        end
    end)
    local names = {}
    for n, c in pairs(byName) do if c > 1 then names[#names + 1] = n .. "=" .. c end end
    table.sort(names)
    local s = string.format("%d elements, %d visible | %s", all, shown, table.concat(names, " "))
    local key = menuName .. (rootName or "")
    if last[key] ~= s then
        last[key] = s
        mwse.log("[mapmark] f%d clock %.0f %s: %s", frame, os.clock() * 1000, key, s)
    end
    if not dumped[key] and frame > 120 then   -- the tree once, to know the marks by name
        dumped[key] = true
        local n = 0
        walk(root, 0, function(e, d)
            n = n + 1
            if n <= 150 then
                mwse.log("[mapmark-tree] %s%s vis=%s pos=%s,%s size=%sx%s img=%s", string.rep(" ", d), tostring(e.name),
                    tostring(e.visible), tostring(e.positionX), tostring(e.positionY), tostring(e.width), tostring(e.height),
                    tostring(e.contentPath))
            end
        end)
    end
end
-- The minimap's doors by offset from the player (32 units a pixel; the frame reaches 32 px): when each comes into range and
-- when it is shown. Keyed by its world place, so a rebuilt pane keeps the history.
local seen = {}
local function doors()
    local multi = tes3ui.findMenu("MenuMulti")
    local pane = multi and multi:findChild("MenuMap_pane")
    if not pane or tes3.player.cell.isInterior then return end
    local layout = pane.parent
    local p, now = tes3.player.position, os.clock() * 1000
    walk(pane, 0, function(e)
        if e.name ~= "MenuMap_active_door" then return end
        local dx, dy = layout.positionX + e.positionX + 1 - 32, layout.positionY + e.positionY - 1 + 32
        local far = math.max(math.abs(dx), math.abs(dy))
        local key = string.format("%d,%d", math.floor((p.x + dx * 32) / 128 + 0.5), math.floor((p.y + dy * 32) / 128 + 0.5))
        local d = seen[key]
        if not d then d = {} seen[key] = d end
        if far <= 32 and not d.inAt then
            d.inAt = now
            mwse.log("[mapdoor] f%d %s in range at %d px, %s", frame, key, far, e.visible and "SHOWN" or "hidden")
        end
        if e.visible and not d.shownAt then
            d.shownAt = now
            if d.inAt and d.inAt < now then mwse.log("[mapdoor] f%d %s shown %.0f ms after it came into range, at %d px", frame, key, now - d.inAt, far) end
        end
    end)
end
event.register("cellChanged", function(e) mwse.log("[mapmark] f%d clock %.0f cellChanged %s", frame, os.clock() * 1000, e.cell.editorName) end)
event.register("enterFrame", function()
    frame = frame + 1
    look("MenuMap")
    look("MenuMulti", "MenuMulti_map")
    doors()
end)
mwse.log("[mapmark] ARMED")
