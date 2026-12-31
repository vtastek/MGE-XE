-- MGE XES: the minimap's door squares are shown before they come into its range.
-- Morrowind makes the squares of all nine loaded cells hidden, and uncovers one only when new fog of war is cleared near it,
-- or when the whole map is rebuilt; many stay hidden in the minimap while the player walks past them. The minimap reaches
-- 32 pixels (1024 units) around the player, so every square within that and a margin is made visible, in the map menu too.
local RANGE = 32 + 12
local frame = 0

local function doors(menuName)
    local menu = tes3ui.findMenu(menuName)
    local pane = menu and menu:findChild("MenuMap_pane")
    if not pane then return end
    local list = {}
    for _, e in ipairs(pane.children) do
        if e.name == "MenuMap_active_door" then list[#list + 1] = e end
    end
    return list, pane, menu
end

event.register("simulate", function()
    frame = frame + 1
    if frame % 4 ~= 0 then return end
    local mini, pane, multi = doors("MenuMulti")
    if not mini or #mini == 0 then return end
    local layout, half = pane.parent, pane.parent.parent.width / 2
    local map, mapPane, mapMenu
    local changed, mapChanged = false, false
    for i, e in ipairs(mini) do
        if not e.visible
            and math.abs(layout.positionX + e.positionX - half) <= RANGE
            and math.abs(layout.positionY + e.positionY + half) <= RANGE then
            e.visible = true
            changed = true
            if not mapPane then map, mapPane, mapMenu = doors("MenuMap") end
            -- The two panes list the same doors in the same order; the scale check guards against a mod that changes one.
            local twin = map and #map == #mini and map[i]
            if twin and not twin.visible then
                local k = mapPane.width / pane.width
                if math.abs(twin.positionX - k * e.positionX) <= 8 and math.abs(twin.positionY - k * e.positionY) <= 8 then
                    twin.visible = true
                    mapChanged = true
                end
            end
        end
    end
    if changed then multi:updateLayout() end
    if mapChanged and mapMenu.visible then mapMenu:updateLayout() end
end)
