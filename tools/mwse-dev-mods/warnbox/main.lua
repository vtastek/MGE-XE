-- MGE XE - WARN BOX (test fixture, NOT a gameplay mod). Makes Morrowind raise its OWN warning box (a mesh whose
-- texture is missing) on its main thread. 12-14 takeover report: a Yes/No/Cancel warning at a cell load could not
-- be seen and the picture froze; a dialog from another process over the same window could be seen. The user: these
-- boxes come both in-game styled and Windows styled, so the fixture raises one in two states:
--   Ctrl+Shift+W  in play (the mesh loads right away)
--   Ctrl+Shift+L  DURING A LOAD: through the first load door, and the mesh loads from cellActivated, inside MW's
--                 cell-load sequence, as the original did.
-- The mesh is the one that raised it then (WFR Khajiit vampire head; textures\wfr\bv\WFR_khaj_m_vamp_white_g.dds is
-- not installed). A mesh loads once per session, so each entry of the list fires once.
--
-- ⚠ INERT UNLESS `ACTIVE` SITS BESIDE THIS FILE.
local marker = io.open("Data Files/MWSE/mods/mgexe/warnbox/ACTIVE", "r")
if not marker then return end
marker:close()

local meshes = { "b\\B_V_Khajiit_F_Head_01.nif", "b\\B_V_Khajiit_M_Head_01.nif" }
local nextIx = 1
local loadPending = false

mwse.log("[warnbox] ARMED - Ctrl+Shift+W = warning in play, Ctrl+Shift+L = warning during a door load")

local function raise(when)
    local m = meshes[nextIx]
    if not m then mwse.log("[warnbox] no meshes left this session"); return end
    nextIx = nextIx + 1
    mwse.log("[warnbox] %s: loading %s", when, m)
    local ok, err = pcall(tes3.loadMesh, m)
    mwse.log("[warnbox] %s: load returned (%s)", when, ok and "ok" or tostring(err))
end

event.register("cellActivated", function()
    if not loadPending then return end
    loadPending = false
    raise("during load")
end)

event.register("keyDown", function(e)
    if not (e.isControlDown and e.isShiftDown) then return end
    if e.keyCode == tes3.scanCode.w then
        raise("in play")
    elseif e.keyCode == tes3.scanCode.l then
        local cell = tes3.getPlayerCell()
        if not cell then return end
        for ref in cell:iterateReferences(tes3.objectType.door) do
            local d = ref.destination
            if d and d.cell and d.marker then
                loadPending = true
                mwse.log("[warnbox] door load -> %s", d.cell.editorName or d.cell.id)
                tes3.positionCell({ reference = tes3.player, cell = d.cell,
                                    position = d.marker.position, orientation = d.marker.orientation })
                return
            end
        end
        mwse.log("[warnbox] no load door in this cell")
    end
end)
