-- MGE XE - ANIMRATE (test probe, NOT a gameplay mod). Does MW itself update a distant walking actor's skeleton every
-- frame? flickertorch (2026-12-20): the host saw a walking torch-bearer's body and torch step only every OTHER frame while
-- the light moved every frame. This logs, per rendered frame for 90 frames (after a warm-up), the farthest moving NPC that
-- holds a light: its reference position, scene-node root, a bone ("Bip01 Pelvis") and the reference's light node, each as
-- world translation plus the step since last frame.
--
-- INERT UNLESS `ACTIVE` SITS BESIDE THIS FILE. Arm before the run, delete the marker right after.

local kDir = "Data Files\\MWSE\\mods\\mgexe\\animrate\\"
local f = io.open(kDir .. "ACTIVE", "r")
if not f then return end
f:close()

mwse.log("[animrate] ARMED")

local kWarm = 15   -- s after load
local t0, left = nil, 60
local near, far = nil, nil
local prev = {}

local function step(key, p)
    local q = prev[key]
    prev[key] = p:copy()
    if not q then return -1 end
    return q:distance(p)
end

local function pick()
    local lo, loD, hi, hiD = nil, 1e9, nil, -1
    local pp = tes3.getCameraPosition()
    for _, cell in ipairs(tes3.getActiveCells()) do
        for ref in cell:iterateReferences(tes3.objectType.npc) do
            local m = ref.mobile
            if m and (m.isMovingForward or m.isWalking or m.isRunning) then
                local d = ref.position:distance(pp)
                if d < loD then lo, loD = ref, d end
                if d > hiD then hi, hiD = ref, d end
            end
        end
    end
    return lo, loD, hi, hiD
end

local nSim = 0
event.register(tes3.event.simulate, function() nSim = nSim + 1 end)

event.register(tes3.event.enterFrame, function()
    if not tes3.player then return end
    if not t0 then t0 = os.clock() return end
    if os.clock() - t0 < kWarm or left <= 0 then return end
    if not near then
        local pm = tes3.worldController.mobManager.processManager
        local f2 = io.open(kDir .. "AIDIST", "r")
        if f2 then
            local v = tonumber(f2:read("*l")) ; f2:close()
            if v then mwse.log("[animrate] aiDistance %.0f -> %.0f (AIDIST marker)", pm.aiDistance, v); pm.aiDistance = v end
        end
        local a, ad, b, bd = pick()
        if not a then return end
        near, far = a, b
        mwse.log("[animrate] near %s dist %.0f | far %s dist %.0f | aiDistance %.0f", a.id, ad, b.id, bd,
                 tes3.mobilePlayer and tes3.worldController.mobManager.processManager.aiDistance or -1)
    end
    local bn = near.sceneNode and near.sceneNode:getObjectByName("Bip01 Pelvis")
    local bf = far.sceneNode and far.sceneNode:getObjectByName("Bip01 Pelvis")
    mwse.log("[animrate] f=%d dt=%.4f sims=%d | near ref s=%.2f pelvis s=%.2f | far ref s=%.2f pelvis s=%.2f",
             60 - left, tes3.worldController.deltaTime, nSim,
             step("nr", near.position), bn and step("nb", bn.worldTransform.translation) or -1,
             step("fr", far.position), bf and step("fb", bf.worldTransform.translation) or -1)
    left = left - 1
end)
