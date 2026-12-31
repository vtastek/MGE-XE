-- FP Body Pose (MGE XES companion: tasks/forge-first-person.md FP2)
--
-- WHY: in true 1st person MW stops animating the player's 3rd-person body altogether. Its
-- AnimationData clocks stay at 0 and its bones never move (MGE_FP2_PROBE, 2026-10-19). MGE draws
-- that body into the player's SHADOW and REFLECTIONS in 1st person, but only while it is live; a
-- frozen body would be a statue. This mod gives it a pose: every frame in 1st person it plays the
-- ARMS' current animation on the body. The arms are only read, never written, so the 1st-person
-- view is exactly MW's.
--
-- HOW, per layer (lower body, upper body, left arm: AnimationData's three):
--   1. The group each 1st-person layer is playing (currentAnimGroups) and its clock (timings).
--   2. The same group in the body's AnimationData. The 1st- and 3rd-person .kf files put a group
--      at different times (idle ~206 s vs ~0-2 s), so the clock is mapped PIECEWISE through each
--      group's own action key times (start, loop start, loop stop, stop, ...).
--   3. The body is posed at each layer's mapped time (whole-body evaluations: the bones answer only
--      the root's controller) and the upper body's subtree is kept from its own. A held light's arm
--      is MW's own 3rd-person pose, recorded there and saved per race/sex (see recordArm).
--   4. Root motion: walking keys move the movement root ("Bip01") forward through the cycle. MW
--      takes that out as the actor's movement; here its horizontal position is put back, or the
--      body would slide ahead and snap back every stride.
--
-- CONFIG (Data Files/MWSE/config/MGE XES Body Pose.json): enabled (default true), verbose (logs one
-- line every 2 s while posing).

local defaults = { enabled = true, verbose = false }
local config = mwse.loadConfig("MGE XES Body Pose", defaults)

local kUpperBone = "Bip01 Spine1"
local kLeftArmBone = "Bip01 L Clavicle"
local kHeadBone = "Bip01 Head"

-- The time inside `to`'s group that matches `t` inside `from`'s: piecewise-linear through the
-- action key times both groups share. nil when either group is missing or has no keys.
local function mapTime(from, to, t)
    if not from or not to then return nil end
    local a, b = from.actionTimings, to.actionTimings
    local n = math.min(from.actionCount or 0, to.actionCount or 0)
    if n < 2 or not a or not b then return nil end
    if t <= a[1] then return b[1] end
    for k = 1, n - 1 do
        local a0, a1 = a[k], a[k + 1]
        if t <= a1 then
            local span = a1 - a0
            local f = span > 0 and (t - a0) / span or 0
            return b[k] + f * (b[k + 1] - b[k])
        end
    end
    return b[n]
end

-- The body's time for 1st-person layer `i` (1-based), or nil if the body has no such group.
local function layerTime(armsAnim, bodyAnim, i)
    local group = armsAnim.currentAnimGroups[i]
    if group == nil or group == 255 then return nil end
    local from = armsAnim.animationGroups[group + 1]
    local to = bodyAnim.animationGroups[group + 1]
    return mapTime(from, to, armsAnim.timings[i])
end

local lastLog = 0
-- The skeleton node step 5 slid sideways, until 3rd person takes the body back. MW keeps that node's own x,y at exactly 0 (measured
-- 2026-12-29 standing, running, sneaking), so the slide is always set from 0. It used to be added and taken back: MW zeroes the node
-- itself when something is equipped, the slide was then taken back twice, and the eye point learned below hid the error by standing the
-- body right under the camera until the next view switch (user 2026-12-29).
local slidRoot = nil
-- Where the eyes sit in the head bone's frame (step 5), learned while standing still on land.
local eyeLocal = nil

-- The node the skeleton hangs under. NOT AnimationData.movementRootNode ("MRT"): that one is an empty marker beside it, which MW reads
-- the player's steps from. Until 2026-12-29 the shift went there: it moved nothing you could see, and MW walked it (see below).
local function skeleton(body)
    return body and body:getObjectByName("Bip01")
end

local function centre(root)
    root.translation = tes3vector3.new(0, 0, root.translation.z)
end

-- The group the body's legs should play. The 1st-person arms know no crouching and no swimming idle: they report plain idle, and the
-- body stood up straight in both (user 2026-12-29: "straight first, then the swimming pose"). MW's 3rd person plays these instead.
local ag = tes3.animationGroup
local function legsGroup(mobile, armsGroup)
    local moving = mobile.isMovingForward or mobile.isMovingBack or mobile.isMovingLeft or mobile.isMovingRight
    -- MW's landing drops the body 30 units onto its knees; the camera and the arms know nothing of it (user 2026-12-29: "no bounce is a
    -- better choice"). On the ground again: on to standing or walking. The groups per weapon: 15 in a row, the jump last.
    if armsGroup and armsGroup >= ag.walkForward and (armsGroup - ag.walkForward) % 15 == 14
        and not mobile.isJumping and not mobile.isFalling then
        local first = armsGroup - 14 + (mobile.isSneaking and 10 or mobile.isRunning and 6 or 0)   -- then: back, left, right
        armsGroup = moving and first + (mobile.isMovingForward and 0 or mobile.isMovingBack and 1 or mobile.isMovingLeft and 2 or 3) or ag.idle
    end
    if mobile.isSwimming then
        if armsGroup and armsGroup >= ag.swimWalkForward and armsGroup <= ag.swimTurnRight then return armsGroup end
        if not moving then return ag.idleSwim end
        local first = mobile.isRunning and ag.swimRunForward or ag.swimWalkForward   -- then: back, left, right
        return first + (mobile.isMovingForward and 0 or mobile.isMovingBack and 1 or mobile.isMovingLeft and 2 or 3)
    end
    if mobile.isSneaking and not moving and not mobile.isJumping and not mobile.isFalling then return ag.idleSneak end
    return armsGroup
end

-- A clock for a group the arms are not playing: from its start, round and round its loop.
local ownGroup, ownTime, ownLast = nil, 0, 0
local function ownClock(mobile, bodyAnim, group)
    local g = bodyAnim.animationGroups[group + 1]
    local n = g and g.actionCount or 0
    if n < 2 or not g.actionTimings then return nil end
    local keys, now = g.actionTimings, os.clock()
    if ownGroup ~= group then ownGroup, ownTime, ownLast = group, keys[1], now end
    local speed = group ~= ag.idle and group ~= ag.idleSwim and group ~= ag.idleSneak and mobile.animationController.speedMultiplier or 1
    ownTime = ownTime + math.clamp(now - ownLast, 0, 0.1) * (speed > 0 and speed or 1)
    ownLast = now
    local from, to = keys[1], keys[n]
    if n >= 4 and keys[n - 1] - keys[2] > 0.01 then from, to = keys[2], keys[n - 1] end   -- start, loop start, loop stop, stop
    if to - from < 0.01 then return from end
    if ownTime > to then ownTime = from + (ownTime - from) % (to - from) end
    return ownTime
end

-- The local transforms of a subtree (every node under `name`, inclusive) after posing the whole body at time t.
local function poseSubtree(body, name, t)
    local top = body:getObjectByName(name)
    if not top then return nil end
    body:update({ controllers = true, time = t })
    local out = {}
    local function walk(n)
        out[#out + 1] = { n, n.rotation:copy(), n.translation:copy(), n.scale }
        if n:isInstanceOfType(ni.type.NiNode) then
            for i = 1, #n.children do
                local c = n.children[i]
                if c then walk(c) end
            end
        end
    end
    walk(top)
    return out
end

local function restorePose(pose)
    if not pose then return end
    for _, e in ipairs(pose) do
        e[1].rotation, e[1].translation, e[1].scale = e[2], e[3], e[4]
    end
end

-- MW's OWN left-arm pose for a held light, recorded in 3rd person. Posing the body at the torch group's times does not
-- reproduce it: the arm a given time yields depends on state MW's root animation controller carries, so it came out
-- different after every view switch (user 2026-12-07: "every switch, a different shadow"), and the clocks alone either
-- replayed the raise or followed the idle loop (the carried candle's shadow swinging). In 3rd person MW holds that arm
-- still (measured), so its pose is recorded there, bone by bone by name, once the group has played 0.3 s (past the
-- raise), and put back in 1st person while the torch group stays on the arm.
-- SKELETON BONES ONLY ("Bip01 ..." and "... Bone", e.g. Shield Bone, which carries the light). The subtree also holds
-- the held item's own nodes, and those must not be recorded: their names repeat inside one mesh (the candelabra has
-- two "ShadowBox" nodes at z 8.79 and z 0.03, three "CandleFlame"s), and getObjectByName returns the FIRST match, so
-- every duplicate was written onto one node and the last won. The holder dropped 8.8 u off its sticks in 1st person
-- (user 2026-12-07: "holes in FP, as if sticks are higher than the holder") and the flames were frozen in place. An
-- attached item follows its bone; its own nodes keep their own transforms and controllers.
local function isBone(name)
    return name ~= nil and (name:sub(1, 6) == "Bip01 " or name:sub(-5) == " Bone")
end
local mwArm = nil          -- { {name, rotation, translation, scale}, ... }
local torch3PSince = nil
local function recordArm(body)
    local top = body:getObjectByName(kLeftArmBone)
    if not top then return end
    local out = {}
    local function walk(n)
        if isBone(n.name) then
            out[#out + 1] = { n.name, n.rotation:copy(), n.translation:copy(), n.scale }
        end
        if n:isInstanceOfType(ni.type.NiNode) then
            for i = 1, #n.children do
                local c = n.children[i]
                if c then walk(c) end
            end
        end
    end
    walk(top)
    mwArm = out
end
local function applyArm(body)
    for _, e in ipairs(mwArm) do
        local n = isBone(e[1]) and body:getObjectByName(e[1])   -- the filter also cleans a pose saved before it
        if n then n.rotation, n.translation, n.scale = e[2], e[3], e[4] end
    end
end

-- The recorded arm persists in Data Files/MWSE/config/MGE XES Body Pose arm.json, keyed by race and sex (the skeleton and
-- animation it was recorded on), so a session that starts in 1st person has MW's pose from the first frame.
local armSavedAt = -1e9
local function armKey()
    local o = tes3.player and tes3.player.object
    if not o or not o.race then return nil end
    return o.race.id:lower() .. (o.female and "_f" or "_m")
end
local function saveArm()
    local key = armKey()
    if not key or not mwArm or os.clock() - armSavedAt < 10 then return end
    armSavedAt = os.clock()
    local all = mwse.loadConfig("MGE XES Body Pose arm", {})
    local list = {}
    for _, e in ipairs(mwArm) do
        local r, t = e[2], e[3]
        list[#list + 1] = { n = e[1], r = { r.x.x, r.x.y, r.x.z, r.y.x, r.y.y, r.y.z, r.z.x, r.z.y, r.z.z },
                            t = { t.x, t.y, t.z }, s = e[4] }
    end
    all[key] = list
    mwse.saveConfig("MGE XES Body Pose arm", all)
end
local armLoadTried = nil   -- the key a load was last attempted for: the file is read once, not every frame
local function loadArm()
    local key = armKey()
    if not key or armLoadTried == key then return nil end
    armLoadTried = key
    local list = mwse.loadConfig("MGE XES Body Pose arm", {})[key]
    if not list then return nil end
    local out = {}
    for _, e in ipairs(list) do
        local r = e.r
        out[#out + 1] = { e.n, tes3matrix33.new(tes3vector3.new(r[1], r[2], r[3]), tes3vector3.new(r[4], r[5], r[6]),
                                                tes3vector3.new(r[7], r[8], r[9])),
                          tes3vector3.new(e.t[1], e.t[2], e.t[3]), e.s }
    end
    return out
end

-- DIAGONAL STEPS. The mod Animation Blending turns the hips up to 45 degrees into them, on the 3rd-person body only while it is in view:
-- the hidden one stayed straight, jumped sideways at a switch to 3rd person and swung back (2026-12-29: 23 degrees). The same turn by the
-- same rule (its diagonalMovement.lua), followed in both views, so the two agree at the switch. Without that mod: nothing.
local blending = include("animationBlending.config")
local hipTurn = 0
local function followHips(mobile)
    if not (blending and blending.enabled and blending.diagonalMovement) then hipTurn = 0 return end
    local f, b, l, r = mobile.isMovingForward, mobile.isMovingBack, mobile.isMovingLeft, mobile.isMovingRight
    local target = ((f and l) or (b and r)) and -math.pi / 4 or ((f and r) or (b and l)) and math.pi / 4 or 0
    local diff = target - hipTurn
    hipTurn = math.abs(diff) > 0.005 and hipTurn + 8 * tes3.worldController.deltaTime * diff or target
end
local function turnHips(body)
    if math.abs(hipTurn) < 1e-4 then return end
    for name, part in pairs({ ["Bip01 Pelvis"] = 1, ["Bip01 Neck"] = -0.1, ["Bip01 Head"] = -0.7 }) do
        local n = body:getObjectByName(name)
        if n then
            local m = tes3matrix33.new()
            m:toRotationX(hipTurn * part)
            n.rotation = n.rotation * m
        end
    end
end

-- THE HANDS YOU SEE (user 2026-12-29: "arm shadows can now match"). While a hand holds something or is raised, the body's own arm reaches
-- for the 1st-person one: hand, fingers and what it holds end up where the player sees them, the shoulder stays the body's. So the shadow
-- and the reflection stay one piece, and a carried light burns in the hand seen carrying it. With nothing in hand: the plain pose.
-- (Casting the 1st-person meshes themselves was tried first: they hang from the camera, not from this body, and came apart from it.)
local reach = { L = 0, R = 0 }
local function wantsReach(mobile, torchArm)
    local w = mobile.readiedWeapon and mobile.readiedWeapon.object
    local drawn = mobile.weaponReady
    local both = drawn and (not w or w.isTwoHanded or w.isRanged and w.type ~= tes3.weaponType.marksmanThrown)
    return {
        L = torchArm or mobile.castReady or both or (drawn and mobile.readiedShield ~= nil),
        R = mobile.castReady or drawn,
    }
end

-- An orthonormal frame: along `a`, and as near to `n` as it can be.
local function frame(a, n)
    local side = a:cross(n):normalized()
    return tes3matrix33.new(a, side:cross(a), side):transpose()
end
local function setWorld(node, rotation, k)
    local l = node.parent.worldTransform.rotation:transpose() * rotation
    if k < 1 then l = node.rotation:toQuaternion():slerp(l:toQuaternion(), k):toRotation() end
    node.rotation = l
end
local function reachArm(body, arms, side, k)
    local names = { "Bip01 " .. side .. " UpperArm", "Bip01 " .. side .. " Forearm", "Bip01 " .. side .. " Hand" }
    local b, f = {}, {}
    for i, n in ipairs(names) do
        b[i], f[i] = body:getObjectByName(n), arms:getObjectByName(n)
        if not b[i] or not f[i] then return end
    end
    local function at(n) return n.worldTransform.translation end
    local shoulder, l1, l2 = at(b[1]), (at(b[2]) - at(b[1])):length(), (at(b[3]) - at(b[2])):length()
    local s0, e0, h0 = at(f[1]), at(f[2]), at(f[3])
    if l1 < 1 or l2 < 1 then return end
    -- The two bones in a triangle from the shoulder to the hand, bent the way the seen elbow bends.
    local to = h0 - shoulder
    local d = math.clamp(to:length(), math.abs(l1 - l2) + 0.5, (l1 + l2) * 0.998)
    local u = to:normalized()
    local out = e0 - shoulder
    out = out - u * out:dot(u)
    if out:length() < 0.01 then return end
    out = out:normalized()
    local along = (l1 * l1 + d * d - l2 * l2) / (2 * d)
    local elbow = u * along + out * math.sqrt(math.max(0, l1 * l1 - along * along))
    local wrist = u * d
    local n0, n = (e0 - s0):cross(h0 - e0), u:cross(out) * -1
    if n0:length() < 0.01 then n0 = n end
    n0 = n0:normalized()
    -- Each bone: as the seen one, turned from its direction to this one's (and the bend plane with it).
    local r1, r2, r3 = f[1].worldTransform.rotation, f[2].worldTransform.rotation, f[3].worldTransform.rotation
    setWorld(b[1], frame(elbow:normalized(), n) * frame((e0 - s0):normalized(), n0):transpose() * r1, k)
    b[1]:update()
    setWorld(b[2], frame((wrist - elbow):normalized(), n) * frame((h0 - e0):normalized(), n0):transpose() * r2, k)
    b[2]:update()
    setWorld(b[3], r3, k)
    -- Fingers, and the bone a weapon or a shield hangs on.
    local function walk(node)
        for i = 1, #node.children do
            local c = node.children[i]
            if c and isBone(c.name) then
                local o = arms:getObjectByName(c.name)
                if o then
                    c.rotation = k < 1 and c.rotation:toQuaternion():slerp(o.rotation:toQuaternion(), k):toRotation() or o.rotation:copy()
                    c.translation = c.translation:lerp(o.translation, k)
                end
                if c:isInstanceOfType(ni.type.NiNode) then walk(c) end
            end
        end
    end
    walk(b[3])
    b[1]:update()
end
local function reachArms(mobile, body, arms, torchArm)
    local want = wantsReach(mobile, torchArm)
    local step = tes3.worldController.deltaTime / 0.2
    for side in pairs(reach) do
        reach[side] = math.clamp(reach[side] + (want[side] and step or -step), 0, 1)
        if reach[side] > 0 then
            local k = reach[side]
            reachArm(body, arms, side, k * k * (3 - 2 * k))
        end
    end
end

-- From the legs in the air to the legs on the ground in a moment, not in one frame: the last pose of the air, let go over 0.2 s.
local airPose, airLeft = nil, 0
local function fadeJump(body, mobile)
    if mobile.isJumping or mobile.isFalling then
        airPose, airLeft = {}, 0.2
        local function walk(n)
            if isBone(n.name) or n.name == "Bip01" then airPose[#airPose + 1] = { n, n.rotation:toQuaternion(), n.translation:copy() } end
            if n:isInstanceOfType(ni.type.NiNode) then for i = 1, #n.children do if n.children[i] then walk(n.children[i]) end end end
        end
        walk(skeleton(body))
        return
    end
    if not airPose then return end
    airLeft = airLeft - tes3.worldController.deltaTime
    if airLeft <= 0 then airPose = nil return end
    local k = 1 - airLeft / 0.2
    for _, e in ipairs(airPose) do
        e[1].rotation = e[2]:slerp(e[1].rotation:toQuaternion(), k):toRotation()
        e[1].translation = e[3]:lerp(e[1].translation, k)
    end
end

local function onSimulated()
    if not config.enabled then return end
    local mobile = tes3.mobilePlayer
    if mobile then followHips(mobile) end
    if mobile and mobile.is3rdPerson then
        local a = tes3.player.attachments and tes3.player.attachments.animation
        local body = tes3.player.sceneNode
        if a and body and a.currentAnimGroups[3] == tes3.animationGroup.torch then
            torch3PSince = torch3PSince or os.clock()
            if os.clock() - torch3PSince > 0.3 then recordArm(body) saveArm() end
        else
            torch3PSince = nil
        end
    end
    if not mobile or mobile.is3rdPerson then   -- 3rd person: MW animates the body itself
        if slidRoot then
            local root = skeleton(tes3.player and tes3.player.sceneNode)
            if root and root == slidRoot then centre(root) end
            slidRoot = nil
        end
        return
    end
    local fp = tes3.player1stPerson
    local body = tes3.player and tes3.player.sceneNode
    if not fp or not body then return end
    local armsAnim = fp.attachments and fp.attachments.animation
    local bodyAnim = tes3.player.attachments and tes3.player.attachments.animation
    if not armsAnim or not bodyAnim then return end

    local groups = armsAnim.currentAnimGroups
    local legs = legsGroup(mobile, groups[1])
    local tLower
    if legs ~= groups[1] then tLower = ownClock(mobile, bodyAnim, legs) else ownGroup = nil end
    local own = tLower ~= nil
    tLower = tLower or layerTime(armsAnim, bodyAnim, 1)
    if not tLower then return end
    -- An arm layer that plays the same as the arms' legs goes with the body's legs; one with its own (a swing, a torch) keeps it.
    local tUpper = not (own and groups[2] == groups[1]) and layerTime(armsAnim, bodyAnim, 2) or tLower
    local tLeft = not (own and groups[3] == groups[1]) and layerTime(armsAnim, bodyAnim, 3) or tUpper

    -- The body's clocks follow the mapped times. MGE's draw gate reads exactly this ("did the
    -- body's clock move?"), and a switch to 3rd person resumes from a matching phase.
    local timings = bodyAnim.timings
    timings[1], timings[2], timings[3] = tLower, tUpper, tLeft

    local root = skeleton(body)

    -- Each layer posed at its own time. Updating the upper-body / left-arm subtree's controllers alone does NOTHING (measured
    -- 2026-12-07: the hand moved 0.00 u): the body's bones are driven by the animation controller at its root, from the
    -- time that root update is given. So the whole body is posed once per distinct time and the layer's subtree local
    -- transforms are kept: left arm (its own time), then upper body (its time), then the whole body at the lower layer's,
    -- and the kept subtrees are put back on top. Before this, the left arm followed the idle clock: with a candle in
    -- hand the idle loop's restart pose dropped the arm 30 u every 2.67 s and the light's shadow swung with it.
    local torchArm = armsAnim.currentAnimGroups[3] == tes3.animationGroup.torch
    -- No recording at all yet (first session, never in 3rd person with a light): the arm stays on the whole-body pose,
    -- which holds still but at the hip — MW only raises the arm once it animates the body in 3rd person.
    local leftPose = (not torchArm and tLeft ~= tLower) and poseSubtree(body, kLeftArmBone, tLeft) or nil
    local upperPose = (tUpper ~= tLower) and poseSubtree(body, kUpperBone, tUpper) or nil
    body:update({ controllers = true, time = tLower })
    restorePose(upperPose)
    restorePose(leftPose)
    if torchArm and not mwArm then mwArm = loadArm() end   -- a pose recorded in an earlier session
    if torchArm and mwArm then applyArm(body) end

    turnHips(body)
    if root then
        centre(root)
        fadeJump(body, mobile)
        body:update()   -- re-propagate world transforms from the restored root (no controllers)
        if not mobile.isSwimming then reachArms(mobile, body, fp.sceneNode, torchArm) end

        -- 5. Head under the camera. The 1st-person camera sits over the actor's position, but the
        --    3rd-person run and swim poses lean the body forward (swimming lays it flat), so the head
        --    ended up ahead of the eye: a head in front of you underwater, a body too far off in water
        --    reflections, and its shadow thrown forward while moving (user 2026-11-15). Slide the
        --    whole skeleton horizontally so the head bone is under the eye; height is left alone.
        --    "Under the camera" means the EYES, not the neck where the bone sits: the head mesh sticks
        --    out of the bone, and the swim pose points it forward, so a bone-aligned head still showed
        --    in front on the underwater surface. The eye point is learned in the head bone's own frame
        --    while standing still on land (where the 1st-person camera and the body's eyes agree), and
        --    rides the head's rotation in every other pose.
        local head = body:getObjectByName(kHeadBone)
        local cam = tes3.worldController and tes3.worldController.worldCamera.cameraData.camera
        local parent = root.parent
        if head and cam and parent then
            local hw = head.worldTransform
            local h = hw.translation
            local e = cam.worldTransform.translation
            local still = not own and not mobile.isSneaking and not mobile.isSwimming and not mobile.isMovingForward and not mobile.isMovingBack
                and not mobile.isMovingLeft and not mobile.isMovingRight and not mobile.isJumping
                and not mobile.isFalling
            -- In the first frames after a load the camera is still elsewhere (at first: the world's origin).
            if (e - h):length() > 300 then return end
            if still and hw.scale > 0 then
                local l = (hw.rotation:transpose() * (e - h)) * (1 / hw.scale)
                if eyeLocal then
                    eyeLocal = eyeLocal + (l - eyeLocal) * 0.1   -- smooth out idle sway
                else
                    eyeLocal = l
                end
            end
            local eye = h
            if eyeLocal then eye = h + (hw.rotation * eyeLocal) * hw.scale end
            -- SWIMMING ONLY. On land the body stays where MW has it, feet and all: a slide shows as a jump at every view switch (user
            -- 2026-12-29), and hiding the chest from the player's own view is MGE's work (it leans the copy drawn there, FP3).
            -- The eye is over the player's position; the camera itself is a frame off the body in motion.
            if not mobile.isSwimming then return end
            local pw = parent.worldTransform
            local l = (pw.rotation:transpose() * tes3vector3.new(pw.translation.x - eye.x, pw.translation.y - eye.y, 0)) * (1 / pw.scale)
            root.translation = root.translation + l
            slidRoot = root
            body:update()
            reachArms(mobile, body, fp.sceneNode, torchArm)
        end
    end

    if config.verbose then
        local now = os.clock()
        if now - lastLog >= 2 then
            lastLog = now
            mwse.log("[FPBodyPose] groups %s,%s,%s arms t=%.3f -> body t=%.3f,%.3f,%.3f",
                tostring(armsAnim.currentAnimGroups[1]), tostring(armsAnim.currentAnimGroups[2]),
                tostring(armsAnim.currentAnimGroups[3]), armsAnim.timings[1], tLower, tUpper, tLeft)
        end
    end
end

event.register("initialized", function()
    event.register("simulated", onSimulated)
    -- A loaded save may be another character (race, sex): forget the arm in memory; the file has it per key.
    event.register("loaded", function() mwArm, armLoadTried, torch3PSince = nil, nil, nil end)
    event.register("load", function() slidRoot, eyeLocal, ownGroup, airPose = nil, nil, nil, nil end)
    mwse.log("[FPBodyPose] initialized (enabled=%s)", tostring(config.enabled))
end)
