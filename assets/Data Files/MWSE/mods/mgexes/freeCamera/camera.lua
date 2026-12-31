--[[
	THE FREE CAMERA. The player stands where they are; the camera leaves them. For other mods too:

		local freeCamera = include("mgexes.freeCamera.camera")
		if freeCamera then
			freeCamera.start()                                  -- the player steers
			freeCamera.start({ steer = function(dt, eye, yaw, pitch) return eye, yaw, pitch end })   -- you do; return nothing to end it
			freeCamera.stop()
		end

	Morrowind keeps the cells around the PLAYER: far from them there are the distant land and its lights, but no people.
]]
local config = require("mgexes.freeCamera.config")
local camera = {}

local on             -- { eye, yaw, pitch, speed, velocity, steer, before }
local home           -- the way back: { since, eye, yaw, pitch }
local axes           -- how Morrowind's camera counts its own axes
local HOME = 0.7     -- seconds
local wheel = 0

local switches = { "controlsDisabled", "attackDisabled", "magicDisabled", "jumpingDisabled", "viewSwitchDisabled", "vanityDisabled", "mouseLookDisabled" }

local function ease(x)
	x = math.clamp(x, 0, 1)
	return x * x * x * (x * (6 * x - 15) + 10)
end

local function shortest(from, to) return (to - from + math.pi) % (2 * math.pi) - math.pi end

-- Right, forward and up of a level view, as the columns of a matrix.
local function view(yaw, pitch)
	local sy, cy, sp, cp = math.sin(yaw), math.cos(yaw), math.sin(pitch), math.cos(pitch)
	return tes3matrix33.new(
		cy, sy * cp, -sy * sp,
		-sy, cy * cp, -cy * sp,
		0, sp, cp)
end

local function playerLook()
	local look = tes3.getPlayerEyeVector()
	return math.atan2(look.x, look.y), math.asin(math.clamp(look.z, -1, 1))
end

local function menus(shown)
	local menu = tes3ui.findMenu("MenuMulti")
	if menu then menu.visible = shown end
end

--- @return boolean
function camera.active() return on ~= nil end

--- @param params table? steer: fun(dt, eye, yaw, pitch): eye, yaw, pitch; without it the player's keys and mouse.
function camera.start(params)
	if on or not tes3.player or not tes3.mobilePlayer or tes3ui.menuMode() then return false end
	local mobile = tes3.mobilePlayer
	home = nil
	on = { velocity = tes3vector3.new(), speed = config.speed, steer = params and params.steer, before = {}, firstPerson = not tes3.is3rdPerson() }
	if config.showBody and on.firstPerson then tes3.force3rdPerson() end
	for _, name in ipairs(switches) do
		on.before[name] = mobile[name]
		mobile[name] = true
	end
	if config.hideMenus then menus(false) end
	wheel = 0
	return true
end

--- @param atOnce boolean? No way back, the player's own view from the next picture on.
function camera.stop(atOnce)
	if not on then return end
	local was = on
	on = nil
	if tes3.mobilePlayer then
		for name, value in pairs(was.before) do tes3.mobilePlayer[name] = value end
	end
	menus(true)
	local body = was.firstPerson and config.showBody   -- stands there until the camera is back
	if body and (atOnce or not was.eye) then tes3.force1stPerson() end
	home = not atOnce and was.eye and { body = body, since = 0, eye = was.eye, yaw = was.yaw, pitch = was.pitch } or nil
end

function camera.toggle() if on then camera.stop() else camera.start() end end

-- The player's keys: their own for walking, Jump = up, Sneak = down, Run = fast, the wheel = speed.
local function steer(dt)
	local input = tes3.worldController.inputController
	local function held(bind) return input:keybindTest(bind) and 1 or 0 end
	local mouse, k = input.mouseState, 0.0022 * config.sensitivity / 100
	on.yaw = on.yaw + mouse.x * k
	on.pitch = math.clamp(on.pitch - mouse.y * k, -1.55, 1.55)
	if wheel ~= 0 then
		on.speed = math.clamp(on.speed * 1.25 ^ wheel, 30, 60000)
		wheel = 0
	end
	local ahead = held(tes3.keybind.forward) - held(tes3.keybind.back)
	local aside = held(tes3.keybind.right) - held(tes3.keybind.left)
	local up = held(tes3.keybind.jump) - held(tes3.keybind.sneak)
	local sy, cy, sp, cp = math.sin(on.yaw), math.cos(on.yaw), math.sin(on.pitch), math.cos(on.pitch)
	local want = tes3vector3.new(sy * cp * ahead + cy * aside, cy * cp * ahead - sy * aside, sp * ahead + up)
	if want:length() > 1 then want = want:normalized() end
	want = want * (on.speed * (held(tes3.keybind.run) == 1 and config.fast or 1))
	on.velocity = on.velocity + (want - on.velocity) * (1 - math.exp(-dt / math.max(0.005, config.smooth / 300)))
	on.eye = on.eye + on.velocity * dt
end

event.register(tes3.event.mouseWheel, function(e) if on and not tes3ui.menuMode() then wheel = wheel + (e.delta > 0 and 1 or -1) end end)

event.register(tes3.event.cameraControl, function(e)
	if not on and not home then return end
	local yaw, pitch = playerLook()
	if not axes then   -- (a right angle or none: what is left is the difference between the head's look and the camera's)
		local m = view(yaw, pitch):transpose() * (tes3.is3rdPerson() and e.cameraTransform or e.armCameraTransform).rotation
		local r = math.round
		axes = tes3matrix33.new(r(m.x.x), r(m.x.y), r(m.x.z), r(m.y.x), r(m.y.y), r(m.y.z), r(m.z.x), r(m.z.y), r(m.z.z))
	end
	local dt = math.min(tes3.worldController.deltaTime, 0.1)
	local place = tes3.is3rdPerson() and e.cameraTransform or e.armCameraTransform
	local eye, toYaw, toPitch
	if on then
		if not on.eye then on.eye, on.yaw, on.pitch = place.translation:copy(), yaw, pitch end
		if on.steer then
			on.eye, on.yaw, on.pitch = on.steer(dt, on.eye, on.yaw, on.pitch)
			if not on.eye then on.eye, on.yaw, on.pitch = place.translation:copy(), yaw, pitch; return camera.stop(true) end
		elseif not tes3ui.menuMode() then steer(dt) end
		eye, toYaw, toPitch = on.eye, on.yaw, on.pitch
	else
		home.since = home.since + dt
		local x = ease(home.since / HOME)
		if x >= 1 then
			if home.body then tes3.force1stPerson() end
			home = nil
			return
		end
		eye = home.eye:lerp(home.body and tes3.getPlayerEyePosition() or place.translation, x)
		toYaw, toPitch = home.yaw + shortest(home.yaw, yaw) * x, home.pitch + (pitch - home.pitch) * x
	end
	local rotation = view(toYaw, toPitch) * axes
	for _, transform in ipairs({ e.cameraTransform, e.armCameraTransform }) do
		transform.translation, transform.rotation = eye:copy(), rotation
	end
end, { priority = -2000 })

-- Morrowind still names what lies in the middle of the picture.
event.register(tes3.event.uiObjectTooltip, function(e) if (on or home) and config.hideMenus then e.tooltip.visible = false end end)

-- The body needs its owner.
event.register(tes3.event.load, function() camera.stop(true) end)
event.register(tes3.event.cellChanged, function() camera.stop(true) end)
event.register(tes3.event.damaged, function(e) if on and e.reference == tes3.player then camera.stop() end end)

return camera
