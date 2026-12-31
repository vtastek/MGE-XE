--[[
	A save loaded from the main menu, not too near and not too far from the vista behind it: MGE XES turns its hour and
	weather to the save's, flies there while Morrowind loads, and
	goes slowly around the player until the world shows. Then Morrowind's own camera takes the rest of that way: down in a spiral, behind
	the player, who stands there in the third person until the camera is in their head. (A save in the third person: to its own camera.)
]]
local config = require("mgexes.loadingScreens.config")
local interop = require("mgexes.loadingScreens.interop")
local flyby = {}

local NONE, SHOWN, THERE = 0, 3, 4
local landing   -- { own = the save is in the first person (nil until its first frame), open = room(...) }
local INSIDE = 45   -- units from the eye: from here on the body would be in the way

-- Right, forward and up of a level view, as the columns of a matrix.
local function view(yaw, pitch)
	local sy, cy, sp, cp = math.sin(yaw), math.cos(yaw), math.sin(pitch), math.cos(pitch)
	return tes3matrix33.new(
		cy, sy * cp, -sy * sp,
		-sy, cy * cp, -cy * sp,
		0, sp, cp)
end

--- @param place table? What the save says about the player (savefile.lua).
function flyby.start(place)
	landing = nil
	if place and place.outdoors and config.flyby and config.menuVistas and not tes3.player then
		interop.fly(place)
	end
end

-- Bars, map and crosshair belong to the player's own eyes: away until the camera is there.
local function menus(shown)
	local menu = tes3ui.findMenu("MenuMulti")
	if not menu then return end
	if shown then
		if landing.menus then menu.visible = true end
	elseif menu.visible then
		landing.menus, menu.visible = true, false
	end
end
event.register(tes3.event.uiObjectTooltip, function(e) if landing then e.tooltip.visible = false end end)

event.register(tes3.event.loaded, function()
	if interop.flight() == NONE then return end
	landing = {}
	menus(false)
end, { priority = 1000 })

-- The arms of the first person stay out of the picture until the camera is where they belong.
local function hands(shown)
	if not landing.own then return end
	local arms = tes3.player1stPerson and tes3.player1stPerson.sceneNode
	if arms and arms.appCulled == shown then arms.appCulled = not shown end
end

local function landed()
	menus(true)
	if landing.own then tes3.force1stPerson() end
	hands(true)
	landing = nil
end

-- How far the camera may be behind the player at each slope without a wall or a hill between them; further out also beside that,
-- on the side it comes from.
local function room(eye, yaw, at)
	local function clear(turn, up, most)
		local a = yaw + math.pi + turn
		local hit = tes3.rayTest({ position = eye, direction = tes3vector3.new(math.sin(a) * math.cos(up), math.cos(a) * math.cos(up), math.sin(up)), maxDistance = most, ignore = { tes3.player } })
		return hit and hit.distance or 1e6
	end
	local from = math.atan2(at.x - eye.x, at.y - eye.y)
	local side = (from - yaw) % (2 * math.pi) - math.pi
	local open = {}
	for i, up in ipairs(interop.slopes) do
		open[i] = clear(0, up, 2500)
		for _, part in ipairs({ 0.25, 0.6 }) do open[i] = math.min(open[i], math.max(600, clear(side * part, up, 2500))) end
	end
	return open
end
local OPEN = { 1e6, 1e6, 1e6, 1e6, 1e6, 1e6 }

event.register(tes3.event.cameraControl, function(e)
	if not landing then return end
	if landing.own == nil then   -- (when the save has just loaded Morrowind says first person whatever it is)
		landing.own = not tes3.is3rdPerson()
		if landing.own then tes3.force3rdPerson() end
	end
	local own = tes3.is3rdPerson() and e.cameraTransform or e.armCameraTransform
	-- Down to the player's head, around which there is room. In the third person the last third of it, where the camera would go in, leads
	-- over to Morrowind's own camera instead (that one may stand under a roof).
	local eye = tes3.getPlayerEyePosition()
	if not landing.own then
		local t = math.clamp(((landing.done or 0) - 0.66) / 0.34, 0, 1)
		eye = eye:lerp(own.translation, t * t * t * (t * (6 * t - 15) + 10))   -- (flyby.h far(): the two make one straight line)
	end
	local look = tes3.getPlayerEyeVector()
	local yaw, pitch = math.atan2(look.x, look.y), math.asin(math.clamp(look.z, -1, 1))
	local state, at = interop.flyAim(eye, yaw, pitch, landing.open or OPEN)
	landing.done = at.done
	if not landing.open and state ~= NONE then landing.open = room(eye, yaw, at) end
	if state == NONE or state == THERE then return landed() end   -- there, or the loading screen took over
	menus(false)   -- (the game shows them again after a load)
	if landing.own and state == SHOWN and at.done > 0.5 and at.away < INSIDE and tes3.is3rdPerson() then tes3.force1stPerson() end
	hands(at.away < 12 and not tes3.is3rdPerson())

	-- How the camera counts its own axes: a right angle or none, so what is left of it is the difference to the head's look.
	local m, r = view(yaw, pitch):transpose() * own.rotation, math.round
	local rotation = view(at.yaw, at.pitch) * tes3matrix33.new(r(m.x.x), r(m.x.y), r(m.x.z), r(m.y.x), r(m.y.y), r(m.y.z), r(m.z.x), r(m.z.y), r(m.z.z))
	for _, camera in ipairs({ e.cameraTransform, e.armCameraTransform }) do   -- (the second one is the 1st person's)
		camera.translation, camera.rotation = tes3vector3.new(at.x, at.y, at.z), rotation
	end
end, { priority = -1000 })
event.register(tes3.event.load, function()
	if landing then hands(true) menus(true) end
	landing = nil
end)

return flyby
