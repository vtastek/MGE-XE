-- One person's screen. Ordinary people in ink: large and close on one side, two small studies on the other. The ones with a name of
-- their own stand alone on the dark stage (layout.stage).
local layout = require("mgexes.loadingScreens.layout")
local figure = layout.figure

local stance = {   -- weapon type -> how it is carried
	[tes3.weaponType.longBladeTwoClose] = "2c", [tes3.weaponType.bluntTwoClose] = "2c", [tes3.weaponType.axeTwoHand] = "2c",
	[tes3.weaponType.bluntTwoWide] = "2w", [tes3.weaponType.spearTwoWide] = "2w",
}

-- How somebody is held on the dark stage: animation, seconds from its first key, what it settles into.
local held = {
	think = { "idle6", 4 }, muse = { "idle7", 2.7 }, brood = { "idle8", 2.7 }, hands = { "idle5", 2.7 }, stand = { "idle2", 1 }, wave = { "idle9", 3.5 },
	spell = { "idlespell", 0.5 }, cast = { "spellcast", 4.9 }, gather = { "spellcast", 3.0 }, ward = { "spellcast", 7.0 }, fists = { "handtohand", 0.8, "idlehh" },
}
local ready = {   -- the same with the weapon in hand, by the way it is carried: standing on the left, on the right
	["1h"] = { { "weapononehand", 2.67 }, { "weapononehand", 0.87 } },
	["2c"] = { { "weapontwohand", 4.7 }, { "idle2c", 0.5 } },
	["2w"] = { { "weapontwowide", 4.1 }, { "idle2w", 0.5 } },
	bow = { { "bowandarrow", 1.8, "idle1h" }, { "bowandarrow", 1.8, "idle1h" } },
	crossbow = { { "idlecrossbow", 1, "idlecrossbow" }, { "idlecrossbow", 1, "idlecrossbow" } },
}
local calm = { "muse", "hands", "think", "stand" }

--- @param person table An entry of people.lua
--- @param object tes3npc|tes3creature
--- @param dead boolean? As they fell.
local function alone(person, object, number, body, name, dead)
	local right = number % 2 == 0
	local fig = { front = -9, x = right and 0.25 or 0.77, y = 1.08, h = 1.85, yaw = right and 25 or -25, rate = 0 }
	if dead then
		fig = { front = -9, x = 0.5, y = 0.72, h = 1.42, lying = 1, yaw = right and number % 3 ~= 2 and 70 or -70, pitch = 24, rate = 0, group = "death" .. number % 3 + 1, time = 99 }
	end
	for k, v in pairs(dead and person.dead or not dead and person.figure or {}) do fig[k] = v end
	local looks, weapon
	if object.objectType == tes3.objectType.creature then
		fig.mesh = object.mesh
		if dead then
			fig.group = person.dead and person.dead.group or "death1"
		else
			fig.group, fig.time, fig.rate = person.groups and person.groups[1] or "idle", 0.5, 1
		end
	elseif dead then
		looks = body.of(object)
		if not looks then return end
	else
		looks, weapon = body.of(object)
		if not looks then return end
		local way = weapon and (weapon.type == tes3.weaponType.marksmanBow and "bow" or weapon.type == tes3.weaponType.marksmanCrossbow and "crossbow"
			or stance[weapon.type] or "1h")
		local pose = not person.pose and way and ready[way][right and 1 or 2]
		if pose then
			fig.armed = 1
			fig["then"] = pose[3] or "idle" .. way
		else
			pose = held[person.pose or calm[number % #calm + 1]]
			fig["then"] = pose[3] or "idle"
		end
		fig.group, fig.time = pose[1], pose[2]
	end
	local screen = layout.stage("person:" .. person.id .. (dead and ":dead" or ""), right, name, number, fig, dead)
	screen.body = looks
	return screen
end

--- @param person table An entry of people.lua
--- @param object tes3npc|tes3creature
--- @param number integer Its place in the list: the sides and poses take turns.
--- @param dead boolean? Only for people with `met`.
return function(person, object, number, body, name, dead)
	if person.met then return alone(person, object, number, body, name, dead) end
	local right = number % 2 == 0   -- the logo's corner; the portrait stands on the other side
	local turn = right and 1 or -1   -- they look into the picture
	local side, a, b = right and 0.20 or 0.83, right and 0.60 or 0.13, right and 0.86 or 0.42
	local h, y = right and 0.40 or 0.50, right and 0.80 or 0.74
	local where = right and { 0.385, 0.085, 0.30 } or { 0.075, 0.27, 0.42 }

	if object.objectType == tes3.objectType.creature then
		local mesh = object.mesh:lower():match("^r\\(.*)%.nif$")
		if not mesh then return end
		local groups = person.groups or { "idle", "walkforward", "idle" }
		return layout.screen("person:" .. person.id, right and "right" or "top", { { name, where[1], where[2], where[3] } }, {
			figure(mesh, groups[1], 0.5, side, 1.0, 1.55, 22 * turn, 0.05, 0.9),
			figure(mesh, groups[2], 0.4, a, y, h, 65 * turn, 0.45, 1.9),
			figure(mesh, groups[3], 1.5, b, y, h, -12 * turn, 0.25, 2.9),
		})
	end

	local looks, weapon = body.of(object)
	if not looks then return end
	local way = weapon and (stance[weapon.type] or "1h")
	-- Up close long shafts would cross the hint, and a bow would hide its bearer.
	local close = way and way ~= "2w" and weapon.type < tes3.weaponType.marksmanBow and number % 4 < 2
	local armed = { armed = 1, ["then"] = way and "idle" .. way }
	local screen = layout.screen("person:" .. person.id, right and "right" or "top", { { name, where[1], where[2], where[3] } }, {
		close and figure(nil, "idle" .. way, 0.6, side, 1.06, 1.75, 25 * turn, 0.02, 0.9, armed)
			or figure(nil, "idle", 0.5, side, 1.06, 1.75, 25 * turn, 0.02, 0.9),
		way and figure(nil, "walkforward" .. way, 0.4, a, y, h, 60 * turn, 0.45, 1.9, armed)
			or figure(nil, "walkforward", 0.4, a, y, h, 60 * turn, 0.45, 1.9),
		figure(nil, "idle2", 1 + number % 5 * 2.5, b, y, h, -15 * turn, 0.25, 2.9),
	})
	screen.body = looks
	return screen
end
