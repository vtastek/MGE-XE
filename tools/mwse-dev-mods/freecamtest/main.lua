-- MGE XE - FREE CAMERA TEST (dev tool): 5 s after a load the camera goes up and four cells away, looks back, comes home; then it is
-- steered with pressed keys. Armed by `ACTIVE` beside this file.
local f = io.open("Data Files/MWSE/mods/mgexe/freecamtest/ACTIVE", "r")
if not f then return end
f:close()
local function log(...) mwse.log("[freecam] " .. string.format(...)) end
local function where()
	local c, p = tes3.worldController.worldCamera.cameraRoot.translation, tes3.player.position
	return string.format("camera (%.0f, %.0f, %.0f), player (%.0f, %.0f, %.0f), third %s", c.x, c.y, c.z, p.x, p.y, p.z, tostring(tes3.is3rdPerson()))
end
event.register("loaded", function()
	local camera = include("mgexes.freeCamera.camera")
	if tes3.player.cell.isInterior then log("indoors") return end
	local function after(s, what) timer.start({ type = timer.real, duration = s, callback = what }) end
	after(5, function()
		log("before: %s", where())
		local t, from, yaw0 = 0, nil, nil
		log("start %s", tostring(camera.start({ steer = function(dt, eye, yaw, pitch)
			from, yaw0, t = from or eye:copy(), yaw0 or yaw, t + dt
			local x = math.min(1, t / 5); x = x * x * (3 - 2 * x)
			return from + tes3vector3.new(math.sin(yaw0), math.cos(yaw0), 0) * (32000 * x - 400) + tes3vector3.new(0, 0, 3500 * x + 150), yaw0 + math.pi * math.max(0, (t - 3.5) / 2.5), -0.25
		end })))
		after(6, function() log("far: %s", where()); camera.stop() end)
		after(8, function()
			log("home: %s", where())
			log("keys: start %s", tostring(camera.start()))
			-- (a minimised game gets no keyboard: the answers to its questions are given here)
			local press = { [tes3.keybind.back] = true, [tes3.keybind.jump] = true, [tes3.keybind.run] = true }
			local function answer(e) if press[e.keybind] then e.result = true end end
			event.register("keybindTested", answer)
			after(1.5, function() event.unregister("keybindTested", answer); log("steered: %s", where()) end)
			after(2.5, function() camera.stop() end)
			after(4, function() log("home again: %s, controls off %s", where(), tostring(tes3.mobilePlayer.controlsDisabled)) end)
		end)
	end)
end)
