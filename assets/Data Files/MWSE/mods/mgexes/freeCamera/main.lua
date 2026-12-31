--[[
	MGE XES Free Camera
	K leaves the body and comes back to it: fly with the walking keys and the mouse. Jump = up, Sneak = down, Run = fast, wheel = speed.
]]
local config = require("mgexes.freeCamera.config")
local camera = require("mgexes.freeCamera.camera")

event.register(tes3.event.keyDown, function(e)
	if tes3.isKeyEqual({ actual = e, expected = config.key }) and not tes3ui.menuMode() then camera.toggle() end
end)
event.register(tes3.event.modConfigReady, function() require("mgexes.freeCamera.mcm") end)
