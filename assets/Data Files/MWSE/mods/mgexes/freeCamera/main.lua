--[[
	MGE XES Free Camera
	`tfc` in the console leaves the body and comes back to it, as in the later games; a key does too, once the player has set one.
	Fly with the walking keys and the mouse. Jump = up, Sneak = down, Run = fast, wheel = speed.
]]
local config = require("mgexes.freeCamera.config")
local camera = require("mgexes.freeCamera.camera")
local i18n = mwse.loadTranslations("mgexes.freeCamera")

event.register(tes3.event.keyDown, function(e)
	if config.key.keyCode and tes3.isKeyEqual({ actual = e, expected = config.key }) and not tes3ui.menuMode() then camera.toggle() end
end)

-- THE CONSOLE. The world stands still while it is open: the camera goes when it closes.
local asked = false

--- @param input tes3uiElement? @param text string? @return boolean mine
local function command(input, text)
	if (text or ""):gsub("|", ""):trim():lower() ~= "tfc" then return false end   -- ("|" = the text cursor)
	if input then input.text = "" end   -- before the answer: a line in the console takes its input away until the next key
	asked = not asked
	tes3ui.log(i18n((asked ~= camera.active()) and "consoleOn" or "consoleOff"))
	return true
end

-- (the console closes without a menuExit: the first moment the world moves again)
event.register(tes3.event.simulate, function()
	if not asked or tes3ui.menuMode() then return end
	asked = false
	camera.toggle()
end)
event.register(tes3.event.load, function() asked = false end)

-- Morrowind's own console...
event.register(tes3.event.uiActivated, function(e)
	if not e.newlyCreated then return end
	e.element:registerBefore(tes3.uiEvent.keyEnter, function()
		local input = e.element:findChild("MenuConsole_text_input")
		if not input or not command(input, input.text) then return end
		e.element:updateLayout()
		return false
	end)
end, { filter = "MenuConsole" })
-- ...and UI Expansion's.
-- Last in the line: a mod with a tfc of its own keeps it.
event.register("UIEXP:consoleCommand", function(e) if not e.block and command(nil, e.command) then e.block = true end end, { priority = -2000 })

event.register(tes3.event.modConfigReady, function() require("mgexes.freeCamera.mcm") end)
