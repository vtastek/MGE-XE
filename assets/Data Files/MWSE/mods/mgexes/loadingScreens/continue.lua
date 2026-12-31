-- "Press E to continue": after a save has loaded the screen stays up and the game stands still, until the player is back at the desk.
local config = require("mgexes.loadingScreens.config")
local interop = require("mgexes.loadingScreens.interop")
local i18n = mwse.loadTranslations("mgexes.loadingScreens")
local continue = {}

local id = tes3ui.registerID("mgexes:loadingScreens:wait")
local waiting, pressed = false, nil   -- pressed = the key that was hit; the game goes on once it is up again, or it would get that key too

local goes = { [tes3.scanCode.e] = true, [tes3.scanCode.space] = true, [tes3.scanCode.enter] = true, [tes3.scanCode.escape] = true }   -- and the player's own Activate key

local function useKey()
	local binding = tes3.getInputBinding(tes3.keybind.activate)
	return binding and binding.device == 0 and binding.code or tes3.scanCode.enter
end

local function keyName()
	local name = tes3.getKeyName(useKey()) or "Enter"
	return name:sub(1, 1):upper() .. name:sub(2):lower()   -- (SPACEBAR)
end

--- The words follow the option and the player's key.
function continue.update()
	interop.setPrompt(config.enabled and config.waitForKey and i18n("continue", { key = keyName() }) or nil)
end

--- Esc is Morrowind's key too: if it opened the options, they go again, the way its own Return button does it.
local function closeOptions()
	local options = tes3ui.findMenu("MenuOptions")
	if not options then return end
	local back = options:findChild("MenuOptions_Return_container")
	if back then back:triggerEvent(tes3.uiEvent.mouseClick) else options:destroy() end
end

local function over()
	waiting, pressed = false, nil
	interop.hold(false)
	local menu = tes3ui.findMenu(id)
	if menu then menu:destroy() end
	closeOptions()
	if tes3ui.menuMode() then tes3ui.leaveMenuMode() end   -- (refused while a mod's message box waits for its own answer)
end

event.register(tes3.event.loaded, function(e)
	if e.newGame or not config.enabled or not config.waitForKey or not interop.hold(true) then return end
	waiting, pressed = true, nil
	-- A menu nobody sees: it is what pauses the game.
	local menu = tes3ui.createMenu({ id = id, fixedFrame = true })
	menu.visible = false
	tes3ui.enterMenuMode(id)
end, { priority = -2000 })

event.register(tes3.event.keyDown, function(e)
	if waiting and not pressed and (e.keyCode == useKey() or goes[e.keyCode]) then
		pressed = e.keyCode
		interop.hold(false)
	end
end)
event.register(tes3.event.mouseButtonDown, function(e)
	if waiting and not pressed then
		pressed = -1 - e.button
		interop.hold(false)
	end
end)
event.register(tes3.event.enterFrame, function()
	if not waiting then return end
	if pressed then
		local input = tes3.worldController.inputController
		local down
		if pressed < 0 then down = input:isMouseButtonDown(-1 - pressed) else down = input:isKeyDown(pressed) end
		if not down then over() end
	elseif not interop.hold() then   -- the screen went down by itself (F11)
		over()
	end
end)
event.register(tes3.event.load, function() if waiting then over() end end)

return continue
