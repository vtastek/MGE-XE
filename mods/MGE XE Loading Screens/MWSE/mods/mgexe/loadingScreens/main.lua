--[[
	MGE XE Loading Screens
	Ink creatures that come alive on parchment while Morrowind loads, with their names and hints, and vistas of the distant land
	behind the main menu. MGE XE draws them; this mod says what is shown. Other mods change them through mgexe.loadingScreens.interop.
]]
local interop = require("mgexe.loadingScreens.interop")
local i18n = mwse.loadTranslations("mgexe.loadingScreens")

interop.registerFont("mgexe\\loadingScreens\\AshCards.ttf")
interop.registerFont("mgexe\\loadingScreens\\AshQuill.ttf")

for _, id in ipairs(require("mgexe.loadingScreens.hints")) do
	interop.registerHint({ id = "mgexe:" .. id, text = i18n("hints." .. id) })
end

for _, screen in ipairs(require("mgexe.loadingScreens.screens")) do
	for _, text in ipairs(screen.texts) do
		if text.say then text.say = i18n(text.say) end
	end
	interop.registerScreen(screen)
end

interop.registerVistas({ id = "mgexe:vistas", folder = "MWSE\\mods\\mgexe\\loadingScreens\\vistas" })

event.register(tes3.event.initialized, interop.start, { priority = -1000 })   -- after every other mod's own
event.register(tes3.event.loaded, interop.refresh, { priority = -1000 })
event.register(tes3.event.cellChanged, interop.refresh, { priority = -1000 })
event.register(tes3.event.modConfigReady, function() require("mgexe.loadingScreens.mcm") end)
