--[[
	MGE XE Loading Screens
	Ink creatures and people that come alive on parchment while Morrowind loads, with their names and hints, and vistas of the distant land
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

for _, screen in ipairs(require("mgexe.loadingScreens.splashes")) do
	screen.condition = function() return require("mgexe.loadingScreens.config").splashes end
	interop.registerScreen(screen)
end

interop.registerVistas({ id = "mgexe:vistas", folder = "MWSE\\mods\\mgexe\\loadingScreens\\vistas" })

-- People are dressed from the game's records, which are there once it has loaded them.
event.register(tes3.event.initialized, function()
	local body = require("mgexe.loadingScreens.body")
	local met = require("mgexe.loadingScreens.met")
	for i, person in ipairs(require("mgexe.loadingScreens.people")) do
		local object
		for _, id in ipairs(person.ids) do object = object or tes3.getObject(id) end
		if object then
			local portrait, name = require("mgexe.loadingScreens.portrait"), person.name and i18n("screens." .. person.name) or object.name
			local screen = portrait(person, object, i, body, name)
			if screen and person.met then
				met.watch(person.ids)
				local mortal = person.deadIds or person.ids
				screen.condition = function() return met.any(person.ids) and not met.dead(mortal) end
				local fallen = person.dead ~= false and portrait(person, object, i, body, name, true)
				if fallen then
					fallen.condition = function() return met.any(person.ids) and met.dead(mortal) end
					interop.registerScreen(fallen)
				end
			end
			if screen then interop.registerScreen(screen) end
		end
	end
	met.start()
	event.register(tes3.event.death, function() timer.delayOneFrame(interop.refresh) end)   -- the door out must know already
end)

local continue = require("mgexe.loadingScreens.continue")
local flyby = require("mgexe.loadingScreens.flyby")
event.register(tes3.event.initialized, function()
	continue.update()
	interop.start()
end, { priority = -1000 })   -- after every other mod's own
event.register(tes3.event.load, function(e)
	if e.block then return end
	local known, killed, place
	if not e.newGame and e.filename then known, killed, place = require("mgexe.loadingScreens.savefile").people("Saves\\" .. e.filename .. ".ess") end
	flyby.start(place)
	if e.newGame then require("mgexe.loadingScreens.newgame").start() end
	local met = require("mgexe.loadingScreens.met")
	continue.update()   -- (the key may have been changed)
	met.of({ met = known or {}, killed = killed or {} })
	interop.refreshForLoad()
	met.of(nil)
end, { priority = -1000 })
event.register(tes3.event.loaded, interop.refresh, { priority = -1000 })
event.register(tes3.event.save, function(e) if not e.block then interop.saving(true) end end, { priority = -1000 })
event.register(tes3.event.saved, function() interop.saving(false) end)
event.register(tes3.event.cellChanged, interop.refresh, { priority = -1000 })
event.register(tes3.event.mouseButtonDown, function(e) if e.button == 0 and tes3ui.menuMode() then interop.click() end end)
event.register(tes3.event.modConfigReady, function() require("mgexe.loadingScreens.mcm") end)
