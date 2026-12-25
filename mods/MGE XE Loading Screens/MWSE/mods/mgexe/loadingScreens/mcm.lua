local config = require("mgexe.loadingScreens.config")
local interop = require("mgexe.loadingScreens.interop")
local i18n = mwse.loadTranslations("mgexe.loadingScreens")

local template = mwse.mcm.createTemplate({
	name = i18n("mcm.name"),
	config = config,
	onClose = function()
		mwse.saveConfig("MGE XE Loading Screens", config)
		require("mgexe.loadingScreens.continue").update()
		interop.refresh()
	end,
})
template:register()

local page = template:createSideBarPage({ label = i18n("mcm.settings"), description = i18n("mcm.about") })
for _, key in ipairs({ "enabled", "showNames", "showHints", "splashes", "waitForKey", "menuVistas", "flyby", "newGame" }) do
	page:createYesNoButton({ label = i18n("mcm." .. key), description = i18n("mcm." .. key .. "Text"), configKey = key })
	if key == "showHints" then
		page:createSlider({ label = i18n("mcm.hintChance"), description = i18n("mcm.hintChanceText"), min = 5, max = 100, step = 5, jump = 20, configKey = "hintChance" })
	end
end
