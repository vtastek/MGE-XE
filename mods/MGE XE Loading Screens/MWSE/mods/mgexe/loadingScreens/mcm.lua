local config = require("mgexe.loadingScreens.config")
local interop = require("mgexe.loadingScreens.interop")
local i18n = mwse.loadTranslations("mgexe.loadingScreens")

local template = mwse.mcm.createTemplate({
	name = i18n("mcm.name"),
	config = config,
	onClose = function()
		mwse.saveConfig("MGE XE Loading Screens", config)
		interop.refresh()
	end,
})
template:register()

local page = template:createSideBarPage({ label = i18n("mcm.settings"), description = i18n("mcm.about") })
for _, key in ipairs({ "enabled", "showNames", "showHints", "menuVistas" }) do
	page:createYesNoButton({ label = i18n("mcm." .. key), description = i18n("mcm." .. key .. "Text"), configKey = key })
end
