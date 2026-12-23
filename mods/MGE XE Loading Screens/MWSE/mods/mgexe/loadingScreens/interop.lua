--[[
	For other mods:

		local loadingScreens = include("mgexe.loadingScreens.interop")
		if loadingScreens then
			loadingScreens.removeHint("mgexe:tired")
			loadingScreens.registerHint({ id = "myMod:tired", text = "Swings never miss, but they tire you." })
			loadingScreens.registerHint({ id = "myMod:late", text = "...", condition = function() return tes3.player ~= nil end })
		end

	Call it in the `initialized` event or at any time later. A hint or screen registered under an id that is taken replaces it.
]]
local config = require("mgexe.loadingScreens.config")
local document = require("mgexe.loadingScreens.document")
local layout = require("mgexe.loadingScreens.layout")
local log = mwse.Logger.new({ modName = "MGE XE Loading Screens", level = config.logLevel })

--- @class mgexe.loadingScreens.hint
--- @field id string Unique; start it with your mod's name.
--- @field text string|fun(): string Under about 70 letters (four lines).
--- @field condition nil|fun(): boolean Asked after every load and cell change. Not given = always shown.

--- @class mgexe.loadingScreens.screen
--- @field id string Unique; start it with your mod's name.
--- @field background nil|string Path under Data Files\Textures. Not needed with `dark`.
--- @field dark nil|number 1 = no paper: one figure on black between two coloured lights (layout.stage).
--- @field body nil|string A person for the figures without a mesh (mgexe.loadingScreens.body makes it from an NPC).
--- @field figures table[]
--- @field images table[]
--- @field texts table[] One without `say` is where the hint goes.
--- @field condition nil|fun(): boolean

--- @class mgexe.loadingScreens.vistas
--- @field id string Unique; start it with your mod's name.
--- @field folder string Under Data Files: a vistas.txt as MGE XE saves it, and the sky meshes it names.
--- @field condition nil|fun(): boolean For land that not everyone has.

local interop = { version = 1 }

local nameless = setmetatable({}, { __mode = "k" })   -- a screen -> the same without its name
local hints, screens, vistas, fonts = {}, {}, {}, {}   -- in the order they came
local started, lastScreens, lastHints, lastFonts, lastFolders = false, nil, nil, 0, nil
local lastOdds
local prompt, lastPrompt   -- the text of "press a key"
local mgexe   -- MGE XE's functions, or false when they are not there

local function index(list, id)
	for i, e in ipairs(list) do
		if e.id == id then return i end
	end
end

local function register(list, e, what)
	assert(type(e) == "table" and type(e.id) == "string" and e.id ~= "" and not e.id:find("[%[%]\r\n]"), "a " .. what .. " needs an id")
	list[index(list, e.id) or #list + 1] = e
	interop.refresh()
end

local function remove(list, id)
	local i = index(list, id)
	if i then table.remove(list, i) end
	interop.refresh()
	return i ~= nil
end

--- @param hint mgexe.loadingScreens.hint
function interop.registerHint(hint)
	assert(type(hint.text) == "string" or type(hint.text) == "function", "a hint needs a text")
	register(hints, hint, "hint")
end
--- @param id string
--- @return boolean found
function interop.removeHint(id) return remove(hints, id) end
function interop.clearHints() hints = {}; interop.refresh() end
--- @return string[] ids
function interop.getHints()
	local ids = {}
	for i, e in ipairs(hints) do ids[i] = e.id end
	return ids
end

--- @param screen mgexe.loadingScreens.screen
function interop.registerScreen(screen)
	assert(screen.dark or type(screen.background) == "string", "a screen needs a background, or dark = 1")
	document.changed(screen)
	lastScreens = nil
	nameless[screen] = nil
	register(screens, screen, "screen")
end
--- @param id string
--- @return boolean found
function interop.removeScreen(id) return remove(screens, id) end
function interop.clearScreens() screens = {}; interop.refresh() end

--- @param set mgexe.loadingScreens.vistas
function interop.registerVistas(set)
	assert(type(set.folder) == "string" and not set.folder:find("|"), "vistas need a folder")
	register(vistas, set, "set of vistas")
end
--- @param id string
--- @return boolean found
function interop.removeVistas(id) return remove(vistas, id) end

--- @param path string A .ttf under Data Files\Fonts. Texts then use it by the font's own name.
function interop.registerFont(path)
	if not table.find(fonts, path) then fonts[#fonts + 1] = path end
	interop.refresh()
end

--- Another mod's function must not cost the player every hint.
local told = {}
local function ask(e, f)
	local ok, result = pcall(f)
	if ok then return result end
	if told[e.id] ~= result then log:error("%s left out: %s", e.id, result) end   -- once, not at every cell
	told[e.id] = result
end

local function active(list)
	local out = {}
	for _, e in ipairs(list) do
		if not e.condition or ask(e, e.condition) then out[#out + 1] = e end
	end
	return out
end

local function connect()
	local ffi = require("ffi")
	ffi.cdef("int MGELoadingScreens(const char* document); int MGEMenuVistas(const char* folders); int MGEMenuVistaClick(); int MGELoadingScreensWait(int ms); void MGELoadingScreensSaving(int on); int MGELoadingScreensHold(int on);")
	local lib = ffi.load("mgecore")
	local ok, wait = pcall(function() return lib.MGELoadingScreensWait end)   -- (not in the first versions)
	local able, saving = pcall(function() return lib.MGELoadingScreensSaving end)
	local holds, hold = pcall(function() return lib.MGELoadingScreensHold end)
	return { hold = holds and hold or function() return 0 end, wait = ok and wait or function() end, saving = able and saving or function() end, screens = lib.MGELoadingScreens, vistas = lib.MGEMenuVistas, click = lib.MGEMenuVistaClick }
end

local function sendVistas()
	local folders = {}
	if config.menuVistas then
		for _, e in ipairs(active(vistas)) do folders[#folders + 1] = "Data Files\\" .. e.folder end
	end
	local list = table.concat(folders, "|")
	if list == lastFolders then return end
	lastFolders = list
	mgexe.vistas(list)
end

--- The mouse was clicked: beside the main menu it brings the next vista. MGE XE knows what lies under the cursor.
function interop.click()
	if mgexe and lastFolders ~= "" then mgexe.click() end
end

--- The same things in the same order?
local function same(a, b)
	if not b or #a ~= #b then return false end
	for i = 1, #a do
		if a[i] ~= b[i] then return false end
	end
	return true
end

--- Asks every condition again and hands the result to MGE XE. Cheap when nothing changed.
function interop.refresh()
	if not started then return end
	if mgexe == nil then
		local ok, functions = pcall(connect)
		mgexe = ok and functions or false
		if not ok then log:warn("This MGE XE has no loading screens of its own; Morrowind's are shown.") end
	end
	if not mgexe then return end
	sendVistas()

	local shown, lines = {}, {}
	if config.enabled then
		if config.showHints then
			for _, e in ipairs(active(hints)) do
				local say = type(e.text) == "function" and ask(e, e.text) or e.text
				if type(say) == "string" and say ~= "" then lines[#lines + 1] = say end
			end
		end
		for _, e in ipairs(active(screens)) do
			if not config.showNames then
				if not nameless[e] then
					local copy, texts = table.copy(e), {}
					for _, t in ipairs(e.texts or {}) do
						if not t.name then texts[#texts + 1] = t end
					end
					copy.texts = texts
					nameless[e] = copy
				end
				e = nameless[e]
			end
			shown[#shown + 1] = e
		end
	end
	-- (this runs at every cell change, and spelling it all out takes milliseconds)
	if same(shown, lastScreens) and same(lines, lastHints) and #fonts == lastFonts and prompt == lastPrompt and config.hintChance == lastOdds then return end
	lastScreens, lastHints, lastFonts, lastPrompt, lastOdds = shown, lines, #fonts, prompt, config.hintChance
	local text = #shown > 0 and document.build(fonts, shown, lines, prompt and layout.prompt(prompt) or nil, config.hintChance) or ""
	if mgexe.screens(text) == 0 then log:error("The screens and hints are too long for MGE XE (%d bytes).", #text) end
	log:debug("Sent:\n%s", text)
end

--- The same right before a load: a screen that is new is given the time to get ready (about 0.1 s).
function interop.refreshForLoad()
	interop.refresh()
	if mgexe then mgexe.wait(400) end
end

--- The game saves from here (true) to here (false): its bar is no load.
--- @param on boolean
function interop.saving(on)
	if mgexe then mgexe.saving(on and 1 or 0) end
end

--- What the screens say when they wait for the player; nil = they do not.
--- @param say string?
function interop.setPrompt(say) prompt = say end

--- true = the loading screen that is up stays until false; nil = only asks.
--- @param on boolean?
--- @return boolean waits
function interop.hold(on)
	return mgexe and mgexe.hold(on == nil and -1 or on and 1 or 0) == 1 or false
end

--- Called by main.lua once every mod has had its `initialized` event.
function interop.start()
	started = true
	interop.refresh()
end

return interop
