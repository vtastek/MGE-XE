--[[
	For other mods:

		local loadingScreens = include("mgexes.loadingScreens.interop")
		if loadingScreens then
			loadingScreens.removeHint("mgexes:tired")
			loadingScreens.registerHint({ id = "myMod:tired", text = "Swings never miss, but they tire you." })
			loadingScreens.registerHint({ id = "myMod:late", text = "...", condition = function() return tes3.player ~= nil end })
		end

	Call it in the `initialized` event or at any time later. A hint or screen registered under an id that is taken replaces it.
]]
local config = require("mgexes.loadingScreens.config")
local document = require("mgexes.loadingScreens.document")
local layout = require("mgexes.loadingScreens.layout")
local log = mwse.Logger.new({ modName = "MGE XES Loading Screens", level = config.logLevel })

--- @class mgexes.loadingScreens.hint
--- @field id string Unique; start it with your mod's name.
--- @field text string|fun(): string Under about 70 letters (four lines).
--- @field condition nil|fun(): boolean Asked after every load and cell change. Not given = always shown.

--- @class mgexes.loadingScreens.screen
--- @field id string Unique; start it with your mod's name.
--- @field background nil|string Path under Data Files\Textures. Not needed with `dark`.
--- @field dark nil|number 1 = no paper: one figure on black between two coloured lights (layout.stage).
--- @field body nil|string A person for the figures without a mesh (mgexes.loadingScreens.body makes it from an NPC).
--- @field figures table[]
--- @field images table[]
--- @field texts table[] One without `say` is where the hint goes.
--- @field condition nil|fun(): boolean

--- @class mgexes.loadingScreens.vistas
--- @field id string Unique; start it with your mod's name.
--- @field folder string Under Data Files: a vistas.txt as MGE XES saves it, and the sky meshes it names.
--- @field condition nil|fun(): boolean For land that not everyone has.

local interop = { version = 1 }

local nameless = setmetatable({}, { __mode = "k" })   -- a screen -> the same without its name
local hints, screens, vistas, fonts = {}, {}, {}, {}   -- in the order they came
local started, lastScreens, lastHints, lastFonts, lastFolders = false, nil, nil, 0, nil
local lastOdds
local prompt, lastPrompt   -- the text of "press a key"
local mgexe   -- MGE XES's functions, or false when they are not there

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

--- @param hint mgexes.loadingScreens.hint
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

--- @param screen mgexes.loadingScreens.screen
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

--- @param set mgexes.loadingScreens.vistas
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
	ffi.cdef("void MGELoadAsks(int on); typedef struct { float x, y, z, nx, ny, nz, u, v; unsigned int color; } MGEFlyVertex; void MGEFlyShipPart(const float* v, int vertices, const unsigned short* index, int indices, const char* texture, float alphaRef, int coloured); void MGENewGame(); int MGEFlyVoyage(float stern, float high); int MGEFlyVoyageStep(int skip, int* strikes); void MGEFlyVoyageWords(const char* text); void MGEFlyVoyageSound(const char* id, float moons, float storm, float hit, float faster); int MGELoadingScreens(const char* document); int MGEMenuVistas(const char* folders); int MGEMenuVistaClick(); int MGELoadingScreensWait(int ms); void MGELoadingScreensSaving(int on); int MGELoadingScreensHold(int on); int MGEFlyTo(float x, float y, float z, float yaw); void MGEFlyLight(float hour, int weather, float days, int next, float ofNext); int MGEFlyState(float* out); int MGEFlyAim(float x, float y, float z, float yaw, float pitch, const float* open, float* out);")
	local lib = ffi.load("mgexes")
	local ok, wait = pcall(function() return lib.MGELoadingScreensWait end)   -- (not in the first versions)
	local able, saving = pcall(function() return lib.MGELoadingScreensSaving end)
	local hears, asks = pcall(function() return lib.MGELoadAsks end)
	local holds, hold = pcall(function() return lib.MGELoadingScreensHold end)
	local flies, fly = pcall(function() return lib.MGEFlyAim and lib.MGEFlyLight and lib.MGEFlyTo end)
	local sails = pcall(function() return lib.MGENewGame and lib.MGEFlyShipPart and lib.MGEFlyVoyage and lib.MGEFlyVoyageStep and lib.MGEFlyVoyageSound and lib.MGEFlyVoyageWords end)
	return { asks = hears and asks or nil, sails = sails and { part = lib.MGEFlyShipPart, start = lib.MGEFlyVoyage, step = lib.MGEFlyVoyageStep, sound = lib.MGEFlyVoyageSound, words = lib.MGEFlyVoyageWords, begin = lib.MGENewGame, struck = ffi.new("int[1]") }, fly = flies and fly or nil, light = flies and lib.MGEFlyLight or nil, flight = flies and lib.MGEFlyState or nil, aim = flies and lib.MGEFlyAim or nil, flightOut = ffi.new("float[7]"), room = ffi.new("float[6]"), hold = holds and hold or function() return 0 end, wait = ok and wait or function() end, saving = able and saving or function() end, screens = lib.MGELoadingScreens, vistas = lib.MGEMenuVistas, click = lib.MGEMenuVistaClick }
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

--- The mouse was clicked: beside the main menu it brings the next vista. MGE XES knows what lies under the cursor.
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

--- Asks every condition again and hands the result to MGE XES. Cheap when nothing changed.
function interop.refresh()
	if not started then return end
	if mgexe == nil then
		local ok, functions = pcall(connect)
		mgexe = ok and functions or false
		if not ok then log:warn("This MGE XES has no loading screens of its own; Morrowind's are shown.") end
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
	if mgexe.screens(text) == 0 then log:error("The screens and hints are too long for MGE XES (%d bytes).", #text) end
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

--- Morrowind asks the player something (true): during a load that has to be seen. false = a load begins.
--- @param on boolean
function interop.asks(on)
	if mgexe and mgexe.asks then mgexe.asks(on and 1 or 0) end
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

--- A save is about to be loaded from the main menu and its player stands there: true = the vista flies to them.
--- @param place table x, y, z, yaw; hour, days and weather (0-9), nextWeather and ofNext (0-1 of it is there), when known: the vista's own change to these first.
function interop.fly(place)
	if mgexe and mgexe.light and place.hour and place.days and (place.weather or 10) < 10 then mgexe.light(place.hour, place.weather, place.days, place.nextWeather or -1, place.ofNext or 0) end
	return mgexe and mgexe.fly and mgexe.fly(place.x, place.y, place.z, place.yaw) == 1 or false
end

--- A new game's way to the ship (newgame.lua).
function interop.canSail() return mgexe and mgexe.sails and true or false end
function interop.shipPart(v, vertices, index, indices, texture, alphaRef, coloured)
	mgexe.sails.part(require("ffi").cast("const float*", v), vertices, index, indices, texture, alphaRef, coloured and 1 or 0)
end
function interop.voyage(stern, high) return mgexe.sails.start(stern, high) == 1 end
function interop.newGame() if interop.canSail() then mgexe.sails.begin() end end   -- the vista goes
--- Small words in the corner while the way begins, and again on Morrowind's film.
function interop.voyageWords(text) mgexe.sails.words(text) end
--- A sound that was just started follows the way: how loud under the moons, in the storm and when we hit her (0-1), its pitch then.
function interop.voyageSound(id, moons, storm, hit, faster) mgexe.sails.sound(id, moons, storm, hit, faster) end
--- @return integer part 0 = over, 5 = Morrowind may load now, the rest is drawn meanwhile
--- @return integer strikes
function interop.voyageStep(skip) return mgexe.sails.step(skip and 1 or 0, mgexe.sails.struck), mgexe.sails.struck[0] end

--- @return integer state 0 = no flight, 1 = under way, 2 = the world gets ready, 3 = the world shows, 4 = there.
function interop.flight() return mgexe and mgexe.flight and mgexe.flight(mgexe.flightOut) or 0 end

--- Every world frame of a flight: where the player's own view is, and how much room there is behind them at each of interop.slopes.
--- @return integer state
--- @return table camera x, y, z, yaw, pitch; done = 0..1 of the way down; away = its distance from the player
interop.slopes = { 0.17, 0.40, 0.63, 0.86, 1.09, 1.32 }   -- radians over level (flyby.h)
function interop.flyAim(eye, yaw, pitch, open)
	if not (mgexe and mgexe.aim) then return 0, {} end
	local v, room = mgexe.flightOut, mgexe.room
	for i = 1, 6 do room[i - 1] = open[i] end
	local state = mgexe.aim(eye.x, eye.y, eye.z, yaw, pitch, room, v)
	return state, { x = v[0], y = v[1], z = v[2], yaw = v[3], pitch = v[4], done = v[5], away = v[6] }
end

--- Called by main.lua once every mod has had its `initialized` event.
function interop.start()
	started = true
	interop.refresh()
end

return interop
