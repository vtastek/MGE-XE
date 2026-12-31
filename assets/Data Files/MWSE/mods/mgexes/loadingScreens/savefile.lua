-- What a save says about the people in it, before it is loaded: the loading screen is for the character that is coming, not for the
-- one that was played last (or for nobody, at the main menu). A save is a row of records: 4 letters, the size of what follows after
-- 16 bytes, and inside them the same again with 8 bytes.
local savefile = {}

local function u32(data, at)   -- at = 0 for the first byte
	local a, b, c, d = data:byte(at + 1, at + 4)
	return a + b * 0x100 + c * 0x10000 + d * 0x1000000
end

local function f32(data, at)
	local n = u32(data, at)
	local exponent, fraction = math.floor(n / 0x800000) % 0x100, n % 0x800000
	if exponent == 0 then return 0 end
	return (n >= 0x80000000 and -1 or 1) * (1 + fraction / 0x800000) * 2 ^ (exponent - 127)
end

--- @param path string
--- @return table<string, boolean>? met The record ids met.lua had noted.
--- @return table<string, number>? killed The game's own death counts, by record id in lower case.
--- @return table? place Where the player stands: x, y, z, yaw (radians), outdoors; hour, days (passed) and weather (0-9).
function savefile.people(path)
	local file = io.open(path, "rb")
	if not file then return end
	local data = file:read("*a")
	file:close()
	if data:sub(1, 4) ~= "TES3" then return end

	local met, killed, place, cell, indoors, globals = {}, {}, nil, nil, {}, {}
	local at, size = 0, #data
	while at + 16 <= size do
		local kind, length = data:sub(at + 1, at + 4), u32(data, at + 4)
		local from, to = at + 16, at + 16 + length
		if to > size then return end
		if kind == "KLST" then
			local id
			while from + 8 <= to do
				local what, n = data:sub(from + 1, from + 4), u32(data, from + 4)
				if what == "KNAM" then
					id = data:sub(from + 9, from + 8 + n):match("^%Z*"):lower()
				elseif what == "CNAM" and id then
					killed[id] = u32(data, from + 8)
				end
				from = from + 8 + n
			end
		elseif kind == "GAME" then
			-- The cell's name (64 letters), then its place on the grid (0, 0 indoors).
			while from + 8 <= to do
				local n = u32(data, from + 4)
				if data:sub(from + 1, from + 4) == "GMDT" and n >= 72 then
					cell = { name = data:sub(from + 9, from + 72):match("^%Z*"), x = u32(data, from + 72), y = u32(data, from + 76) }
					-- Then the weather, the one that comes (-1 = none) and how much of it is there, in hundredths.
					if n >= 84 then
						local now, next = u32(data, from + 80), u32(data, from + 84)
						cell.weather = now
						if next < 10 and next ~= now then cell.nextWeather, cell.ofNext = next, math.min(1, data:byte(from + 89) / 100) end
					end
				end
				from = from + 8 + n
			end
		elseif kind == "GLOB" then
			local id
			while from + 8 <= to do
				local what, n = data:sub(from + 1, from + 4), u32(data, from + 4)
				if what == "NAME" then
					id = data:sub(from + 9, from + 8 + n):match("^%Z*"):lower()
				elseif what == "FLTV" and (id == "gamehour" or id == "dayspassed") then
					globals[id] = f32(data, from + 8)
				end
				from = from + 8 + n
			end
		elseif kind == "CELL" then
			-- Its name, then DATA: the lowest bit = indoors.
			local n = u32(data, from + 4)
			local after = from + 8 + n
			if data:sub(from + 1, from + 4) == "NAME" and after + 9 <= to and data:sub(after + 1, after + 4) == "DATA" and data:byte(after + 9) % 2 == 1 then
				indoors[data:sub(from + 9, from + 8 + n):match("^%Z*")] = true
			end
		elseif kind == "REFR" then
			-- The player's own: the frame number, then the name. What mods keep for the player is a text in it.
			local name = data:find("PlayerSaveGame", from + 1, true)
			if name and name <= from + 40 then
				local lua = data:find("LUAT", from + 1, true)
				if lua and lua < to then
					local ok, kept = pcall(json.decode, data:sub(lua + 8, lua + 7 + u32(data, lua + 3)):match("^%Z*"))
					met = ok and type(kept) == "table" and kept.mgexe and kept.mgexe.met or {}
				end
				while from + 8 <= to do   -- the last DATA is its position and rotation
					local n = u32(data, from + 4)
					if n == 24 and data:sub(from + 1, from + 4) == "DATA" then
						place = { x = f32(data, from + 8), y = f32(data, from + 12), z = f32(data, from + 16), yaw = f32(data, from + 28) }
					end
					from = from + 8 + n
				end
			end
		end
		at = to
	end
	if place then
		place.hour, place.days, place.weather = globals.gamehour, globals.dayspassed, cell and cell.weather
		if cell then place.nextWeather, place.ofNext = cell.nextWeather, cell.ofNext end
		local grid = function(v) return math.floor(v / 8192) % 0x100000000 end   -- (as the save's unsigned number)
		place.outdoors = cell ~= nil and cell.x == grid(place.x) and cell.y == grid(place.y) and not (cell.x == 0 and cell.y == 0 and indoors[cell.name]) or false
	end
	return met, killed, place
end

return savefile
