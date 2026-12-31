-- The screens and hints as the text MGE XES's host reads. No game calls in here, so any Lua can run it (tools use it too).
local document = {}

--- One "key=value" line. Quotes and line breaks cannot be written, so they are taken out.
local function pairsLine(kind, t)
	local keys = {}
	for k in pairs(t) do
		if k ~= "name" then keys[#keys + 1] = k end
	end
	table.sort(keys)
	local out = { kind }
	for _, k in ipairs(keys) do
		local v = tostring(t[k]):gsub("[\"\r\n]", "")
		out[#out + 1] = string.format(v:find("[ \t]") and "%s=\"%s\"" or "%s=%s", k, v)
	end
	return table.concat(out, " ")
end

local lists = { figures = "fig", images = "img", texts = "text" }
local fieldsNotKeys = { id = true, figures = true, images = true, texts = true, condition = true }

--- One screen's lines. Kept per table: with many screens every cell change would spell them all out again.
local spelled = setmetatable({}, { __mode = "k" })
local function screenText(screen)
	if spelled[screen] then return spelled[screen] end
	local out = { "[" .. screen.id .. "]" }
	local own = {}
	for k, v in pairs(screen) do
		if not fieldsNotKeys[k] then own[k] = v end
	end
	if next(own) then out[#out + 1] = pairsLine("screen", own) end
	for _, list in ipairs({ "figures", "images", "texts" }) do
		for _, t in ipairs(screen[list] or {}) do out[#out + 1] = pairsLine(lists[list], t) end
	end
	spelled[screen] = table.concat(out, "\n")
	return spelled[screen]
end

--- A screen table that may have been changed.
function document.changed(screen) spelled[screen] = nil end

--- @param fonts string[] Paths under Data Files\Fonts.
--- @param screens table[]
--- @param hints string[]
--- @param prompt table? One more text for every screen.
--- @param odds number? So many screens of a hundred show a hint; nil = all.
function document.build(fonts, screens, hints, prompt, odds)
	local last = prompt and "\n" .. pairsLine("text", prompt) or ""
	local out = {}
	for _, font in ipairs(fonts) do out[#out + 1] = pairsLine("font", { file = font }) end
	if odds then out[#out + 1] = string.format("hintodds %d", odds) end
	for _, hint in ipairs(hints) do out[#out + 1] = "hint " .. hint:gsub("[\r\n]", " ") end
	for _, screen in ipairs(screens) do out[#out + 1] = screenText(screen) .. last end
	return table.concat(out, "\n")
end

return document
