-- MGE XE - STAR PROBE (dev tool): after a load, at one in the night, every weather for a moment; which shapes of the sky are there?
-- Armed by `ACTIVE` beside this file.
local f = io.open("Data Files/MWSE/mods/mgexe/starprobe/ACTIVE", "r")
if not f then return end
f:close()
event.register("loaded", function()
	tes3.worldController.hour.value = 1
	local wc, i = tes3.worldController.weatherController, -1
	local function report()
		local out = {}
		local function walk(n, hidden)
			hidden = hidden or n.appCulled
			if n.children then
				for _, c in ipairs(n.children) do if c then walk(c, hidden) end end
			elseif n.texturingProperty and n.texturingProperty.baseMap and n.texturingProperty.baseMap.texture then
				local t = (n.texturingProperty.baseMap.texture.fileName or "?"):lower():gsub("^.*[\\/]", "")
				local a = n.data and n.data.colors and #n.data.colors > 0 and n.data.colors[1].a
				out[#out + 1] = string.format("%s%s(%s)", hidden and "-" or "+", t, tostring(a))
			end
		end
		walk(wc.sceneSkyRoot)
		mwse.log("[starprobe] weather %d now %s glare %.2f: %s", i, tostring(wc.currentWeather.index), wc.currentWeather.glareView, table.concat(out, " "))
	end
	timer.start({ type = timer.real, duration = 1, iterations = 11, callback = function()
		if i >= 0 then report() end
		i = i + 1
		if i > 9 then mwse.log("[starprobe] DONE") return end
		wc:switchImmediate(i)
		wc:updateVisuals()
	end })
end)
