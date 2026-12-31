-- The pictures in Data Files\Splash take turns with our screens. Morrowind's own eleven stay out: they are square, and ours show the
-- same creatures. A mod's pictures under the same names are in.
local layout = require("mgexes.loadingScreens.layout")

local originals = {}
for name in ("bonelord clanndaddy clannfear daedroth hunger kwamawarrior netch nixhound siltstriker skeleton spherecenturion"):gmatch("%S+") do
	originals["splash_" .. name .. ".tga"] = 3145772   -- bytes
end

local screens = {}
local folder = "Data Files\\Splash"
if lfs.directoryexists(folder) then
	for file in lfs.dir(folder) do
		local name = file:lower()
		if (name:find("%.tga$") or name:find("%.dds$")) and not name:find("[%[%]\"]")
			and originals[name] ~= lfs.attributes(folder .. "\\" .. file, "size") then
			screens[#screens + 1] = layout.still("splash:" .. name, "..\\Splash\\" .. file)
		end
	end
end
return screens
