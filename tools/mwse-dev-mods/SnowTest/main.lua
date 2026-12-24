-- SnowTest: clear sky at once, then a slow change to snow (the hitches of 12-25 only came during one). Deploy for a run, then remove.
event.register(tes3.event.loaded, function()
    timer.start{ duration = 0.5, callback = function()
        if tes3.player.cell.isInterior then return end
        tes3.changeWeather{ id = tes3.weather.clear, immediate = true }
        timer.start{ duration = 0.5, callback = function()
            tes3.changeWeather{ id = tes3.weather.snow, immediate = false }
            mwse.log("[snowtest] clear -> snow")
        end }
    end }
end)
