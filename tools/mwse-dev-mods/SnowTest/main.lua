-- SnowTest (dev; deploy for a run, then remove): the sky of the user's flight to Solstheim of 12-25, at night.
-- The end of foggy -> clear, then clear -> snow, both at Morrowind's own pace.
local function after(s, f) timer.start{ duration = s, callback = f } end
event.register(tes3.event.loaded, function()
    after(0.5, function()
        if tes3.player.cell.isInterior then return end
        local wc = tes3.worldController.weatherController
        tes3.worldController.hour.value = 21.17
        wc:switchImmediate(tes3.weather.foggy)
        after(0.5, function()
            wc:switchTransition(tes3.weather.clear)
            wc.transitionScalar = 0.85
            mwse.log("[snowtest] foggy -> clear, nearly done")
            after(14, function()
                wc:switchTransition(tes3.weather.snow)
                mwse.log("[snowtest] clear -> snow")
            end)
        end)
    end)
end)
