-- Cell Fader Fix
--
-- Morrowind's cell transition fader (tes3.dataHandler.useCellTransitionFader) starts ON. A save loaded from the main
-- menu turns it off; a save loaded in game (the load menu, or tes3.loadGame while playing) turns it back on, and a new
-- game keeps it on. While it is on, every cell change fades out and in over the loading menu for about a second, even
-- into cells that are still in memory and need no loading.
--
-- This turns it off after every load and new game, so a door is as fast as the load behind it: Morrowind still shows
-- its loading bar when a cell really loads. Measured (door hops, Caius Cosades' House <-> Balmora): with the flag on
-- every hop took 1012-1121 ms; off, a real load takes ~300 ms and cached re-entries 20-34 ms.

-- Highest priority: set before other mods' loaded handlers run, so they see the state the game will play in.
event.register(tes3.event.loaded, function()
    if tes3.dataHandler.useCellTransitionFader then
        tes3.dataHandler.useCellTransitionFader = false
        mwse.log("[Cell Fader Fix] the cell transition fader was on after the load; turned it off")
    end
end, { priority = 1000000 })
