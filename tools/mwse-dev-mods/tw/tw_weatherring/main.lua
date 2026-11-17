-- Weather Control Ring — REWORKED INTO A TRANSITION TEST RIG (2026-08-30, for atmosphere S1)
--
-- Original by "tw": a ring you equip, that auto-unequips, that changes the weather for the current
-- region. `main.lua.orig-instant-switch` beside this file is the unmodified version.
--
-- ── WHY IT WAS EDITED ──────────────────────────────────────────────────────────────────────────
-- It changed the weather INSTANTLY, so it could not test the one thing the sky work needs tested.
-- Two separate reasons, and both had to be fixed:
--
--   1. The MCM option "Disable transitions for all weathers" (`enableOne`) was ON in the saved
--      config, and it called `weatherController:switchImmediate(i)` — which is literally
--      `switchWeather(i, 1.0)`: the transition starts already finished.
--   2. Even with that off, the mod only called `region:changeWeather(i)`, which does nothing but
--      write `region.currentWeatherIndex`. It does NOT start a transition; MW picks the change up
--      whenever it next re-evaluates the region, which is unpredictable and can be a long wait.
--
-- The fix for both is `weatherController:switchTransition(i)` — `switchWeather(i, 0.001)`, which
-- starts a REAL transition now and sets the region index itself.
--
-- ── HOW LONG A TRANSITION ACTUALLY TAKES ───────────────────────────────────────────────────────
-- `transitionScalar` runs 0 -> 1 at the target weather's `Transition Delta`, **in Hz, in REAL
-- time** — not game time, so the timescale does not touch it. Straight off this install's
-- Morrowind.ini:
--
--     Clear / Cloudy / Foggy / Overcast / Rain / Snow  .015  -> 66.7 s
--     Thunderstorm / Blizzard                          .030  -> 33.3 s
--     Ashstorm                                         .035  -> 28.6 s
--     Blight                                           .040  -> 25.0 s
--
-- The delta is read from the weather being transitioned TO. That is the knob TIMED mode overrides,
-- and it is restored the moment the run ends.
--
-- ── THE THREE MODES ────────────────────────────────────────────────────────────────────────────
--   MW       switchTransition, MW's own delta untouched. The honest case: this is what the game
--            does on its own, and it is what the host has to survive.
--   TIMED    switchTransition with the target's delta forced to 1/`timedSeconds`, restored on
--            finish. For stretching a run long enough to catch many host heartbeats, or squeezing
--            one short enough to watch in one breath.
--   INSTANT  switchImmediate — the original behaviour, KEPT ON PURPOSE as the negative control.
--            A test rig with no known-bad arm cannot tell "it walks" from "the log is broken":
--            INSTANT must produce a single frame with dt ~= 1.0, and if it does not, the
--            measurement is wrong before any conclusion about MW is drawn.
--   OBSERVE  not a mode you pick. Any transition MW starts BY ITSELF is measured the same way, with
--            nothing written. ⚠ This is the arm that matters most: a transition we asked for is not
--            evidence about the ones the game asks for, and those are the ones the player sees.
--
-- ── WHAT IT MEASURES ───────────────────────────────────────────────────────────────────────────
-- `dt-max` is the whole point: the largest single-FRAME jump in `transitionScalar` over the run.
-- A walk is ~0.0002 per frame at 60 fps and delta .015. A step is 1.0. That one number turns
-- "did it walk?" from an impression into a reading, and it is exactly what the host's own
-- `>> [forge-hb][atmos]` line has to agree with — same weather pair, same t, one log either side
-- of the IPC boundary.
--
-- The "Dump weather table" button prints all ten weathers' authored scalars at once
-- (cloudsMaxPercent, cloudsSpeed, windSpeed, landFog day/night, transitionDelta, cloud texture).
-- That is the measurement the atmosphere's fog and cloud phases need, and it is a keypress instead
-- of waiting for ten weathers to come around on their own.
--
-- Everything lands in MWSE.log as `[wthrring]`.
--
-- ── CONFIG (Data Files/MWSE/config/tw_weatherring.json), MCM "Weather Ring" ─────────────────────
--   mode          "MW" | "TIMED" | "INSTANT"        (also cycled from the ring's own menu)
--   timedSeconds  TIMED mode's target duration, real seconds
--   logIntervalTenths  tenths of a real second between progress lines during a run
--   giveRing      hand the player the ring once per save
--   keyAbort      panic key: end the run and put any overridden delta back. Default Numpad 8.
-- ⚠ Numpad 8 was chosen because everything else on the keypad is taken: MGE claims 0, 1, 4, + - * /
--   . and Scroll Lock; ControllerProbe took 1/2/3/5; WeatherProbe took 6 and 7. Check
--   renderprocess.cpp's GetAsyncKeyState block before moving it.

local ringId = "tw_weathercontrolring"

local defaults = {
    mode = "MW",
    timedSeconds = 60,
    logIntervalTenths = 10,   -- tenths of a real second; MCM sliders are integer-only
    giveRing = true,
    keyAbort = 0x48,   -- Numpad 8
    -- ── UNATTENDED RUN ──────────────────────────────────────────────────────────────────────
    -- The rig's own answer to "the harness runs MINIMIZED, so nobody can equip a ring".
    -- forge-perf-run.sh launches the game with no keyboard behind it, which is exactly the
    -- condition under which the interesting question — does a weather change WALK — could not be
    -- asked at all. With autoRun set, the whole sequence fires off the `loaded` event: dump the
    -- weather table, run the INSTANT control, then run the real transition, and log all of it.
    -- ⚠ OFF by default. It changes the weather without being asked, which is not something a mod
    -- should ever do to someone who is actually playing.
    autoRun = false,
    autoDelay = 10,     -- real seconds after load before the sequence starts (let the world settle)
    autoControl = 0,    -- INSTANT leg: the negative control, and it also parks a known start state
    autoTarget = 6,     -- MW leg: the measured one. 6 = Ashstorm — 28.6 s (short enough for a
                        -- harness run) and the widest row move in the host's table, mie 0.6 -> 10
                        -- with the aerosol tint leaving neutral, so a step would be unmissable.
}

local config = mwse.loadConfig("tw_weatherring", defaults)

local MODES = { "MW", "TIMED", "INSTANT" }

local function log(fmt, ...)
    mwse.log("[wthrring] " .. fmt, ...)
end

local function wctrl()
    return tes3.worldController and tes3.worldController.weatherController
end

-- Index-convention-agnostic on purpose: `wc.weathers` is documented as keyed by tes3.weather, but a
-- sol-bound C array can just as easily come back 1-based, and a rig that silently overrides the
-- wrong weather's delta is worse than one that does not run. Reading `w.index` off each object
-- cannot be wrong either way.
local function weathersByIndex()
    local wc = wctrl()
    if not wc then return nil end
    local out, n = {}, 0
    local function take(w)
        if w and w.index and not out[w.index] then
            out[w.index] = w
            n = n + 1
        end
    end
    -- pairs() first; it is convention-free and gets everything in one pass.
    pcall(function()
        for _, w in pairs(wc.weathers) do take(w) end
    end)
    -- Fallback for a binding that exposes the array without an iterator: probe BOTH conventions.
    -- Harmless when pairs() already worked, because `take` keys off w.index and refuses duplicates.
    if n < 10 then
        for i = 0, 10 do
            pcall(function() take(wc.weathers[i]) end)
        end
    end
    if n == 0 then return nil end
    return out
end

local function weatherName(w)
    return w and w.name or "?"
end

-- MW's OWN transition deltas, latched the first time the table is readable after a load and never
-- written to again. This is what makes the panic key a restore rather than a report: a run killed
-- by a load, a crash or an alt-F4 mid-override leaves a weather carrying a forced delta, and the
-- value it should go back to is not recoverable from anything still in memory at that point.
local mwDeltas = nil

local function latchDeltas(byIx)
    if mwDeltas or not byIx then return end
    mwDeltas = {}
    for i = 0, 9 do
        if byIx[i] then mwDeltas[i] = byIx[i].transitionDelta end
    end
    log("latched MW transition deltas for all ten weathers")
end

-- ── THE RUN ────────────────────────────────────────────────────────────────────────────────────
-- One at a time. `savedDelta` is non-nil exactly while a TIMED override is in force, which is what
-- makes restoring it a single unconditional check rather than a mode test that can drift.
local run = nil

-- Declared HERE rather than beside the sequence that sets it, because finish() reads it and finish()
-- is defined first. A `local` that a function cannot see is not an error in Lua — the name silently
-- resolves to a nil global — so the completion line would simply never print and nothing would say
-- why. The same trap is why the whole auto sequence sits ABOVE onLoaded rather than below it.
local autoFired = false

local function restoreDelta()
    if run and run.savedDelta and run.deltaWeather then
        run.deltaWeather.transitionDelta = run.savedDelta
        log("restored %s transitionDelta -> %.4f", weatherName(run.deltaWeather), run.savedDelta)
        run.savedDelta = nil
    end
end

local function finish(why)
    if not run then return end
    restoreDelta()
    local wc = wctrl()
    local elapsed = run.elapsed
    log("FINISH (%s) %s -> %s | mode=%s | %.1fs real (predicted %.1fs) | frames=%d"
        .. " | dt-max=%.5f at t=%.3f | dt-mean=%.5f | now=%s",
        why, run.fromName, run.toName, run.mode,
        elapsed, run.predicted, run.frames,
        run.maxStep, run.maxStepAt,
        (run.frames > 0) and (run.tSpan / run.frames) or 0,
        wc and weatherName(wc.currentWeather) or "?")
    -- ⚠ The verdict is printed, not inferred by the reader. A step and a walk differ by three
    -- orders of magnitude, so a threshold anywhere in the middle is unambiguous; 0.25 is a quarter
    -- of the whole transition in one frame, which nothing continuous can do.
    if run.maxStep >= 0.25 then
        log("       VERDICT: STEP — %.3f of the transition crossed in ONE frame.%s",
            run.maxStep,
            (run.mode == "INSTANT") and " Expected: INSTANT is the negative control." or
            " NOT expected for a transition mode; the host row will step with it.")
    else
        log("       VERDICT: WALK — largest single-frame move %.5f.", run.maxStep)
    end
    tes3.messageBox("Weather Ring: %s -> %s done in %.0fs (dt-max %.4f)",
        run.fromName, run.toName, elapsed, run.maxStep)
    local wasAutoTarget = (run.mode == "MW") and autoFired
    run = nil
    if wasAutoTarget then
        log("AUTO: sequence complete — compare against `>> [forge-hb][atmos]` in mgeHost64.log")
    end
end

local function logProgress(wc, tag)
    local cur, nx = wc.currentWeather, wc.nextWeather
    -- Deliberately the same field names the host prints on `>> [forge-hb][atmos]`, so the two logs
    -- lay side by side without translation. The client interpolates the cur/next authored scalars
    -- by exactly this `t` before shipping them, so `clouds`/`fog`/`wind` here are the two ENDS the
    -- host's single lane is walking between.
    -- ⚠ NO thunder / sunglare here, deliberately. MWSE does not bind
    -- `activeThunderFlashIntensity` or `smoothedSunglareVis` on tes3weatherController, so reading
    -- them yields nil and `or 0` would print a confident, permanent zero next to numbers that are
    -- real. The host already reports both off the wire on its own `[atmos]` line, which is where
    -- they are actually measured.
    log("%-4s %s -> %s t=%.4f | %.1fs/%.1fs | cur clouds=%.3f fog=%.2f/%.2f wind=%.2f"
        .. " | next clouds=%.3f fog=%.2f/%.2f wind=%.2f | sky=(%.3f %.3f %.3f) fog=(%.3f %.3f %.3f)"
        .. " | hoursLeft=%.2f",
        tag, weatherName(cur), weatherName(nx), wc.transitionScalar,
        run and run.elapsed or 0, run and run.predicted or 0,
        cur and cur.cloudsMaxPercent or 0, cur and cur.landFogDayDepth or 0,
        cur and cur.landFogNightDepth or 0, cur and cur.windSpeed or 0,
        nx and nx.cloudsMaxPercent or 0, nx and nx.landFogDayDepth or 0,
        nx and nx.landFogNightDepth or 0, nx and nx.windSpeed or 0,
        wc.currentSkyColor.r, wc.currentSkyColor.g, wc.currentSkyColor.b,
        wc.currentFogColor.r, wc.currentFogColor.g, wc.currentFogColor.b,
        wc.hoursRemaining or 0)
end

local function newRun(mode, from, to)
    return {
        mode = mode,
        fromName = weatherName(from),
        toName = weatherName(to),
        predicted = 0.0,
        elapsed = 0.0,
        frames = 0,
        maxStep = 0.0,
        maxStepAt = 0.0,
        tSpan = 0.0,
        lastT = nil,
        lastLog = os.clock(),
        savedDelta = nil,
        deltaWeather = nil,
    }
end

local function startRun(index, mode)
    local wc = wctrl()
    if not wc then return end
    if run then
        log("abandoning the run in progress before starting a new one")
        finish("superseded")
    end

    local byIx = weathersByIndex()
    latchDeltas(byIx)
    local target = byIx and byIx[index]
    if not target then
        log("ERROR: no weather object for index %d — nothing done", index)
        tes3.messageBox("Weather Ring: weather %d not found", index)
        return
    end

    -- ⚠ NEVER A SAME-WEATHER TRANSITION (2026-11-17). switchTransition(current) starts a real
    -- transition from a weather to ITSELF, and MW then draws BOTH cloud layers — the same texture,
    -- each scrolled on its own — so every capture's clouds came out doubled ("blurry, as if slightly
    -- offset double superimposed"; the log read `Clear(0)->Clear(0) t=0.42`). Already there: nothing
    -- to do. Mid-way to some OTHER weather: land on the target at once, cancelling that transition.
    if wc.currentWeather == target then
        if wc.nextWeather == nil then
            log("already %s — no transition started (a same-weather transition doubles the clouds)",
                weatherName(target))
            return
        end
        log("already %s with a transition to %s pending — landing immediately (no same-weather transition)",
            weatherName(target), weatherName(wc.nextWeather))
        wc:switchImmediate(index)
        return
    end

    run = newRun(mode, wc.currentWeather, target)

    if mode == "TIMED" then
        -- The delta is read off the weather being transitioned TO, so that is the one to override.
        local secs = math.max(1.0, config.timedSeconds)
        run.deltaWeather = target
        run.savedDelta = target.transitionDelta or 0.015
        target.transitionDelta = 1.0 / secs
        run.predicted = secs
        log("TIMED: %s transitionDelta %.4f -> %.4f (%.1fs)",
            run.toName, run.savedDelta, target.transitionDelta, secs)
    elseif mode == "INSTANT" then
        run.predicted = 0.0
    else
        local d = target.transitionDelta or 0.015
        run.predicted = (d > 0) and (1.0 / d) or 0.0
    end

    log("START %s -> %s | mode=%s | delta=%.4f | predicted %.1fs real"
        .. " | hour=%.2f | ⚠ the host's own row is `>> [forge-hb][atmos]` in mgeHost64.log",
        run.fromName, run.toName, mode, target.transitionDelta or 0, run.predicted,
        tes3.worldController.hour.value)

    if mode == "INSTANT" then
        wc:switchImmediate(index)
        -- Nothing to watch: the swap already happened. Recorded as a full step so the negative
        -- control produces the reading it is there to produce, rather than an empty run.
        run.maxStep, run.maxStepAt, run.frames, run.tSpan = 1.0, 1.0, 1, 1.0
        finish("immediate")
        return
    end

    wc:switchTransition(index)
    logProgress(wc, "t0")
end

local function onSimulate(e)
    local wc = wctrl()
    if not wc or not run then return end

    run.elapsed = run.elapsed + (e.delta or 0)

    local nx = wc.nextWeather
    if nx == nil then
        finish("nextWeather cleared")
        return
    end

    local t = wc.transitionScalar
    -- ⚠ Only FORWARD movement is measured. MW resets transitionScalar to 0 on the swap, and
    -- counting that as a jump would make every run report a huge negative step and every reader
    -- distrust the number. A backwards move means the run is over, and the branch above catches it
    -- on the following frame.
    if run.lastT then
        local d = t - run.lastT
        if d > 0 then
            run.tSpan = run.tSpan + d
            run.frames = run.frames + 1
            if d > run.maxStep then
                run.maxStep = d
                run.maxStepAt = t
            end
        end
    end
    run.lastT = t

    local now = os.clock()
    if (now - run.lastLog) >= math.max(0.1, config.logIntervalTenths / 10.0) then
        run.lastLog = now
        logProgress(wc, "run")
    end
end

-- ── THE WEATHER TABLE ──────────────────────────────────────────────────────────────────────────
-- All ten weathers' authored scalars in one go. This is the input the atmosphere's fog (S3) and
-- cloud (S4) phases need in order to state a coupling rule instead of inventing a constant, and it
-- is the same set the client ships on the weather wire.
local function dumpTable()
    local byIx = weathersByIndex()
    latchDeltas(byIx)
    if not byIx then
        log("weather table unavailable")
        return
    end
    log("── weather table (authored scalars, this install's Morrowind.ini) ──")
    log("  ix name          clouds%%  cloudSpd  wind   fogDay  fogNight  delta   secs   cloudTexture")
    for i = 0, 9 do
        local w = byIx[i]
        if w then
            local d = w.transitionDelta or 0
            log("  %2d %-12s %7.3f  %8.3f  %5.2f  %6.3f  %8.3f  %.4f  %5.1f  %s",
                i, w.name or "?", w.cloudsMaxPercent or 0, w.cloudsSpeed or 0,
                w.windSpeed or 0, w.landFogDayDepth or 0, w.landFogNightDepth or 0,
                d, (d > 0) and (1.0 / d) or 0, w.cloudTexture or "(none)")
        else
            log("  %2d (absent)", i)
        end
    end
    tes3.messageBox("Weather Ring: table dumped to MWSE.log")
end

-- ── THE MENU ───────────────────────────────────────────────────────────────────────────────────
-- Mode lives in the menu rather than behind a hotkey so the mode in force is visible at the moment
-- of choosing, which is when getting it wrong costs a whole run.
local showMenu

local function cycleMode()
    local at = 1
    for i, m in ipairs(MODES) do if m == config.mode then at = i end end
    config.mode = MODES[(at % #MODES) + 1]
    mwse.saveConfig("tw_weatherring", config)
    log("mode -> %s", config.mode)
end

showMenu = function()
    local wc = wctrl()
    local names = {}
    local byIx = weathersByIndex()
    for i = 0, 9 do
        names[#names + 1] = byIx and byIx[i] and byIx[i].name or ("weather " .. i)
    end
    local nButtons = #names
    local iRandom, iMode, iDump = nButtons + 1, nButtons + 2, nButtons + 3
    names[iRandom] = "Random"
    names[iMode] = string.format("Mode: %s%s", config.mode,
        (config.mode == "TIMED") and string.format(" (%ds)", config.timedSeconds) or "")
    names[iDump] = "Dump weather table"
    names[nButtons + 4] = "Cancel"

    tes3.messageBox{
        message = string.format("Weather — now %s, mode %s",
            wc and weatherName(wc.currentWeather) or "?", config.mode),
        buttons = names,
        callback = function(e)
            local b = e.button + 1   -- callback is 0-based
            if b <= nButtons then
                startRun(b - 1, config.mode)
            elseif b == iRandom then
                local region = tes3.getRegion()
                if region then
                    region:randomizeWeather()
                    startRun(region.weather.index, config.mode)
                end
            elseif b == iMode then
                cycleMode()
                -- A frame's delay: reopening a messageBox from inside its own callback runs while
                -- MW is still tearing the first one down.
                timer.frame.delayOneFrame(showMenu)
            elseif b == iDump then
                dumpTable()
            end
        end
    }
end

local function onEquipped(e)
    if e.item.id ~= ringId then return end
    showMenu()
    timer.frame.delayOneFrame(function() tes3.mobilePlayer:unequip({ item = ringId }) end)
end

local function onKeyDown(e)
    if e.keyCode ~= config.keyAbort then return end
    if run then
        log("ABORT by hotkey")
        finish("aborted")
    else
        -- Not a no-op: a run killed by a load, a crash or an alt-F4 mid-override leaves a weather
        -- carrying a forced delta with nothing left to put it back. This is the way home, and it
        -- restores rather than reporting — a report would leave the rig lying about MW's pacing on
        -- every subsequent run.
        local byIx = weathersByIndex()
        latchDeltas(byIx)
        local fixed = 0
        if byIx and mwDeltas then
            for i = 0, 9 do
                local w = byIx[i]
                if w and mwDeltas[i] and w.transitionDelta ~= mwDeltas[i] then
                    log("  %2d %-12s delta %.4f -> %.4f (restored)",
                        i, w.name or "?", w.transitionDelta or 0, mwDeltas[i])
                    w.transitionDelta = mwDeltas[i]
                    fixed = fixed + 1
                end
            end
        end
        log("no run in progress — %d overridden delta(s) restored", fixed)
        tes3.messageBox("Weather Ring: no run; %d delta(s) restored", fixed)
    end
end

-- ── THE UNATTENDED SEQUENCE ────────────────────────────────────────────────────────────────────
-- ⚠ The two legs are in this order deliberately. The INSTANT control runs FIRST, so if the
-- measurement itself is broken the log says so before the real transition is spent — and it doubles
-- as a reset to a known starting weather, which the measured leg needs and a minimized run cannot
-- otherwise arrange.
local function autoStep2()
    log("AUTO: leg 2/2 — the measured transition (MW pacing)")
    startRun(config.autoTarget, "MW")
end

local function autoSequence()
    local wc = wctrl()
    if not wc then
        log("AUTO: no weather controller — nothing to do")
        return
    end
    log("AUTO: sequence begins. control=%d target=%d — expect leg 1 to read STEP and leg 2 to WALK",
        config.autoControl, config.autoTarget)
    dumpTable()
    log("AUTO: leg 1/2 — the INSTANT negative control")
    startRun(config.autoControl, "INSTANT")
    -- A gap, not a chain: switchImmediate lands the swap inside MW's own update, and starting the
    -- next transition in the same frame would measure the tail of the first one.
    timer.start{ type = timer.real, duration = 4, callback = autoStep2 }
end

-- ── HOUSEKEEPING ───────────────────────────────────────────────────────────────────────────────
local function setDoOnce(ref, v)
    local d = ref.data
    d.ringId = d.ringId or {}
    d.ringId.doOnce = v
end

local function getDoOnce(ref)
    local d = ref.data
    return d.ringId and d.ringId.doOnce
end

local function onLoaded()
    -- ⚠ NEITHER the run NOR the delta latch survives a load. MW rebuilds the Weather objects from
    -- Morrowind.ini, so any override from before the load is already gone and a cached delta
    -- describes objects that no longer exist — writing either back would be restoring a value onto
    -- something that never had it.
    run = nil
    mwDeltas = nil
    -- ⚠ tes3.player, NOT e.reference. The `loaded` event data has no `reference` field (it carries
    -- filename / newGame / quickload only), so the original mod's `getDoOnce(e.reference)` indexed
    -- a nil. The per-save flag belongs on the player anyway, which is what it was reaching for.
    local player = tes3.player
    if config.giveRing and player and getDoOnce(player) ~= true then
        setDoOnce(player, true)
        mwscript.addItem({ reference = tes3.player, item = ringId, count = 1 })
        tes3.messageBox("You have been given the Weather ring")
    end
    log("armed: mode=%s timedSeconds=%d logInterval=%.1fs abortKey=0x%02X autoRun=%s",
        config.mode, config.timedSeconds, config.logIntervalTenths / 10.0, config.keyAbort,
        tostring(config.autoRun))
    -- Once per launch, not once per load: a reload part-way through a sequence would restart it and
    -- the log would carry two interleaved runs claiming to be one.
    if config.autoRun and not autoFired then
        autoFired = true
        log("AUTO: armed — sequence in %.0fs", config.autoDelay)
        timer.start{ type = timer.real, duration = math.max(1, config.autoDelay),
                     callback = autoSequence }
    end
end

-- ⚠ THE RIG DOES NOT NEED THE RING. Any transition MW starts on its own — the ordinary weather
-- cycle, a script, a region change — is measured exactly the same way. That matters more than the
-- convenience: the ring's transitions are ones we asked for, and the question the sky work has to
-- answer is whether the ones the GAME asks for walk. Nothing is written here; it only watches.
--
-- Our own switchTransition fires this event too, and `run` is already built by then, so the guard
-- below is what keeps the ring's runs from being reclassified as observed ones.
local function onTransitionStarted(e)
    if run then return end
    local wc = wctrl()
    if not wc then return end
    local to = e.to or wc.nextWeather
    run = newRun("OBSERVE", e.from or wc.currentWeather, to)
    local d = to and to.transitionDelta or 0
    run.predicted = (d > 0) and (1.0 / d) or 0.0
    log("START %s -> %s | mode=OBSERVE (MW started this one) | delta=%.4f | predicted %.1fs real"
        .. " | hour=%.2f", run.fromName, run.toName, d, run.predicted,
        tes3.worldController.hour.value)
    logProgress(wc, "t0")
end

local function onTransitionFinished(e)
    if run then finish("weatherTransitionFinished") end
end

local function onWeatherChangedImmediate(e)
    -- MW can pre-empt a transition with an immediate switch (fast travel, rest, a script). The
    -- finish event does NOT fire in that case, so without this the run would hang until the next
    -- one superseded it and the log would blame the wrong thing.
    if run and run.mode ~= "INSTANT" then finish("pre-empted by immediate switch") end
end

local function registerModConfig()
    local template = mwse.mcm.createTemplate("Weather Ring")
    template:saveOnClose("tw_weatherring", config)
    template:register()

    local page = template:createPage({ label = "Transition Test Rig" })
    page:createDropdown({
        label = "Transition mode",
        description = "MW = the game's own transition (25-67 real seconds, set by the target"
            .. " weather's Transition Delta).\n"
            .. "TIMED = the same transition stretched or squeezed to 'Timed duration'.\n"
            .. "INSTANT = the original switchImmediate behaviour, kept as the NEGATIVE CONTROL:"
            .. " it must report dt-max 1.0, and if it does not, the measurement is broken.",
        options = {
            { label = "MW (the game's own pacing)", value = "MW" },
            { label = "TIMED (forced duration)", value = "TIMED" },
            { label = "INSTANT (negative control)", value = "INSTANT" },
        },
        variable = mwse.mcm.createTableVariable{ id = "mode", table = config },
    })
    page:createSlider({
        label = "Timed duration (real seconds)",
        description = "TIMED mode only. Overrides the target weather's Transition Delta to 1/this"
            .. " for the run, and restores it on finish.",
        min = 5, max = 300, step = 1, jump = 10,
        variable = mwse.mcm.createTableVariable{ id = "timedSeconds", table = config },
    })
    page:createSlider({
        label = "Log interval (tenths of a real second)",
        description = "Seconds between progress lines in MWSE.log during a run.",
        min = 1, max = 50, step = 1, jump = 5,
        variable = mwse.mcm.createTableVariable{ id = "logIntervalTenths", table = config },
    })
    page:createYesNoButton({
        label = "Give the ring on load",
        description = "Hands the player the ring once per save.",
        variable = mwse.mcm.createTableVariable{ id = "giveRing", table = config },
    })
end

event.register("modConfigReady", registerModConfig)
event.register(tes3.event.equipped, onEquipped)
event.register("loaded", onLoaded)
event.register("simulate", onSimulate)
event.register("keyDown", onKeyDown)
event.register("weatherTransitionStarted", onTransitionStarted)
event.register("weatherTransitionFinished", onTransitionFinished)
event.register("weatherChangedImmediate", onWeatherChangedImmediate)

mwse.log("[wthrring] Weather Control Ring (transition test rig) loaded.")
