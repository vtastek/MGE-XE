# Frame film
One real frame replayed draw by draw, as one HTML file that opens from disk (picture / overdraw, stage times, vertex counts).

1. Capture (game closed): `OUT=/tmp/mge-sweep RDOC=1 SAVE=<save> HOUR=12 SETTLE=25 CAP=100 bash tools/sweep/sw.sh cap docks tools/framefilm/cap.arms`
   writes `C:\mgem\morrowind64\forge_frame_capture.rdc`. com.py reads it there: no new capture until the film is finished.
2. Copy the `.py`/`.sh` files here to a scratch dir and put that dir in com.py, go.sh and the first line of the scripts.
3. `bash go.sh all.py 110`: list.json (events, targets, textures) and cnt.json (per event: 't' GPU ms, '6' triangles, '7' samples, '8' vertices, '12' pixels).
4. Everything about the stages is in stages.py: event ranges and pictures `S`, real times `MS` (a normal run through tools/sweep/rr.sh, never the capture),
   the time bar `BAR`, the vertex chart `VERTS`. `python3 stages.py` prints the stages and their ms.
5. `bash go.sh film.py 1500` (~4 min, detached), `python3 conv2.py`, `python3 sheet.py` (contact sheet: look at it). A picture badly exposed: change `S`,
   name the stage in only.txt, `bash go.sh patch.py 110`, conv2 again.
6. Texts are in page.html (`I`, headline, "Since the last film"); `python3 pack.py <dir> /mnt/c/mgem/film/docks.html`.

Batch cost: timing each draw alone drains the card (draws summed to 162 ms in a 20 ms frame), so stages.py takes off what an empty draw reads
in that stage and scales the rest to the stage's real ms. An estimate; the page says so.

`nc.py` + `nb2.py`: what every draw is (mesh, texture, pipeline), and which show no pixel. `td.py`: per-event GPU time.
One RenderDoc replay at a time, and never during a timed game run: a forgotten replay made a run read 200 ms a frame (12-30).

RenderDoc 1.46 crashed opening a capture with the mirror's near cut on; 1.47 opens it. go.sh runs under cdb, so a crash leaves a stack, not a window.
