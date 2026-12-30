# Frame film
One real frame replayed draw by draw, as one HTML file that opens from disk (picture / overdraw, stage times, vertex counts).

1. Capture (game closed): `OUT=/tmp/mge-sweep RDOC=1 SAVE=<save> HOUR=12 SETTLE=25 CAP=100 bash tools/sweep/sw.sh cap docks tools/framefilm/cap.arms`
   writes `C:\mgem\morrowind64\forge_frame_capture.rdc` (~3.8 GB). Copy it to `E:\claude-scratch\<dir>\docks.rdc` and wait for the copy.
2. Copy the `.py`/`.sh` files here to `<dir>`; `<dir>` is written in com.py, go.sh, list.py and the first line of each script.
3. `bash go.sh list.py 60` (events, textures), `bash go.sh sv.py 110` (counters: '6' triangles, '7' samples passed, '8' vertices, '12' pixels; and compute outputs).
4. Find each stage's event range in list.json (group draws by target; `tl.py` prints them with the draws that touch nothing) and put ranges and texture ids
   into `S` in film.py and `X` in film2.py.
5. `bash go.sh film.py 600`, `bash go.sh film2.py 300`, `python3 conv2.py` (~6 min: run detached).
6. In page.html update `G` (stage ms, from a normal run, never from the capture), `V` (vertices) and the text, then
   `python3 pack.py <dir> /mnt/c/mgem/film/docks.html`.

`nc.py` + `nb2.py`: what every draw is (mesh, texture, pipeline), and which show no pixel. `td.py`: per-event GPU time.
One RenderDoc replay at a time, and never during a timed game run: a forgotten replay made a run read 200 ms a frame (12-30).
