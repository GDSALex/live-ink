# live-ink

See the ink on a surface while it is being traced.

    python live_ink.py traces/s1 --ct https://.../PHerc0841/volumes/20250821151531-....zarr --model reader-v3.pth

Usually a surface is traced for hours, then flattened, rendered and read, and only then does one see whether there was writing on it or whether it had slipped to another
sheet. `live_ink.py` watches the folder where the tracer or VC3D saves the surface (tifxyz). Each time it is saved, it renders and reads only the places that are new or
have moved, and a page in the browser shows the ink on the papyrus a few seconds later.

![The surface grows and the letters come out](docs/growing.gif)

*The middle of a published surface of PHerc0841 (20260220213127), saved here in nine growing pieces, one every 27 seconds, to show how the page follows it. About five times the
real speed, on a processor without graphics card. PHerc0841 is not among the scrolls Reader V3 was trained on. Below is one with the real tracer.*

Once it has all been read it is the map one gets by the usual way (r = 0.96 away from the edges):

![live-ink and the published map](docs/published.png)

It needs no graphics card and changes nothing in the tracer: it only reads the surface's files, and never writes in their folder.

## Use

    pip install -r requirements.txt

and the weights of one of the public readers with the network of villa's `ink_9um`: [Reader V3](https://huggingface.co/domenicor046/reader-v3) or
[Argus V3](https://huggingface.co/ruiconte/argus-v3). The scan is read from its address, only the blocks that are needed.

`SURFACE` can be a tifxyz folder or the folder above, where the tracer leaves them; then it follows the one saved last. With
[long-growpatch](https://github.com/GDSALex/long-growpatch) that is the folder given in `--out` plus `.work`.

| option | |
|---|---|
| `--out FOLDER` | where `ink.tif` and `ct.tif` go each time everything is read: one pixel per voxel, on the grid of the surface. `SURFACE.ink` by default |
| `--level N` | level of the scan's pyramid. The readers want 8 to 9.4 µm, so 2 for a scan of 2.4 µm |
| `--surface-level N` | level the surface's coordinates are in: 2 if it was traced on a prediction made at L2, as those of the 2.4 µm scans |
| `--moved 1` | a place is read again when one of its nodes has moved this many voxels |
| `--layers` | `as-is` or `reversed`, to decide by hand which face is read |
| `--device`, `--batch` | graphics card if there is one, 4 windows at a time; without it, one at a time, about 3 GB of memory |
| `--once` | read the surface once, save the pictures and finish |

In the page, drag and use the wheel to move, double click to see everything again, and click on a place for its x, y, z in the scan, to go there in VC3D.

## What it takes care of

* **The grid grows on every side.** The same node changes its row and column at each save. It finds the shift between two versions, so what was already read stays.
* **Which face has the writing.** The readers see little or nothing with the layers in the wrong order. In a rolled papyrus the written face looks towards the
  middle, so the surface itself tells the order. In five published segments of four scrolls (PHerc0139, 0172, 0343P and 0814), read both ways where
  they have most ink, this order was each time the one that resembled the published ink map (r from 0.40 to 0.98, against -0.17 to 0.79 for the other).
  Close to the middle a small piece can look the other way, as the first one of the example above does. So it is asked again at each save, and when the surface does not
  say it well both faces are read on a few windows; if the answer changes, what was read is read again.
* **Which way up.** A surface grown from a point has its rows in any direction, often mirrored. The page turns it as the published segments are, with the axis of the scroll
  upright and the letters the right way round. Which end is up depends on how the scroll was scanned: there is a box for turning it over.
* **Files half way through a save**, and Windows, where a program cannot replace a file that another one has open: it reads them in one go and only after a change.

## With the real tracer

`vc_grow_seg_from_seed` started from one point of PHerc0841, on the published surface prediction, with `long-growpatch` saving every two generations. It took 187 seconds to grow
0.85 cm², and the pictures were up to date between 4 and 22 seconds after each save, with the tracer and the reader sharing the same computer (i7-14700F, no graphics card used):

![The tracer and the page](docs/tracer.gif)

The tracer gave a grid turned 73° and mirrored. The page shows it as the published segments are, and this is the same place in the ink map published with segment
20260220213127, from another surface of the same sheet and the same reader:

![Read while tracing, and published](docs/same_place.png)

## Related

[villa #3010](https://github.com/ScrollPrize/villa/pull/3010) by ChaseHendrick, not merged, shows a live preview inside VC3D of the part of an open segment that is on the
screen. live-ink is for what happens outside that window: it follows the files, so it works with a tracer that runs alone for hours and with any version of VC3D, and it keeps
the map of the whole surface. If you are correcting by hand in a VC3D that has that change, the preview there is more immediate.

## Limits

* It shows what the reader sees, with its mistakes. It is for deciding where to go on tracing, not for publishing a reading.
* A place is read when it is saved, so how fast one sees it depends on how often the tracer saves (`snapshot-interval` in its parameters).
* The face is not clear when the surface is almost perpendicular to the direction of the middle, or in fragments. Comparing both on a few windows is less safe, and when it is
  not sure it says so; there is a button for reading the other one.
* If the surface is flattened or its grid is made again, all of it is read again.

`python test_live_ink.py` checks it in about half a minute with a made-up scan and no downloads: a surface that grows, is corrected, is caught half saved and shrinks has to
give the same pictures, pixel by pixel, as reading each version from nothing.

MIT license. The network is the one of [villa](https://github.com/ScrollPrize/villa)'s `ink_9um`, rewritten for inference; the weights belong to their authors.
