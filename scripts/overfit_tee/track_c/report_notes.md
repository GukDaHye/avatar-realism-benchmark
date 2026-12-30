# Track C, Phase 2 (Gate 2): GNM overfit tee template + static NVIDIA Warp XPBD

Builder report: measurements and observed flaws. No verdict.

A 2D sewing pattern (front, back, two set-in sleeves, neck rib) is built from the photo's length, print scale and hem ratio. Its welded quad grids are dropped on the GNM body by our own XPBD solver in Warp (64 substeps x 24 iterations, two grid levels). The pattern coordinates are the UV layout, so the print is not distorted by unwrapping.

## Numbers

{{TABLE}}

Contract checks that did not return true: {{MISSED}}

`temp_input_residuals` counts the live files of every running conversion, so `/verify` for the reported numbers ran while no conversion was staged.

## Mode 1 and Mode 2

{{STAGES}}

{{INCREMENT}}

- Mode 1 opened only the front photo set and the inferred back; the list is in `mode1/inputs_read.json`. An audit hook on `open()` raises for back-photo paths, and the staged metadata has the back section removed.
- Mode 2 also uses the hem and chest width of the back photo, so its geometry differs slightly from Mode 1. Texture is not the only difference.

## Choices that are not free physics

- **Chest air gap:** a collider pad of 12.5 mm over the front of the bust holds the cloth away. Without it the jersey rests on the bust at 4.8 mm p50 (coarse development run), and the 14 mm target is missed. Waist, back and cuff have no pad.
- **Collar and shoulders:** no vertex is pinned; friction and contact carry the shirt. During the whole run collar and shoulders are averaged with their mirror image, otherwise the shirt creeps sideways (2.2 / 7.1 cm drop shoulder in an early run).
- **Print:** the printed cloth bends 8 times stiffer than the plain jersey, so that no fold swallows a letter.
- **Folds:** small ripples are seeded in the start shape, except under the print.
- **Pattern width:** the photo's chest/length ratio of 0.59 would give a chest girth too tight for this body. Length and print scale follow the photo; width is graded up (0.62 m half chest at 0.655 m length). Compare the worn front view with the photo ratios in the table.
- **Inside of the cloth:** `clear_skin` moved a few fold faces at the armpits to keep 3.2 mm clearance on both faces of the 1.4 mm cloth (`dense_clearance` in `convert.json`).

## Observed flaws and limits

- **Cloth is not fully at rest.** At the end the fastest 1 % of vertices still move 9 to 10 cm/s, mostly free sleeve and hem cloth. Two runs of the same input differ by up to about 5 cm at single vertices (parallel GPU summation order), so sleeves and folds differ slightly between runs and modes. A mode-to-mode difference in drape is therefore not evidence about the second photo.
- **Broad folds.** Vertical folds are few and wide, one of them runs up the front centre. Fine jersey wrinkles are missing; the back is calm.
- **Sleeve and armpit.** The under-sleeve seam folds into a small sharp tuck at one or both armpits.
- **Worn width.** The worn silhouette is wider than the flat photo (span and chest rows in the table).
- **Local strain.** A few edges at the underarm corner reach about 30 to 45 % stretch, while p99 stays below 5 %.
- **Lettering.** The diagonal starts near the left shoulder and turns away from a 45 degree viewer, so "sleep" is strongly foreshortened there. The hairlines of "y" have small gaps that were already in the Gate 1 image.
- **GLB size** is below the 2 to 4 MB target range: 26,960 triangles and five embedded textures need no more. Nothing was padded.
- **Timings** were taken with other projects active on the GPU and vary by tens of percent between runs (warm 36 to 71 s over four conversions). R3F frame times also vary between runs.
- **`isolation_clean` is false because of one empty file, `/home/higgs/=4.49.0`** (created 16:39; the name looks like an unquoted `package>=4.49.0` in a shell). No Track C command contains it, and it was left in place. Earlier on this day Track C itself had created `~/.config/blender`, `~/.cache/thumbnails` and `~/.cache/warp` by calling Blender and Warp without `.env`; those were identified and removed before the reported runs.
- **The cuff air gap p50 is unstable.** A cuff rests on top of the arm (p10 about 4 mm) and hangs open below (p90 about 90 mm), so the median jumps with small changes in the drape: 29 to 80 mm across runs.

## Files

- `final_glbs/track_c_mode{1,2}.glb`, `.blend`, `_settled.npz` (mesh, pattern, rest lengths, bending factors, anchor mask for Phase 2.5)
- `mode{1,2}/metrics.json`, `contact_sheet.png`, `renders/`, `convert.json`, `inputs_read.json`, `lettering.json`
- `license_audit_track_c.json`, `r3f_timing_3x.json`
