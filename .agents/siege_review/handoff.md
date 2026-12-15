# Siege of Santa Clara: independent accuracy review

**VERDICT: APPROVE.** Nothing REQUIRED blocks it. Five nice-to-have items are listed at the end.

All checks below ran on pure MuJoCo 4.1.0 inside gndm-dev, loading `sim/mjcf/scenes/siege_of_santa_clara.xml` directly. I did not run any robot simulation, so the robot smoke-test claim is **not independently verified**.

Scripts are in this folder: `osm_check.py`, `geom_check.py`, `spawn_check.py`, `mesh_check.py`, `phys_check.py`, `misc_check.py`, `render*.py`. My own projection of the polygons is in `my_polys.json`.

## 1. Exterior geometry

### Spec checked against raw OSM
I wrote my own WGS84 geodetic → ECEF → ENU conversion.
- **Origin:** I recomputed it as the midpoint of the vertex-mean centroids of ways 543998399 and 1053138344. Result: 37.37178739, -121.96721476, which matches the spec.

| OSM way | Tags | Vertices | Area (m²) | Max vertex difference from spec |
|---|---|---|---|---|
| 543998399 | name=NVIDIA Endeavor, height=22, levels=3 | 16 | 26,504.7 | 0.006 m |
| 1053138344 | name=NVIDIA Voyager | 10 | 25,384.0 | 0.005 m |
| 788287633 | building:part=roof, layer=1 | 20 | 29,160.3 | 0.007 m |
| 1041619428 | building=roof, layer=1 (trellis) | 6 | 4,318.1 | 0.006 m |

Centroids match the spec: Endeavor (-3.53, -126.60), Voyager (-5.66, 107.82). Voyager is north and Endeavor south, as in reality.

### Compiled model checked against OSM
**Roof meshes**
- Endeavor: projected up-facing area is 26,505.3 m² against OSM 26,504.7.
- Voyager: projected up-facing area is 29,159.5 m² against OSM 29,160.3.
- No roof vertex lies more than 5 cm outside its outline.
- Every OSM vertex has a mesh vertex within 0.007 m.

**Heights**
- Endeavor: maximum 21.956 m against a source figure of 72 ft (21.95 m). The eave edge sits at 12.0–12.5 m.
- Voyager: maximum 20.739 m against a source figure of 68 ft (20.73 m). The eave edge sits at 11.58–12.1 m.

**Skylights:** the meshes have exactly 245 (Endeavor) and 260 (Voyager) triangles. All are inside their outlines.

**Wall mullions**
- Voyager: 165 mullions, 0.000–0.005 m from the OSM enclosure.
- Endeavor: 163 mullions, 5.331–5.344 m inside the OSM outline. This matches the claimed 5.34 m inset, which is labelled ESTIMATED.

**Trellis**
- 3 columns and 22 tiles.
- Tile tops are at 21.34 m (70 ft).
- Tile plan area is 4,175 m² (OSM 4,318). That is 96.7%: a 1.5% linear inset plus small slivers that were dropped.
- The column bases sit on the spec's ESTIMATED positions. The bodies are offset 1.44 m because the columns lean outward by 8°.

**Distances**
- Voyager's south corner to Endeavor's outline: 38.18 m. The spec and README give 38.4 m, measured to the line of the NE face; the difference is consistent with that.
- Trellis to Voyager: 15.14 m (spec 15.1).

**Public sources.** I checked Metropolis directly. It says:
- the trellis is 70 ft tall with a 240 ft wide canopy;
- it "shades the southeastern side of Voyager" and "spans the plaza between the buildings";
- two "tree houses" float beneath it;
- the main entrance and tallest glass are on Voyager's SE side.

The model matches all of these: the canopy sits in the park off Voyager's SE side, and `spawn_voyager` and the main door are at the south corner.

**Preview images**
- `00`–`04` are consistent with the geometry above: white faceted roofs with triangular skylights, sloped glass over a soffit, and the dark PV trellis in the park.
- In my own eye-level render, Endeavor's NE face shows ground-storey glass, a sloped upper curtainwall, and the roof and soffit above.

## 2. Interiors and data centers

### Both data centers exist and are coherent
I checked the code and top-down and perspective renders.

**Layout**
- Each hall is 17 × 22 m.
- 4 rows of 8 racks (64 `lev_rack` in total).
- Fronts face each other across cold aisles A–B and C–D. Backs face each other across hot aisle B–C. I checked this geometrically: each aisle is 1.2 m wide.

**Equipment**
- Cooling: a containment roof over each aisle and a hot-aisle chimney that ends below the ceiling (5.56 m under a 5.75 m wall top in Endeavor; 4.66 m under 4.85 m in Voyager).
- 6 CRAH units, 8 PDUs and cable trays.
- Voyager adds coolant loops and 2 CDUs.
- A NOC with a glass wall, a hand door, a video wall and desks.

**Entrance and access**
- Each hall has a kick-door entrance on its host wall:
  - Endeavor: the NE face of the opaque core, hinge at (5.3, -112.8).
  - Voyager: the W face of the mountain podium, hinge at (-28.7, 108.7).
- Inside the door: a 2.2 m vestibule, then a ramp rising 0.15 m over 1.2 m (7.1°) onto the 0.15 m raised floor.
- Doors reuse the obstacle-course geometry: a 1.6 × 2.15 m opening with 1.44 / 1.50 m leaves.
- Rays from the outside of each DC door run 58–97 m (Endeavor) and 54 m (Voyager) before hitting anything.

### Traversal
**Stairs**
- 0.15 m rise and 0.32 m tread throughout.
- Endeavor: 41 steps at 0.149 m to the 6.1 m ring.
- Voyager: 35 steps at 0.149 m to 5.2 m, then 17 + 17 steps at 0.153 m to 7.8 m and 10.4 m.
- Stair runs fit their terraces: 5.44 m run against terrace depths of 8.1 m and 6.9 m.
- Rail gaps are cut at every stair top and bridge landing.

**Interior spaces**
- The Endeavor core has a NE kick door into the DC and an SE hand door into the core lab.
- The Voyager podium has a W kick door into the DC and an SE hand door into the chip lab.
- No sealed rooms were found. The only exception is that the hot and cold aisles are closed at both ends by breakable static glass panes, which is containment by design.

**All 9 spawns are on valid floors**
| Spawn | Floor | Nearest obstacle |
|---|---|---|
| endeavor, defenders, voyager | `floor_finish` at 0.008 m | 6.9–8.1 m |
| endeavor-upper | `endeavor_l2slab` at 6.1 m | — |
| endeavor-datacenter | `endeavor_raised_floor` at 0.15 m | 1.68 m (CRAH grille) |
| voyager-datacenter | `voyager_raised_floor` at 0.15 m | 1.68 m (CRAH grille) |
| summit | `voyager_mtn_tierC` at 10.4 m | 5.1 m |
| plaza, attackers | `park_lawn` | ≥ 10 m |

Headroom is at least 4.65 m at every spawn.

## 3. Physics and integrity

**Model**
- 232 bodies, 4,071 geoms, 201 welds (all on `lev_*` free bodies), 19 hinge doors (11 hand, 8 kick).
- Every collidable mesh is convex (volume equals hull volume).
- The large non-convex meshes (roofs, roads, context buildings, footbridge) have contype and conaffinity set to 0, so convex-hull collision cannot cause blow-ups.

**Initial contacts:** at t=0 there are 12. All are the 3 movable plaza crates resting on the floor at a distance of 0. No welded prop or door touches anything (PROP_GAP works).

**10 s settle (5,000 steps)**
- Worst welded drift: 1.97 µm (the claim of about 2 µm is confirmed).
- Every door hinge stays at 0.0 rad.
- Maximum qvel is 6e-10.
- qfrc_applied = 0 and xfrc_applied = 0. No NaN values.

**Performance:** 1,812 steps/s for the raw model, 3.6× real time.

**Levolution test**
- After 1 column was destroyed, the trellis group was not released. After 2, it was.
- Tile mean height fell from 21.14 m to 16.8, 5.0, 3.0, 2.0 and 1.97 m over 6 s. Final heights ranged from 0.20 to 7.86 m; the highest tiles rest on the tree-house caps.
- The third column was destroyed by the impact of falling tiles (302 kN), which is physical.
- One rack was released: its weld turned off.
- I shattered pane `lev_glass_0531`. A ray that hit it at 0.98 m afterwards passed through to the next pane at 5.95 m.
- No body fell below ground, and qfrc and xfrc stayed at 0.

**Objects outside the building outlines:** all intentional. They are trees and crowns, the tree houses, cover barriers, plaza crates, trellis columns and tiles, and visual-only meshes. Nothing interior was misplaced outside.

## 4. README
- Every number I could check matches the model:
  - areas, vertex error, mullion offsets, tile area and gap;
  - 245 / 260 skylights and the 5.34 m inset;
  - 564 / 38 / 74 / 64 destructibles;
  - 11 + 8 doors, 4,071 geoms and 201 welds;
  - the settle and Levolution results.
- MEASURED, SOURCED, ESTIMATED and INFERRED are separated clearly. The README states plainly that the data centers are a gameplay invention.
- OSM ODbL attribution appears in the README, the generator docstring, the spec and the overlay image.

## REQUIRED fixes
None.

## Nice-to-have
1. **README, SOURCED list:** "Trellis … 3 columns" should say *(weak source: designer portfolio)*, as the spec does.
2. **README, SOURCED storeys:** "Voyager has 3 storeys" could add that the model has only one full upper floor, the L2 ring at 5.2 m. The third level appears only as the mountain mezzanine and summit, so the model does not contain a full L3. This is already implied under INFERRED, but it is easy to misread.
3. **`generate_santa_clara.py`, `add_ring_floor`:** the outer edge of the ring slab is offset 0.45 m outside the wall line. On Voyager (L2 at 5.2 m) the sloped glass has leaned out only about 0.13 m at that height, so the slab sticks out about 0.32 m through the curtainwall. On Endeavor the overhang is about 0.08 m. The fix is to offset by `(z - GLASS_H - 0.12) * tan(CW_TILT)`. This is cosmetic only.
4. **Data center aisles:** the aisle-end "sliding doors" are static breakable panes, so the hot and cold aisles cannot be entered unless the glass is shot. Hinged or sliding doors, or one open end per aisle, would make the aisles playable.
5. **Robot smoke tests (9 spawns):** not re-run here, because the rules forbid running robot sims during this review. They should be re-run once the other robot-sim agent is idle.

Scratch render images (`img/`, 3.5 MB) were inspected and then deleted. Re-run `render.py`, `render2.py` or `render3.py` to regenerate them.
