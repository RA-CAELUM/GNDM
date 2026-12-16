# NVIDIA Santa Clara HQ: exterior geometry spec (Endeavor and Voyager)

Machine-readable version: `nvidia_hq_exterior_spec.json`. Raw OSM extract: `osm_nvidia_hq.json`.

Map data © OpenStreetMap contributors, available under the Open Database License (ODbL 1.0), https://www.openstreetmap.org/copyright.
Snapshot: Overpass API, osm_base 2026-12-15T04:04Z.

Provenance tags:
- **MEASURED**: computed from OSM geometry in this frame.
- **SOURCED**: a published figure; the URL is given.
- **ESTIMATED**: inferred, with the reasoning given.

## Frame
- Origin: lat **37.3717874**, lon **-121.9672148**. This is the midpoint of the vertex-mean centroids of OSM ways 543998399 (Endeavor) and 1053138344 (Voyager).
- Projection: exact WGS84 local tangent plane (geodetic to ECEF to ENU at the origin). Axes: x = east, y = north, z = up, in metres; z = 0 is grade.
- Bearings are in degrees clockwise from true north. Polygons are CCW with no repeated closing vertex.
- pyproj was not available on the host. The ENU transform is exact and needs no approximation.

## Key dimensions

| Item | Value | Provenance |
|---|---|---|
| Endeavor footprint (OSM outline) | 26,505 m² = 285,294 ft². Truncated equilateral triangle: long sides 160–161.5 m (≈530 ft) on the W, SE and NE faces; chamfers 49–51 m. Area centroid (-3.5, -126.6). | MEASURED (way 543998399) |
| Endeavor published area | 500,000 ft² gross, "250,000 ft² floor plan", 2 storeys. The OSM outline is about 14% larger than one floor plate, so it is probably the roof/soffit outline. | SOURCED: [Enclos](https://enclos.com/?p=1135), [Gensler](https://gensler.com/projects/nvidia), [Archpaper](https://www.archpaper.com/?p=237451) |
| Endeavor storeys | 2 above grade, plus 2 levels of underground parking (~1,500 stalls). The OSM tag `building:levels=3` disagrees with this. | SOURCED: Archpaper, Enclos, [Metropolis](https://metropolismag.com/projects/nvidia-new-tech-campus/) |
| Endeavor height | 72 ft = 21.9 m (Enclos; OSM `height=22`). Archpaper says it "topped out at 50 feet" (15.2 m). Modelled as eave ~12 m and peak 21.9 m. | SOURCED; the split between eave and peak is ESTIMATED |
| Endeavor floor-to-floor | L1 to L2 ~6.1 m; garage levels ~3.4 m | ESTIMATED |
| Endeavor roof | Undulating, faceted steel roof on an equilateral-triangle grid, with columns at the vertices. **245** triangular skylights. White. | SOURCED: Archpaper, Metropolis |
| Endeavor facade | Sloped unitized curtainwall (12 × 4 ft cassettes): 57,000 ft² sloped curtainwall, 48,000 ft² soffit, 123,000 ft² facade in total. No slope angle is published; ~15° is used for the game. | SOURCED: Enclos; the angle is ESTIMATED |
| Voyager footprint (enclosure) | 25,384 m² = 273,231 ft². Irregular hexagon / truncated triangle: W 129 m, NE 128 m, SE 107 m, E 85 m, SW 86 m, NW 63 m. Area centroid (-5.7, 107.8). | MEASURED (way 1053138344) |
| Voyager roof outline | 29,160 m², overhanging the walls by about 4–15 m | MEASURED (building:part=roof, way 788287633) |
| Voyager published area | 750,000 ft² gross. Devcon gives 525,000 ft² above-grade office plus a 540,000 ft² 2-level garage. 270k ft² per garage level is about the same as the footprint. | SOURCED: [Enclos Voyager](https://enclos.com/project/nvidia-voyager/), [IMEG](https://www.imegcorp.com/?p=11982), [Devcon](https://www.devcon-const.com/projects-home/endeavor-campus) |
| Voyager storeys | 3 plus mezzanines (IMEG, Metropolis, Devcon). Enclos says "4-story"; TechCrunch (2018, before construction) said 2. | SOURCED (conflicting) |
| Voyager height | Max 68 ft = 20.7 m (Enclos). The roof undulates by 30 ft = 9.1 m, and columns are up to 60 ft (AISC IDEAS² 2024, from search snippets; the page now returns 404). This puts the roof low point at ~38 ft = 11.6 m. | SOURCED and secondary; the low point is ESTIMATED |
| Voyager roof | Vaulted, faceted truss roof over the whole building. **260** triangular skylights. 90-ft central atrium span. White. | SOURCED: IMEG, Devcon |
| Triangle module | One building uses 70 ft (21.3 m) spans and the other 72 ft (21.9 m). AISC gives Voyager a 70-ft grid, which implies Endeavor is 72 ft. | SOURCED, but ambiguous |
| Skylight total | 245 + 260 = 505, against Fortune's 511 for the whole campus | SOURCED: [Fortune](https://fortune.com/2025/08/19/nvidia-hq-triangles-symbolism-history-graphics/) |
| Voyager facade | Sloped faceted glass curtain wall, 14 × 4 ft cassettes, 170,000 ft². The main entrance has 7 × 13 ft vertical units and the tallest glass, on the SE side. | SOURCED: Enclos, Metropolis |
| Voyager "mountain" | Terraced central volume: "basecamp" at L1, labs on the levels above, and Shannon's bar at the summit. Its back works as an amphitheatre. Placed at the footprint centroid with r ≈ 40 m. | SOURCED description; position ESTIMATED |
| Trellis / canopy | OSM building=roof hexagon (way 1041619428): 4,318 m², a truncated triangle with sides ~63.5 m and ~21.5 m. Its **perpendicular width is 73.7 m = 242 ft**, which matches the published 240 ft. Centroid (47.0, -13.6), in the park between the buildings. It sits 15.1 m off Voyager's SE-facing side and 17.0 m off Endeavor's NE face, with its sides parallel to both. | Polygon MEASURED; identified as the trellis by ESTIMATE (high confidence) |
| Trellis height | 70 ft = 21.3 m. PV-clad. | SOURCED: Metropolis, Enclos |
| Trellis columns | 3 (low-authority source). Positions were not observable, so the JSON places them by symmetry, 20 m from the centroid toward the truncated corners. | SOURCED (weak); positions ESTIMATED |
| Tree houses | 2 round pods under the trellis, 40 ft (12.2 m) in diameter, seating ~100 in total. Positions unknown. | SOURCED: Metropolis, [portfolio](https://vasudharathi.squarespace.com/nvidia) |
| Park | Published as "a four-acre park connects the two buildings". The hand-built polygon between the buildings comes to 4.15 acres (16,785 m²). | SOURCED: Fortune; polygon ESTIMATED |
| Building gap | 38.4 m from Voyager's south corner to the line of Endeavor's NE face | MEASURED |

### Entrances and access (MEASURED from OSM unless noted)
**Endeavor:**
- Garage entrance at the north chamfer (-58.6, -34.8).
- At the east corner (92, -94), an elevated footbridge (layer 1) runs to (120, -110) and crosses San Tomas Expressway to (166.6, -103.4), at the older NVIDIA buildings A–D.
- Covered vehicle access at the east corner (108.8, -104).
- Probable park-side entrance at (21, -46) on the NE face (ESTIMATED: it is where the park footpath ends).

**Voyager:**
- Main pedestrian entrance node at the south corner (-20.6, 8.1), which matches the published "main entrance on SE side under trellis".
- Garage entrances at (-49.7, 30.4) on the SW face, (-55.3, 194.5) on the N chamfer, and (83.5, 104.0) on the E face.
- A service drive rings the W, N and E sides.
- Level-2 walkways/stairs connect Voyager and Endeavor (low-authority source; no geometry).

### Context (MEASURED, in the JSON)
**Roads:**
- San Tomas Expressway (CR G4) runs N–S about 130–150 m east of the origin, 4–6 lanes each way.
- Walsh Avenue runs E–W at y ≈ -250 m.
- Central Expressway (CR G6) runs E–W at y ≈ 280–310 m.
- San Tomas Aquino Creek and its trail run N–S at x ≈ -140 m, behind Endeavor's long W side.

**Sites and buildings:**
- NVIDIA site landuse polygon: ~99,600 m².
- Surface parking strip along the W edge.
- Grass islands.
- NVIDIA buildings A–D and S/T/U, plus a multi-storey garage, east of the expressway.
- Csquare SFO1 data centre west across the creek, and CoreSite SV9 to the N.

No above-ground garage exists on the Endeavor/Voyager site; both buildings sit on 2-level underground garages.

### Labs / data-centre facts (public)
- **Endeavor:** "multifunctional lab spaces orbit the opaque core" on the ground floor ([Archpaper](https://www.archpaper.com/?p=237451)).
- **Voyager:** large windowless, noisy labs fill the centre of the "Mountain", including a chip-test lab ([VentureBeat](https://venturebeat.com/ai/nvidia-became-a-1-trillion-company-thanks-to-ai-look-inside-their-lavish-star-trek-inspired-hq-the-ai-beat); WSJ tour transcript).
- No public source places a data centre or server hall in either building.

## Uncertainties
1. The OSM outlines are imagery traces, probably of the roof/soffit edge, accurate to about ±1–3 m. Endeavor's outline is ~14% larger than its published floor plate.
2. Endeavor's height is given as both 50 ft (Archpaper) and 72 ft (Enclos/OSM).
3. Voyager's storey count is given as 3+mezzanine, 4 and 2.
4. It is unclear which building uses the 70 ft module and which the 72 ft.
5. The 30-ft roof undulation and the 60-ft columns come only from AISC search snippets; the page is 404 and its PDF is blocked.
6. The trellis identification is inferred. The 3-column count comes from a weak source, and the column and tree-house positions are unknown.
7. No curtainwall slope angle has been published.
8. The park polygon is hand-constructed.
9. Floor-to-floor heights and roof eave/low heights are estimates.
