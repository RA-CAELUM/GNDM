# Ringfront walking maps

Nine original MuJoCo environments include eight that draw on Halo settings and Halyard Deck, a standalone ship design. All nine start at the origin on a continuous floor at `z = 0`. Doorways, covered passages and all route turns sit at that elevation. Mountain belts, roofs, overhead machinery and other skyline features give the scenes height.

![MuJoCo renders of the six planetary and city environments, each with a top-down walking loop](../../docs/assets/ringfront_atlas.jpg)

| Scene | Interior footprint | Loop length | Setting and landmarks |
|---|---:|---:|---|
| [Reedwater Intake](scenes/ringfront/reedwater.xml) | 46 × 36 m | 101.5 m | A jungle watershed with a pass-through pump house, settling basin, reed channel and palm grove. [Sierra 117](https://www.halopedia.org/Sierra_117) |
| [Kiln Quay](scenes/ringfront/kiln_quay.xml) | 54 × 32 m | 119.8 m | A Voi-inspired freight district with a gantry crane, stacked kiln chimneys, customs shed and corrugated containers. [The Storm](https://www.halopedia.org/H3%3AThe_Storm) |
| [Meridian Wash](scenes/ringfront/meridian_wash.xml) | 52 × 40 m | 131.9 m | An Ark desert survey site with three pairs of tapered gates, a shaded archive and a brass astrolabe. [The Ark](https://www.halopedia.org/H3%3AThe_Ark) |
| [Hoarfrost Array](scenes/ringfront/hoarfrost.xml) | 42 × 44 m | 133.7 m | A polar listening post among ice outcrops. Its loop passes the parabolic reflector and crosses the weather lab. [Installation 08](https://www.halopedia.org/H3%3AHalo) |
| [Vesper Lens](scenes/ringfront/vesper_lens.xml) | 44 × 38 m | 105.6 m | A Covenant-inspired optical court with scalloped pavilions, a colonnade and illuminated meridian rings. [Covenant setting](https://www.halopedia.org/Hub%3AHalo_3) |
| [Umber Vault](scenes/ringfront/umber_vault.xml) | 40 × 40 m | 121.9 m | A Flood-inspired city hull with a fractured roof, a ribbed nave and luminous fungal chambers. [High Charity in Cortana](https://www.halopedia.org/H3%3ACortana) |
| [Autumn Engineering Deck](scenes/ringfront/autumn_engineering.xml) | 24 × 44 m | 125.3 m | A Pillar of Autumn-inspired UNSC service deck with twin coolant compressors, a dogleg port coolant tunnel and an enclosed aft crew passage. The loop crosses both passages and the forward observation bay. |
| [Covenant Resonance Gallery](scenes/ringfront/covenant_gallery.xml) | 30 × 34 m | 75.8 m | A Covenant cruiser interior with curved ceramic galleries, an acoustic archive, and a suspended lens below a ribbed vault. |
| [Halyard Deck](scenes/ringfront/halyard_deck.xml) | 78 × 20 m overall | 197.7 m | An original courier ship on one flat deck: circular bridge with a wraparound window, approach corridor, ring corridor, three side rooms, mess hall and a 6.8 m high hangar bay with a parked tender. Extra cameras: `bridge`, `approach`, `hangar`, `mess`, `corridor`. |

![Both cruiser interiors with their walking loops](../../docs/assets/ringfront_ship_decks.jpg)

Footprints are measured between perimeter wall centre lines. Loop lengths include the return to spawn.

## Open a map

From the repository root, launch the viewer with a scene filename or its stem.

```bash
python3 sim/mjcf/view_scene.py meridian_wash
python3 sim/mjcf/view_scene.py reedwater --camera field
python3 sim/mjcf/view_scene.py autumn_engineering --camera port_tunnel
python3 sim/mjcf/view_scene.py autumn_engineering --camera aft_passage
python3 sim/mjcf/view_scene.py covenant_gallery --camera plan
```

Each XML includes `overview`, `field` and `plan` cameras. Keep the matching PNG textures beside each XML. The cruiser decks include a `_view.png` panorama. Autumn also uses `autumn_engineering_passages.png` for signage. Its port coolant return measures 1.95 m wall to wall, with a 2.68 m ceiling. The aft crew passage measures 2.30 m across with a 2.86 m ceiling. Ribs, fixtures and door headers sit inside those dimensions. The layouts, meshes and textures are generated locally.

## Use a map with the G1

In a MuJoCo 4.1 controller, the loader compiles the repository's stock floating-base Unitree G1 and the selected scene into one model. The robot retains its joint, sensor and actuator names. The ground geom is named `floor`.

```python
import mujoco
from sim.mjcf.ringfront import load_with_g1

model = load_with_g1("hoarfrost")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
start_xy = data.site("map_spawn").xpos[:2].copy()
next_xy = data.site("map_waypoint_01").xpos[:2].copy()
```

Follow the numbered sites in ascending order, then return to spawn. In standalone map XML the sites are named `spawn`, `waypoint_01`, and so on. The G1 loader adds the `map_` prefix to scene sites and cameras. Collidable architecture and terrain use geom group 0. Trim, vegetation detail, sky terrain and ground markings use visual group 2.

## Regenerate and check

The XML and textures are ready to load. Rebuilding them requires Python, NumPy and Pillow 10.1 or later. The regression check uses MuJoCo to sweep a 1.28 m diameter, 2.05 m tall cylinder around each closed loop and confirm the floor height.

```bash
python3 sim/mjcf/generate_ringfront.py
python3 -m unittest tests.test_ringfront
```

To regenerate just the cruiser decks, run `python3 sim/mjcf/generate_ringfront.py --maps autumn_engineering covenant_gallery`.
