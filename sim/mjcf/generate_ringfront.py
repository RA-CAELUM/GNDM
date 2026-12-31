"""Rebuild the Ringfront walking maps and their ground materials."""
import argparse

from ringfront.alien import mycelium, vesper
from ringfront.earth import freight, reedwater
from ringfront.halyard import halyard_deck
from ringfront.installation import hoarfrost, meridian
from ringfront.model import OUT
from ringfront.starships import autumn_engineering, covenant_gallery
from ringfront.surfaces import make_passage_labels, make_plaque, make_surface, make_viewport


MAPS = (
    ("reedwater", reedwater, "loam", 137, "Reedwater", "CATCHMENT SERVICES   /   INTAKE", "#a5c982"),
    ("kiln_quay", freight, "slab", 213, "Kiln Quay", "FREIGHT EXCHANGE   /   GANTRY", "#ffc362"),
    ("meridian_wash", meridian, "sand", 321, "Meridian Wash", "MERIDIAN SURVEY   /   ARCHIVE", "#98dede"),
    ("hoarfrost", hoarfrost, "frost", 422, "Hoarfrost", "POLAR RELAY   /   RECEIVER", "#ffae71"),
    ("vesper_lens", vesper, "tile", 529, "Vesper Lens", "OPTICAL COURT   /   TRANSIT", "#e3bbf2"),
    ("umber_vault", mycelium, "vein", 631, "Umber Vault", "CULTURE GALLERY   /   WEST NAVE", "#ffc788"),
    ("autumn_engineering", autumn_engineering, "slab", 708, "Engineering", "THERMAL SYSTEMS   /   DECK 07", "#ffd16b"),
    ("covenant_gallery", covenant_gallery, "tile", 809, "Resonance", "HARMONIC ARCHIVE   /   TRANSIT", "#bcebef"),
    ("halyard_deck", halyard_deck, "slab", 911, "Halyard", "COURIER SERVICE   /   MAIN DECK", "#f08a70"),
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", nargs="+", choices=[entry[0] for entry in MAPS],
                        help="Regenerate only the selected maps")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build, texture, seed, title, function, accent in MAPS:
        if args.maps and name not in args.maps:
            continue
        if name in {"autumn_engineering", "covenant_gallery", "halyard_deck"}:
            make_viewport(seed, OUT / (name+"_view.png"))
        if name == "autumn_engineering":
            make_passage_labels(OUT / (name+"_passages.png"))
        make_surface(texture,seed,OUT / (name+".png"))
        make_plaque(title, function, accent, OUT / (name+"_sign.png"))
        (OUT / (name+".xml")).write_text(build())
        print(OUT / (name+".xml"))
