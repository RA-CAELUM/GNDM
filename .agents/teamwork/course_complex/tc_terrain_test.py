import sys, numpy as np, mujoco
sys.path.insert(0, "/workspace/training")
from gndm_train.terrains.training_complex_terrains import training_complex_terrain_generator_cfg, training_complex_sub_terrains
from mjlab.terrains import TerrainGenerator
cfg = training_complex_terrain_generator_cfg(num_rows=4, seed=0)
print("subs:", list(cfg.sub_terrains), "sum prop", round(sum(c.proportion for c in cfg.sub_terrains.values()), 3))
# per sub-terrain build at difficulty 0 and 1 into a fresh spec
for name, sub in training_complex_sub_terrains().items():
    sub.size = (12.0, 12.0)
    for diff in (0.0, 1.0):
        spec = mujoco.MjSpec(); spec.worldbody.add_body(name="terrain")
        out = sub.function(diff, spec, np.random.default_rng(0))
        m = spec.compile()
        d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        o = out.origin
        g = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(m, d, np.array([o[0], o[1], o[2] + 1.0]), np.array([0, 0, -1.0]), None, 1, -1, g)
        zmax = max(d.geom_xpos[i][2] + m.geom_size[i][2] for i in range(m.ngeom))
        print(f"  {name:15s} diff={diff:.0f} ngeom={m.ngeom:3d} origin={np.round(o,2)} floor_under_origin={o[2]+1-dist:+.3f} top_z={zmax:.2f}")
try:
    gen = TerrainGenerator(cfg, device="cpu")
except TypeError:
    gen = TerrainGenerator(cfg)
spec = mujoco.MjSpec()
gen.compile(spec)
m = spec.compile()
print("full generator: ngeom", m.ngeom, "nhfield", m.nhfield)
# stone gaps at difficulty 1 (centre-to-centre pitch minus size along x for the middle row)
sub = training_complex_sub_terrains()["tc_stones"]; sub.size = (12.0, 12.0)
spec = mujoco.MjSpec(); spec.worldbody.add_body(name="terrain")
out = sub.function(1.0, spec, np.random.default_rng(0))
m = spec.compile()
st = [(m.geom_pos[i][0], m.geom_pos[i][1], m.geom_size[i][0], m.geom_pos[i][2] + m.geom_size[i][2]) for i in range(m.ngeom)
      if m.geom_size[i][0] < 0.4 and m.geom_size[i][0] > 0.1]
row = sorted([s for s in st if abs(s[1] - st[len(st) // 2][1]) < 0.1])
gaps = [row[k + 1][0] - row[k + 1][2] - (row[k][0] + row[k][2]) for k in range(len(row) - 1)]
print(f"stones diff1: n={len(st)} size~{2*np.mean([s[2] for s in st]):.2f} m gap mean={np.mean(gaps):.3f} min={np.min(gaps):.3f} max={np.max(gaps):.3f} tops {min(s[3] for s in st):.3f}..{max(s[3] for s in st):.3f}")
