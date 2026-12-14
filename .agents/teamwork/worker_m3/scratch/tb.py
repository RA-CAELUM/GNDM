import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0}); ea.Reload()
tags = ea.Tags()["scalars"]; print(len(tags), [t for t in tags][:80])
for t in sys.argv[2:]:
    ev = ea.Scalars(t); print(t, len(ev), "first", ev[0].step, ev[0].value, "last", ev[-1].step, ev[-1].value, "wall", ev[-1].wall_time-ev[0].wall_time)
