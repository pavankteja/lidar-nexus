"""Quick KITTI smoke test: cluster detector + tracker on real frames."""
import time

from pipeline.loader import open_scene
from pipeline.pipeline import PerceptionPipeline

scene = open_scene("kitti_0005")
pipe = PerceptionPipeline()
counts = []
t0 = time.perf_counter()
for i in range(30):
    r = pipe.process_frame(scene.frame_at(i))
    counts.append(len(r.objects))
dt = (time.perf_counter() - t0) / 30 * 1000
print(f"avg {dt:.1f}ms/frame, backend: {r.meta['backend']}")
print("stage latencies:", r.meta["latency_ms"])
print("track counts:", counts)
for o in r.objects[:8]:
    print(f"  #{o['id']} {o['cls']} pos=({o['pos'][0]:.1f},{o['pos'][1]:.1f}) "
          f"conf={o['conf']} risk={o['risk']}")

