"""Run one GPU process at a time from the repository root."""
from pathlib import Path
import subprocess, sys

exe = sys.argv[1]
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def bench(size, group, backend, chunk, ctx, batches="1", length=32, reps=5):
    name = f"{size}-{group}-{backend}-{chunk}-{ctx}-{batches}-{length}".replace(",", "_")
    print(name, flush=True)
    with (out / (name + ".csv")).open("wb") as f:
        subprocess.run(
            [
                exe,
                f"models/{size}/{group}.edge",
                batches,
                ctx,
                str(length),
                str(reps),
                str(chunk),
                "8",
                backend,
                "1",
            ],
            stdout=f,
            check=True,
        )


for chunk, backend in [(64, "hybrid"), (64, "hybrid8"), (128, "hybrid8"), (128, "hybrid")]:
    bench("4B", 128, backend, chunk, "128,512")
for group, backend in [(0, "baseline"), (128, "hybrid"), (128, "hybrid8")]:
    bench("0.6B", group, backend, 128, "128", "1,2,4,8", reps=3)
