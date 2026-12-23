"""One from-scratch matched run of the CNN with four pairwise products."""
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from run import write_csv
from sets import batches, configure, guard, smoke, train_arm

OUT = Path("outputs/28")
SEED = 2


def main():
    configure()
    OUT.mkdir(parents=True, exist_ok=True)
    if any((OUT / name).exists() for name in (f"{SEED}-first.pt", "result.json", "result.part")):
        raise FileExistsError("Use a fresh directory to train all ten tasks.")
    print("start", guard(OUT), flush=True)
    smoke(pairwise=True)
    root = os.environ["IMAGE_ROOT"]
    data = batches(root, SEED)
    torch.cuda.synchronize()
    start = perf_counter()
    result = train_arm(SEED, "turn", data, root, folder=OUT, pairwise=True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if len(result["stages"]) != 10 or len(result["trajectory"]) != 65:
        raise RuntimeError("incomplete trajectory")
    if len(result["updates"]) != result["seeds"][0]["corrections"]:
        raise RuntimeError("incomplete correction records")
    tmp = OUT / "result.part"
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(OUT / "result.json")
    for name, rows in result.items():
        write_csv(OUT / (name + ".csv"), rows)
    print("done", round(elapsed, 3), guard(OUT), torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()
