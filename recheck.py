"""Repeat the locked protocol on six additional seeds in a separate directory."""
import timepoints as train


def main():
    train.OUT = train.OUT / "confirm"
    train.SEEDS = tuple(range(11, 17))
    # Bind the new output location and seeds before importing the probe.
    import locations
    assert locations.OUT == train.OUT and locations.SEEDS == train.SEEDS
    X, y = train.setup()
    for seed in train.SEEDS:
        if not (train.OUT / f"{seed}.pt").exists():
            train.collect(seed, X[6000:], y[6000:])
    del X, y
    locations.main()


if __name__ == "__main__":
    main()
