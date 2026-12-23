"""One shared proximal operator on fresh seeds. See results/33/plan.md."""
import json
import os
from pathlib import Path

import torch

from cycles import history_bytes
from run import write_csv
from sets import Network, batches, configure, guard, train_arm, train_task
from theo_cl.shared import Shared, advance, decode, encode
from theo_cl.vision import History
from units import SIZE, run as fixed_run

OUT = Path("outputs/33")
SEEDS = (11, 12, 13)
MODES = ("M", "S", "L", "F", "T")
LAYERS = ((48,64),(576,128),(512,256),(1024,2048),(2048,2048))
PACKED = 4 * sum(n*(n+1)//2 for n, _ in LAYERS)
CENTER = 4 * sum(n*d for n,d in LAYERS)
SIZES = {"M": PACKED+CENTER, "F": PACKED, "T": SIZE, "L": SIZE}
COLUMNS = ("inverse_rms","inherited","scale","jump_t","jump_a","jump")


def validate():
    # Compare the streaming update with an explicit batch sum on two small layers.
    torch.manual_seed(184)
    for n in (4, 10):
        eye = torch.eye(n, dtype=torch.double)
        p, total = None, torch.zeros_like(eye)
        for _ in range(9):
            a = torch.randn(3,n,dtype=torch.double)
            moment = a.T @ a / len(a)
            total += .7 * moment
            block, _ = advance(p,moment,.7)
            p = decode(block)
            assert sum(v.untyped_storage().nbytes() for v in block) == 2*n*(n+1)
            torch.testing.assert_close(p.double(),torch.linalg.inv(eye+total),rtol=1e-5,atol=2e-7)
            assert torch.equal(p,decode(encode(p)))
            d = torch.randn(5,n,dtype=torch.double)
            z = d @ p.double()
            envelope = (d * (d-z)).sum()
            penalty = (d-z).square().sum() + ((z @ total)*z).sum()
            torch.testing.assert_close(envelope, penalty,rtol=1e-5,atol=1e-6)

    net = Network().cuda()
    x = torch.randn(320,3,32,32,device="cuda")
    y = torch.randint(10,(320,),device="cuda")
    rows = []
    h = Shared(True, rows.append)
    h.update(net,x[:125],0)
    assert not h.gradient(net,net.flat(),True).any()
    _, _, actions = train_task(net,h,((x[:256],y[:256]),(x[256:],y[256:])),
                               3,"joint2",1,True,pairwise=True,initial_lr=.05)
    assert any(r["reference"] for r in actions)
    h.update(net,x[125:250],1)
    assert all(r["history_bytes"]==SIZES["M"] for r in rows)
    assert not h.gradient(net,net.flat(),True).any()
    print("checked", len(actions), h.size(), max(r["inverse_rms"] for r in rows), flush=True)


def run(s, mode, data, root, *, folder=OUT):
    if mode in ("T","L"):
        return fixed_run(s,mode,data,root,folder=folder)
    torch.cuda.reset_peak_memory_stats()
    history = []
    def collect(row):
        if row["history_bytes"] != SIZES[mode]:
            raise ArithmeticError("unexpected history size")
        history.append(dict(seed=s,arm=mode,**row))
    h = History("sgp05") if mode=="S" else Shared(mode=="M",collect)
    raw = train_arm(s,h.arm,data,root,folder=folder,pairwise=True,initial_lr=.05,history=h)
    for rows in raw.values():
        for r in rows:
            r["arm"] = mode
    size = history_bytes(h) if mode=="S" else h.size()
    raw["seeds"][0].update(history_bytes=size, peak_bytes=torch.cuda.max_memory_allocated())
    raw["history"] = history
    return raw


def verify(raw, s, mode):
    assert [len(raw[k]) for k in ("seeds","stages","trajectory")] == [1,10,65]
    assert all((r["seed"],r["arm"])==(s,mode) for rows in raw.values() for r in rows)
    assert all(r["initial_lr"]==.05 for r in raw["stages"])
    assert bool(raw["updates"]) == (mode in ("M","L","T"))
    assert not any(r["rotated"] for r in raw["updates"])
    if mode=="S":
        assert not raw["history"]
    else:
        assert len(raw["history"])==9
        assert all(r["history_bytes"]==SIZES[mode] for r in raw["history"])


def main():
    configure()
    OUT.mkdir(exist_ok=True, parents=True)
    print("start",guard(OUT),flush=True)
    validate()
    root = os.environ["IMAGE_ROOT"]
    tables = {k:[] for k in ("seeds","stages","trajectory","updates","history")}
    for i,s in enumerate(SEEDS):
        data = batches(root,s)
        for mode in MODES[i:]+MODES[:i]:
            j = MODES.index(mode)
            path = OUT / f"{s}-{j}.json"
            if path.is_file():
                raw = json.loads(path.read_text())
            else:
                print("begin",s,j,flush=True)
                raw = run(s,mode,data,root)
            verify(raw,s,mode)
            if not path.exists():
                tmp = path.with_suffix(".part")
                tmp.write_text(json.dumps(raw,allow_nan=False))
                tmp.replace(path)
                print("saved",s,j,guard(OUT),torch.cuda.max_memory_allocated(),flush=True)
            for r in raw["history"]:
                for key in COLUMNS:
                    r.setdefault(key,"")
            for k in tables:
                tables[k].extend(raw[k])
        del data
    assert [len(tables[k]) for k in ("seeds","stages","trajectory","history")]==[15,150,975,108]
    for name,rows in tables.items():
        tmp = OUT / (name+".tmp")
        write_csv(tmp,rows)
        tmp.replace(OUT/(name+".csv"))
    print("done", guard(OUT), flush=True)


if __name__=="__main__":
    main()
