"""Experiment 45: short paired, validation-selected five-task trajectories."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cycles import history_bytes
from mesh import write
from sections import split_data
from sets import Network, batches, configure, cpu_copy, guard, score, train_task
from theo_cl.factors import calibrate
from theo_cl.shared import Shared
from theo_cl.vision import History, patch_rows
from window import ROOT, interval, save


SEEDS = (48, 49, 50)
ARMS = "FMKRDS"


class Operator:
    def __init__(self, a, u, kind):
        n = len(a)
        i, j, self.level = interval(a, min(160, n-1), kind)
        self.start = i
        ids = np.r_[:i, j:n]
        self.u = u[:, ids].float().contiguous()
        self.scale = u.new_tensor(1/a[ids], dtype=torch.float32)
        self.base = u.new_tensor(1/self.level, dtype=torch.float32)
        self.level = float(1/self.base.item())
        approx = a.copy()
        approx[i:j] = self.level
        self.distortion = float(np.sum(a*(1/a - 1/approx)**2) / np.sum(1/a))
        self.radius = float(max(max(approx/a),max(a/approx)))

    def __rmatmul__(self, grad):
        return grad*self.base + ((grad @ self.u)*(self.scale-self.base)) @ self.u.T

    def precision(self):
        u = self.u.double()
        result = (u*(self.scale.double().reciprocal()-self.level)) @ u.T
        result.diagonal().add_(self.level)
        return result

    def size(self):
        return sum(t.untyped_storage().nbytes() for t in (self.u,self.base,self.scale))


class Low:
    def __init__(self, kind):
        self.method = kind
        self.arm = "ridge"
        self.maps, self.prices = [], []

    def size(self):
        return sum(m.size() for m in self.maps)

    @torch.no_grad()
    def update(self, model, x, t):
        model.eval()
        taps, maps = [], []
        model(x, t, capture=taps)
        for j, ((features, _), w) in enumerate(zip(taps,model.weights(),strict=True)):
            z = patch_rows(features,j).double()
            second = z.T @ z / len(z)
            v = w.flatten(1).double()
            moment = second / ((v@second)*v).sum()
            if t == 0:
                self.prices.append(calibrate(moment.cpu().numpy(), .97))
                prior = torch.eye(len(moment),device=z.device,dtype=z.dtype)
            else:
                prior = self.maps[j].precision()
            system = prior + self.prices[j]*moment
            a, u = torch.linalg.eigh(.5*(system+system.T))
            spec = a.cpu().numpy()
            if not np.isfinite(spec).all() or spec.min() <= 0:
                raise ArithmeticError((j, spec.min(), spec.max()))
            # The GPU solver may return adjacent tied roots out of strict order.
            if np.any(np.diff(spec) < 0):
                print("sort", j, float(np.diff(spec).min()), flush=True)
                ix = np.argsort(spec, kind="stable")
                spec, u = spec[ix], u[:, ix]
            op = Operator(spec,u,self.method)
            assert op.size() == 4*((len(a)+1)*min(160,len(a)-1)+1)
            maps.append(op)
        self.maps = maps
        assert self.size() <= 3*2**20


def trajectory(seed, kind, data, held):
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model = Network().cuda()
    snapshots = [cpu_copy(model)]
    if kind == "F":
        mem = Shared(False, lambda row: None)
    elif kind == "S":
        mem = History("sgp05")
    else:
        mem = Low(kind)
    stages, hist = [], []
    key = dict(seed=seed,arm=kind)
    for t, split in enumerate(data):
        if t == 0:
            cached = torch.load(Path(os.environ["FIRST_DIR"])/f"{seed}-first.pt",
                                map_location="cpu",weights_only=True)
            state, info = cached["state"], cached["stage"]
            model.load_state_dict(state)
        else:
            state, info, events = train_task(model,mem,split,seed,mem.arm,t,
                                             initial_lr=.05,epochs=8)
            assert not events
        snapshots.append(state)
        torch.cuda.synchronize()
        begin = perf_counter()
        if t < len(data)-1:
            write(mem,model,seed,t,split[0])
            torch.cuda.synchronize()
            size = history_bytes(mem) if kind == "S" else mem.size()
            estimate = (sum(v.size*4 for pair in mem.spaces for v in pair)
                        if kind == "S" else size)
            stats = dict(low_count=0, mean_radius=0., mean_distortion=0.)
            if isinstance(mem,Low):
                stats.update(low_count=sum(m.start for m in mem.maps),
                             mean_radius=np.mean([m.radius for m in mem.maps]),
                             mean_distortion=np.mean([m.distortion for m in mem.maps]))
            hist.append(dict(**key,after=t+1,history_bytes=size,
                             state32_bytes=estimate,**stats))
        stages.append(dict(**key,task=t+1,selected=info["selection"],
                           val_ce=info["validation_loss"],epochs=info["epochs"],
                           train_s=info["fit_seconds"] if t else 0.,
                           write_s=perf_counter()-begin))
        print("progress", seed,ARMS.index(kind),t+1,info["selection"],guard(ROOT),flush=True)
    print("locked",seed,ARMS.index(kind),flush=True)
    peak = torch.cuda.max_memory_allocated()
    checks = []
    for j, group in enumerate(held):
        row = dict(**key,task=j+1)
        for label,idx in (("before",j),("acquired",j+1),("final",len(data))):
            model.load_state_dict(snapshots[idx])
            ce, pct = score(model,j,group)
            row.update({label+"_ce":ce, label+"_pct":pct})
        checks.append(row)
    def mean(k):
        return np.mean([r[k] for r in checks])
    avg = dict(**key,final_pct=mean("final_pct"),acquired_pct=mean("acquired_pct"),
               gain_pp=mean("acquired_pct")-mean("before_pct"),
               bwt_pp=np.mean([r["final_pct"]-r["acquired_pct"] for r in checks[:-1]]),
               damage_ce=np.mean([r["final_ce"]-r["acquired_ce"] for r in checks[:-1]]),
               train_s=sum(r["train_s"] for r in stages),write_s=sum(r["write_s"] for r in stages),
               peak_bytes=peak,history_bytes=max(r["history_bytes"] for r in hist),
               state32_bytes=max(r["state32_bytes"] for r in hist))
    assert abs(avg["final_pct"]-avg["acquired_pct"]-.8*avg["bwt_pp"]) < 1e-7
    return dict(seeds=[avg], stages=stages, history=hist, checks=checks)


def main():
    configure()
    print("ready",torch.__version__,guard(ROOT),flush=True)
    tables = dict(seeds=[],stages=[],history=[],checks=[])
    for i, seed in enumerate(SEEDS):
        data, held = split_data(batches(os.environ["IMAGE_ROOT"],seed)[:5])
        for kind in ARMS[i:]+ARMS[:i]:
            path = ROOT/f"{seed}-{ARMS.index(kind)}.json"
            if not path.is_file():
                raw = trajectory(seed,kind,data,held)
                temp = path.with_suffix(".part")
                temp.write_text(json.dumps(raw,allow_nan=False))
                temp.replace(path)
            raw = json.loads(path.read_text())
            assert [len(raw[k]) for k in tables] == [1,5,4,5]
            for name in tables:
                tables[name].extend(raw[name])
                save(name, tables[name])
            print("saved",seed,ARMS.index(kind),guard(ROOT),flush=True)
        del data,held
    print("done",guard(ROOT),flush=True)


if __name__ == "__main__":
    main()
