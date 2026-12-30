"""Experiment 26. Frozen 10 x 10 CIFAR-100 protocol on one GPU."""
import resource
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from run import write_csv
from theo_cl.vision import Network, History, batches
from theo_cl.step import correct

D = Path("outputs/26")
SEEDS = (0, 1, 2)
ARMS = ("gpm", "turn", "sgp", "sgp05", "ridge", "joint2", "sgd")


def guard(folder=D):
    files = [x for p in (folder,Path("cache")) for x in p.rglob("*") if x.is_file()]
    used = sum(x.stat().st_blocks*512 for x in files)
    if used > 2_000_000_000:
        raise RuntimeError("storage limit")
    return used


def cpu_copy(net):
    return {k: v.detach().cpu().clone() for k,v in net.state_dict().items()}


@torch.no_grad()
def score(net, t, data):
    net.eval()
    x, y = data
    logits = torch.cat([net(b, t) for b in x.split(64)])
    loss = F.cross_entropy(logits.double(), y).item()
    if not math.isfinite(loss):
        raise ArithmeticError("bad loss")
    return loss, 100.*(logits.argmax(1)==y).sum().item()/len(y)


def epoch(net, task, data, history, order, lr, *, observe=None):
    net.train()
    x,y = data
    for ids in order.split(64):
        net.zero_grad(set_to_none=True)
        F.cross_entropy(net(x[ids],task),y[ids]).backward()
        with torch.no_grad():
            if observe is not None:
                observe(net, len(ids))
            for j,w in enumerate(net.weights()):
                grad = w.grad
                if history.maps:
                    grad = (grad.flatten(1) @ history.maps[j]).view_as(w)
                w.add_(grad,alpha=-lr)
            if task == 0:
                for p in net.norm.parameters():
                    p.add_(p.grad,alpha=-lr)
            head = net.head[task].weight
            head.add_(head.grad,alpha=-lr)


def train_task(net, history, samples, s, arm, t, trial=False, *, pairwise=False,
               correction_fn=correct, initial_lr=None, epochs=None):
    train, valid = samples
    x,y = train
    lr = (.05 if arm == "sgp05" else .01) if initial_lr is None else initial_lr
    if not (0 < lr < math.inf):
        raise ValueError("invalid initial learning rate")
    low = lr/1000
    best, wait, updates, correction_seconds = math.inf, 0, [], 0.
    torch.cuda.synchronize()
    start = perf_counter()
    limit = 2 if trial else 200
    if epochs is not None:
        if not 1 <= epochs <= limit:
            raise ValueError("invalid epoch cap")
        limit = epochs
    for e in range(1, limit+1):
        # Epoch RNG is independent of the other methods' stopping epochs.
        torch.manual_seed(810000+s*10000+t*300+e)
        order = torch.as_tensor(np.random.default_rng([s,t,e,501]).permutation(len(x)), device=x.device)
        observe = getattr(correction_fn,"observe",None) if t else None
        epoch(net,t,train,history,order,lr,observe=observe)
        if t and arm in ("turn","joint2"):
            torch.cuda.synchronize()
            t0 = perf_counter()
            A, B = order[-128:], order[-256:-128]
            indices = [A,B]
            if getattr(correction_fn,"measure_early",False):
                if len(order)<384:
                    raise ValueError("three disjoint batches required")
                indices.append(order[:128])
            record = correction_fn(net,history,t,[(x[i],y[i]) for i in indices],arm=="turn",
                                   pairwise=pairwise)
            torch.cuda.synchronize()
            correction_seconds += perf_counter()-t0
            updates.append(dict(seed=s,arm=arm,task=t+1,epoch=e,**record))
        val, acc = score(net,t,valid)
        if val < best:
            best, val_acc, best_epoch, state, wait = val, acc, e, cpu_copy(net), 0
        else:
            wait += 1
        if not trial and (e == 1 or e%25 == 0):
            print("epoch",s,ARMS.index(arm),t+1,e,best_epoch,round(best,5),len(updates),
                  sum(r["reference"] for r in updates),sum(r["rotated"] for r in updates),flush=True)
        if wait == 6:
            lr *= .5
            wait = 0
            if lr < low:
                break
    net.load_state_dict(state)
    torch.cuda.synchronize()
    stage = dict(seed=s, arm=arm, after=t+1, epochs=e, selection=best_epoch,
                 validation_loss=best, validation_pct=val_acc, fit_seconds=perf_counter()-start,
                 correction_seconds=correction_seconds, corrections=len(updates),
                 accepted=sum(r["reference"] for r in updates), rotated=sum(r["rotated"] for r in updates),
                 kept_rotations=sum(r["rotated"] for r in updates[:best_epoch]))
    if initial_lr is not None:
        stage["initial_lr"] = initial_lr
    return state, stage, updates


def measure(s, arm, net, snapshots, root):
    # Past test losses are computed only after all ten validation selections.
    test = batches(root,s,test=True)
    rows = []
    for time, state in enumerate(snapshots):
        net.load_state_dict(state)
        for j in range(min(time+1,10)):
            ce, acc = score(net,j,test[j])
            rows.append(dict(seed=s,arm=arm,after=time,task=j+1,accuracy_pct=acc,loss=ce))
    return rows


def metrics(s, arm, rows, stages):
    by = {(r["after"],r["task"]):r for r in rows}
    if len(by)!=65 or len(rows)!=65 or len(stages)!=10:
        raise ValueError("incomplete trajectory")
    def accuracy(i,j):
        return by[i,j]["accuracy_pct"]
    acq = np.array([accuracy(j,j) for j in range(1,11)])
    pre = np.array([accuracy(j-1,j) for j in range(1,11)])
    last = np.array([accuracy(10,j) for j in range(1,11)])
    peak = np.array([max(accuracy(i,j) for i in range(j,10)) for j in range(1,10)])
    damage = np.array([by[10,j]["loss"]-by[j,j]["loss"] for j in range(1,10)])
    return dict(seed=s,arm=arm,final_pct=last.mean(),acquired_pct=acq.mean(),
                gain_pp=(acq-pre).mean(),old_pct=last[:-1].mean(),last_pct=last[-1],
                forgetting_pp=(peak-last[:-1]).mean(),bwt_pp=(last[:-1]-acq[:-1]).mean(),
                damaged_ce=damage.mean(),worst_ce=damage.max(),
                old_ce=np.mean([by[10,j]["loss"] for j in range(1,10)]),
                seconds=sum(x["fit_seconds"]+x["memory_seconds"] for x in stages),
                **{k:sum(x[k] for x in stages) for k in ("epochs","correction_seconds","corrections",
                                                        "accepted","rotated","kept_rotations")})


def train_arm(s, arm, data, root, *, folder=D, pairwise=False, correction_fn=correct,
              initial_lr=None, history=None, path_recorder=None):
    torch.manual_seed(s)
    net = Network().cuda()
    if history is None:
        history = History(arm)
    elif history.arm != arm or history.maps:
        raise ValueError("expected an empty history for this arm")
    snapshots, stages, actions = [cpu_copy(net)], [], []
    share_first = initial_lr is not None or arm != "sgp05"
    tag = "" if initial_lr is None else f"-{initial_lr}"
    common = folder/f"{s}{tag}-first.pt"
    for t, split in enumerate(data):
        if t == 0 and share_first and common.exists():
            checkpoint = torch.load(common, map_location="cpu", weights_only=True)
            state, stage, records = checkpoint["state"], dict(checkpoint["stage"],arm=arm), []
            if stage.get("initial_lr") != initial_lr:
                raise ValueError("first task learning rate mismatch")
            net.load_state_dict(state)
        else:
            state, stage, records = train_task(net,history,split,s,arm,t,pairwise=pairwise,
                                              correction_fn=correction_fn,initial_lr=initial_lr)
            if t == 0 and share_first:
                torch.save(dict(state=state,stage=stage),common.with_suffix(".part"))
                common.with_suffix(".part").replace(common)
        if t and path_recorder is not None:
            path_recorder.record(net,history,s,t,split,snapshots[-1],state)
        snapshots.append(state)
        actions.extend(records)
        start = perf_counter()
        ranks = []
        if t < 9:
            ids = np.random.default_rng([s,t,300]).choice(len(split[0][0]),125,replace=False)
            ranks = history.update(net, split[0][0][torch.as_tensor(ids,device="cuda")], t)
        torch.cuda.synchronize()
        stage.update(memory_seconds=perf_counter()-start, ranks="/".join(map(str,ranks)))
        stages.append(stage)
        print("stage",s,ARMS.index(arm),t+1,stage["epochs"],stage["selection"],
              stage["accepted"],stage["rotated"],round(stage["fit_seconds"],2),guard(folder),flush=True)
    print("locked",s,ARMS.index(arm),flush=True)
    rows = measure(s,arm,net,snapshots,root)
    summary = metrics(s,arm,rows,stages)
    return dict(trajectory=rows,stages=stages,updates=actions,seeds=[summary])


def smoke(*, pairwise=False):
    # Synthetic data only. Verify finite writeback and all filter families.
    torch.manual_seed(132)
    net = Network().cuda()
    x = torch.randn(320,3,32,32,device="cuda")
    y = torch.randint(10,(320,),device="cuda")
    sample = ((x[:256],y[:256]), (x[256:],y[256:]))
    for a in ("gpm","sgp","turn"):
        hist = History(a)
        hist.update(net,x[:125],0)
        if a!="turn":
            hist.update(net,x[125:250],1)
        _, _, actions = train_task(net,hist,sample,0,a,1,True,pairwise=pairwise)
        if a=="turn":
            print("check",[(r["code"],r["q_reference"],r["q_final"]) for r in actions],flush=True)
            if not any(r["rotated"] for r in actions):
                raise ArithmeticError("smoke did not exercise rotation")
            for r in actions:
                if r["rotated"]:
                    assert r["q_final"] < r["q_reference"] < 0 and r["difference"]<=1e-7
                    assert max(abs(r["match_a"]),abs(r["match_b"]),abs(r["first"]),r["second"])<=1e-6
    print("checked", torch.cuda.max_memory_allocated(), flush=True)


def configure():
    resource.setrlimit(resource.RLIMIT_FSIZE, (120_000_000,120_000_000))
    if torch.cuda.device_count()!=1:
        raise RuntimeError("select one GPU")
    desired = os.environ["CUDA_VISIBLE_DEVICES"]
    if desired.startswith("GPU-") and str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") != desired[4:]:
        raise RuntimeError("device mismatch")
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main():
    configure()
    D.mkdir(parents=True,exist_ok=True)
    print("start",guard(),flush=True)
    smoke()
    root = os.environ["IMAGE_ROOT"]
    tables = {k:[] for k in ("seeds","stages","updates","trajectory")}
    for seed in SEEDS:
        data = batches(root,seed)
        for i, arm in enumerate(ARMS):
            file = D/f"{seed}-{i}.json"
            if not file.exists():
                record = train_arm(seed,arm,data,root)
                tmp = file.with_suffix(".part")
                tmp.write_text(json.dumps(record,allow_nan=False))
                tmp.replace(file)
                print("saved",seed,i,guard(),torch.cuda.max_memory_allocated(),flush=True)
            else:
                record = json.loads(file.read_text())
            assert record["seeds"][0]["arm"]==arm and record["seeds"][0]["seed"]==seed
            for k,v in tables.items():
                v.extend(record[k])
        del data
    if not (len(tables["seeds"])==21 and len(tables["trajectory"])==1365 and len(tables["stages"])==210):
        raise RuntimeError("incomplete data")
    for k,v in tables.items():
        write_csv(D/f"{k}.csv",v)
    print("done",guard(),torch.cuda.max_memory_allocated(),flush=True)


if __name__ == "__main__":
    main()
