"""Common-start decisions. Only the original first pull modifies training."""
from collections import Counter
from math import isfinite, sqrt
from statistics import mean
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy

from .readers import pull
from .step import correct


def fraction(linear, curvature, target):
    """Smallest root of linear*f - curvature*f**2/2 = target."""
    disc = linear*linear - 2*curvature*target
    if target <= 0 or linear <= 0 or disc < -1e-10*linear*linear:
        raise ArithmeticError("unreachable reduction")
    f = 2*target/(linear + sqrt(max(0., disc)))
    if not 0 < f <= 1.000001:
        raise ArithmeticError("fraction out of range")
    return min(1., f)


class Decisions:
    def __init__(self):
        self.epochs = Counter()
        self.pending = []
        self.seconds = 0.
        self.host_bytes = 0

    @torch.no_grad()
    def __call__(self, model, history, task, data, rotate, *, pairwise):
        from sets import cpu_copy
        assert task == history.count and not rotate and pairwise
        self.epochs[task] += 1
        epoch = self.epochs[task]
        if epoch not in (1, 10):
            return pull(model, history, task, data, False)

        w = model.flat().double()
        first = pull(model, history, task, data, False)
        torch.cuda.synchronize()
        start = perf_counter()
        # This is the propagated endpoint. Everything below is diagnostic.
        reference = cpu_copy(model)
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        one = model.flat().double()
        second = pull(model, history, task, data, False)
        two = model.flat().double()
        model.assign(w)
        constrained = correct(model, history, task, data, False, pairwise=True)
        other = model.flat().double()
        h = history.gradient(model,w,True)
        h1 = history.gradient(model,one,True)

        def quadratic(d):
            return history.gradient(model,d,False)

        def ce(point):
            return torch.stack([cross_entropy(model(x,task,vector=point.float()).double(),y)
                                for x,y in data])

        def price(row):
            return -task*row["q_final"] - .5*(row["first"]+row["second"])

        endpoints = dict(zero=w, half=((one+w)*.5).float().double(), one=one, two=two,
                         dual=other)
        z = min(-first["q_final"], -constrained["q_final"])
        ratios = {}
        if z > 0:
            for key,v in (("ray_equal",one),("dual_equal",other)):
                d = v-w
                alpha = fraction(float(-h.dot(d)),float(d.dot(quadratic(d))),z)
                ratios[key] = alpha
                endpoints[key] = (w+alpha*d).float().double()

        c0 = ce(w)
        r1,r2 = one-w,two-one
        cosine = float(r1.dot(r2)/(r1.norm()*r2.norm()).clamp_min(1e-30))
        values = dict(task=task+1,epoch=epoch,price_one=price(first),price_two=price(second),
                      q_increment=second["q_final"], ce_increment=(second["first"]+second["second"])*.5,
                      second_length=second["length"], cosine=cosine, target=z,
                      h_norm=float(h.norm()), h_remaining=float(h1.norm()),
                      dual_accepted=constrained["reference"], dual_code=constrained["code"])
        rows,states = {},{}
        for key,v in endpoints.items():
            d = v-w
            dq = float((h+.5*quadratic(d)).dot(d))
            a,b = (ce(v)-c0).tolist()
            if not all(map(isfinite,(dq,a,b))):
                raise ArithmeticError("invalid candidate")
            rows[key] = dict(**values,candidate=key,q=dq,first=a,second=b,
                             length=float(d.norm()),alpha=ratios.get(key,1.))
            if key != "one":
                states[key] = v.float().cpu()
        for key,act,origin in (("one",first,"zero"),("two",second,"one"),
                               ("dual",constrained,"zero")):
            assert all(abs(rows[key][k]-rows[origin][k]-act[k])<=1e-7
                       for k in ("first","second"))
            if key != "two":
                assert abs(rows[key]["q"]-act["q_final"]) < 1e-10
        if constrained["reference"]:
            assert abs(rows["dual"]["first"])<=1e-6 and rows["dual"]["second"]<=1e-6
        # A second local matvec can differ from the end-to-end evaluation in fp32.
        direct = float((h1+.5*quadratic(r2)).dot(r2))
        assert abs(direct-second["q_final"])<1e-10
        ok = z>0 and all(abs(rows[k]["q"]+z)<=max(1e-9,.005*z) for k in ratios)
        model.assign(one)
        assert not model.training and torch.equal(model.flat(),one.float())
        assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state())
        assert all(torch.equal(reference[k],v.cpu()) for k,v in model.state_dict().items())
        for row in rows.values():
            row.update(matched=int(ok), restored=1)
        self.pending.append((task,reference,states,rows))
        self.host_bytes += sum(x.numel()*x.element_size() for x in
                               (*reference.values(),*states.values()))
        torch.cuda.synchronize()
        self.seconds += perf_counter()-start
        print("sample",task+1,epoch,len(rows),int(ok),flush=True)
        return first

    @torch.no_grad()
    def measure(self, model, held):
        from sets import score
        start = perf_counter()
        measurements = []
        model.eval()
        device = next(model.parameters()).device
        for t,snapshot,states,rows in self.pending:
            model.load_state_dict(snapshot)
            # Evaluate the propagated state before loading any alternative.
            for key in ("one", *states):
                if key != "one":
                    model.assign(states[key].to(device))
                scores = [score(model,i,held[i]) for i in range(t+1)]
                row = rows[key]
                for j,field in enumerate(("ce","pct")):
                    row["old_"+field] = mean(x[j] for x in scores[:-1])
                    row["new_"+field] = scores[-1][j]
                    row["joint_"+field] = mean(x[j] for x in scores)
                measurements.append(row)
        self.pending.clear()
        self.measure_seconds = perf_counter()-start
        return measurements
