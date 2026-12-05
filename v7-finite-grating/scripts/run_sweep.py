"""Sweep protocol for the M2 correction: screen, certify, curve, interpolation.

Protocol (fixed for every model, so only the architecture varies)
------------------------------------------------------------------
* splits are always by *geometry* — no structure appears in both train and
  test;
* the held-out geometry is never used for early stopping: one of the training
  geometries is reserved as the inner validation set (rotating per fold);
* certification is leave-one-geometry-out (8 folds) x 3 seeds, reported as
  mean +- std of pooled RMSE(A);
* the screen uses one fixed split (val = geometries 3 and 22) and one seed, to
  rank a large list cheaply.  Only certified numbers go in a report.

Data layout
-----------
The dataset is 48 sets (geometry x polarisation x angle) x 16 wavelengths.
Models see ``(B, T, F)`` and, where they use it, a per-set conditioning vector
``(sin θ, cos θ, pol_p)``.  Wavelength subsets (for the λ hold-out) are applied
as a common λ index, so a model always gets a rectangular sequence.

Tasks
-----
    --task screen   rank many configs on the fixed split
    --task loo      certify a shortlist, 8 folds x 3 seeds
    --task curve    corrected error vs number of training geometries
    --task interp   wavelength hold-out (odd/even) or angle hold-out (0+60 -> 30)

Example
-------
    python scripts/run_sweep.py --task screen --configs all
    python scripts/run_sweep.py --task loo --configs mlp_tanh,cnn_tanh
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from arch_m2 import REGISTRY, build_generic, build_model, sample_config  # noqa: E402

N_WL = 16
VAL_SPECS = [3, 22]


def parse(argv=None):
    p = argparse.ArgumentParser(description="M2 sweep")
    p.add_argument("--data", default=os.path.join(_HERE, "..", "reports", "m2",
                                                  "dataset_v2.npz"))
    p.add_argument("--task", required=True,
                   choices=["screen", "loo", "curve", "interp", "search", "top"])
    p.add_argument("--configs", default="mlp_tanh",
                   help="comma list, or 'all', or 'classical'")
    p.add_argument("--mode", default="lam", choices=["lam", "angle"])
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=None)
    p.add_argument("--random", type=int, default=0,
                   help="task=search: number of sampled architectures")
    p.add_argument("--search-seed", type=int, default=0)
    p.add_argument("--from-json", dest="from_json", default=None,
                   help="task=top: search results to certify")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--budget-min", type=float, default=1e9,
                   help="task=search: stop after this many minutes")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class Data:
    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        n = d["X"].shape[0]
        self.n_sets = n // N_WL
        self.X = d["X"].astype(np.float32).reshape(self.n_sets, N_WL, -1)
        self.Y_res = d["Y_res"].astype(np.float32).reshape(self.n_sets, N_WL, 2)
        self.Y_abs = d["Y_abs"].astype(np.float32).reshape(self.n_sets, N_WL, 3)
        self.RCWA = d["RCWA_abs"].astype(np.float32).reshape(self.n_sets, N_WL, 3)
        self.cond = self.X[:, :, -3:]
        g = d["group"].reshape(self.n_sets, N_WL)
        a = d["angle_deg"].reshape(self.n_sets, N_WL)
        p = d["pol_id"].reshape(self.n_sets, N_WL)
        assert np.all(g == g[:, :1]) and np.all(a == a[:, :1]) and np.all(p == p[:, :1])
        self.spec = g[:, 0].astype(int)
        self.angle = a[:, 0]
        self.pol = p[:, 0].astype(int)
        self.wl = d["wl"].reshape(self.n_sets, N_WL)
        self.n_feat = self.X.shape[2]

    def select(self, specs=None, angles=None, pols=None):
        m = np.ones(self.n_sets, dtype=bool)
        if specs is not None:
            m &= np.isin(self.spec, specs)
        if angles is not None:
            m &= np.isin(self.angle, angles)
        if pols is not None:
            m &= np.isin(self.pol, pols)
        return np.where(m)[0]


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def build_from(label, in_dim, n_wl):
    """Registry name, or ``"kind:{json params}"`` sampled by the search."""
    if label in REGISTRY:
        return build_model(label, in_dim, n_wl)
    kind, _, rest = label.partition(":")
    return build_generic(kind, json.loads(rest), in_dim, n_wl)


def metrics(pred, rcwa, y):
    """Pooled RMSE(R, T, A) for aligned (N, 2)/(N, 3) arrays."""
    R = np.clip(rcwa[:, 0] + pred[:, 0], 0, 1)
    T = np.clip(rcwa[:, 1] + pred[:, 1], 0, 1)
    A = np.clip(1 - R - T, 0, 1)
    return {"R": _rmse(R, y[:, 0]), "T": _rmse(T, y[:, 1]), "A": _rmse(A, y[:, 2])}


# --------------------------------------------------------------------------- #
# Torch models
# --------------------------------------------------------------------------- #
def fit_predict(name, d, tr_s, va_s, te_s, lam_tr, lam_te, seed, a,
                fixed_epochs=False):
    torch.manual_seed(seed)
    device = torch.device(a.device)
    T_tr, T_te = len(lam_tr), len(lam_te)

    Xtr = d.X[tr_s][:, lam_tr].reshape(-1, d.n_feat)
    Ytr = d.Y_res[tr_s][:, lam_tr].reshape(-1, 2)
    xm, xs = Xtr.mean(0), Xtr.std(0).clip(min=1e-8)
    ym, ys = Ytr.mean(0), Ytr.std(0).clip(min=1e-8)

    def tens(idx, lam):
        x = (d.X[idx][:, lam] - xm) / xs
        # conditioning is constant along the wavelength axis -> (B, 3)
        c = (d.cond[idx][:, lam][:, 0, :] - xm[-3:]) / xs[-3:]
        return (torch.tensor(x, device=device),
                torch.tensor(c, device=device))

    Xt, Ct = tens(tr_s, lam_tr)
    Xv, Cv = tens(va_s, lam_tr)
    Xe, Ce = tens(te_s, lam_te)
    yt = torch.tensor((d.Y_res[tr_s][:, lam_tr] - ym) / ys, device=device)

    model, needs_cond = build_from(name, d.n_feat, T_tr)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr,
                            weight_decay=a.weight_decay)
    loss_fn = torch.nn.MSELoss()

    yv = d.Y_abs[va_s][:, lam_tr].reshape(-1, 3)
    rcwa_v = d.RCWA[va_s][:, lam_tr].reshape(-1, 3)

    def fwd(x, c):
        return model(x, c) if needs_cond else model(x)

    def val_rmse():
        model.eval()
        with torch.no_grad():
            p = (fwd(Xv, Cv) * torch.tensor(ys, device=device)
                 + torch.tensor(ym, device=device)).cpu().numpy().reshape(-1, 2)
        return metrics(p, rcwa_v, yv)["A"]

    best, best_state, since = float("inf"), None, 0
    for ep in range(a.epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(fwd(Xt, Ct).reshape(-1, 2), yt.reshape(-1, 2))
        loss.backward()
        opt.step()
        if fixed_epochs:
            continue
        if ep % 10 == 0 or ep == a.epochs - 1:
            s = val_rmse()
            if s < best - 1e-6:
                best, since = s, 0
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            else:
                since += 10
            if since >= a.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        p = (fwd(Xe, Ce) * torch.tensor(ys, device=device)
             + torch.tensor(ym, device=device)).cpu().numpy().reshape(-1, 2)
    rcwa_e = d.RCWA[te_s][:, lam_te].reshape(-1, 3)
    y_e = d.Y_abs[te_s][:, lam_te].reshape(-1, 3)
    return p, rcwa_e, y_e


def fit_predict_classical(name, d, tr_s, va_s, te_s, lam_tr, lam_te, seed, a):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel

    Xtr = d.X[tr_s][:, lam_tr].reshape(-1, d.n_feat)
    Ytr = d.Y_res[tr_s][:, lam_tr].reshape(-1, 2)
    xm, xs = Xtr.mean(0), Xtr.std(0).clip(min=1e-8)
    ym, ys = Ytr.mean(0), Ytr.std(0).clip(min=1e-8)
    Xtr_n = (Xtr - xm) / xs
    Xte = (d.X[te_s][:, lam_te].reshape(-1, d.n_feat) - xm) / xs

    out = np.zeros((Xte.shape[0], 2))
    for j in range(2):
        y = (Ytr[:, j] - ym[j]) / ys[j]
        if name == "gp":
            k = RBF(length_scale=np.ones(d.n_feat),
                    length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(1e-3)
            m = GaussianProcessRegressor(kernel=k, normalize_y=False,
                                         alpha=1e-6, n_restarts_optimizer=0)
        else:
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                              max_depth=3, random_state=seed)
        m.fit(Xtr_n, y)
        out[:, j] = m.predict(Xte) * ys[j] + ym[j]

    rcwa_e = d.RCWA[te_s][:, lam_te].reshape(-1, 3)
    y_e = d.Y_abs[te_s][:, lam_te].reshape(-1, 3)
    return out, rcwa_e, y_e


def run_one(name, d, tr_s, va_s, te_s, lam_tr, lam_te, seed, a):
    t0 = time.time()
    if name in ("gp", "gbm"):
        p, r, y = fit_predict_classical(name, d, tr_s, va_s, te_s, lam_tr,
                                        lam_te, seed, a)
    else:
        p, r, y = fit_predict(name, d, tr_s, va_s, te_s, lam_tr, lam_te, seed, a)
    return metrics(p, r, y), time.time() - t0


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #
def task_screen(d, names, a):
    allspec = np.unique(d.spec)
    pool = [s for s in allspec if s not in VAL_SPECS]
    inner = pool[0]
    tr_s = d.select(specs=[s for s in pool if s != inner])
    va_s = d.select(specs=[inner])
    te_s = d.select(specs=VAL_SPECS)
    lam = np.arange(N_WL)
    rows = []
    for name in names:
        m, dt = run_one(name, d, tr_s, va_s, te_s, lam, lam, 0, a)
        rows.append({"config": name, **m, "seconds": dt})
        print(f"  {name:16s} A={m['A']:.4f} R={m['R']:.4f} T={m['T']:.4f} "
              f"({dt:.0f}s)", flush=True)
    return sorted(rows, key=lambda r: r["A"])


def task_loo(d, names, a):
    specs = np.unique(d.spec)
    lam = np.arange(N_WL)
    rows = []
    for name in names:
        classical = name in ("gp", "gbm")
        folds = []
        for i, g in enumerate(specs):
            tr_pool = [s for s in specs if s != g]
            inner = tr_pool[i % len(tr_pool)]
            tr_s = d.select(specs=[s for s in tr_pool if s != inner])
            va_s = d.select(specs=[inner])
            te_s = d.select(specs=[g])
            for sd in ([0] if classical else range(a.seeds)):
                m, _ = run_one(name, d, tr_s, va_s, te_s, lam, lam, sd, a)
                folds.append({**m, "fold": int(g), "seed": int(sd)})
        agg = {k: (float(np.mean([f[k] for f in folds])),
                   float(np.std([f[k] for f in folds])))
               for k in ("R", "T", "A")}
        rows.append({"config": name, "mean": {k: v[0] for k, v in agg.items()},
                     "std": {k: v[1] for k, v in agg.items()}, "folds": folds})
        print(f"  {name:16s} A={agg['A'][0]:.4f}±{agg['A'][1]:.4f}  "
              f"R={agg['R'][0]:.4f}  T={agg['T'][0]:.4f}", flush=True)
    return sorted(rows, key=lambda r: r["mean"]["A"])


def task_curve(d, names, a):
    pool = [s for s in np.unique(d.spec) if s not in VAL_SPECS]
    te_s = d.select(specs=VAL_SPECS)
    lam = np.arange(N_WL)
    out = []
    for name in names:
        sizes = [n for n in (1, 2, 3, 4, 6, 8, 10, 12) if n <= len(pool)]
        for n_tr in sizes:
            errs = []
            for draw in range(a.draws):
                rng = np.random.default_rng(1000 + draw)
                pick = list(rng.choice(pool, size=n_tr, replace=False))
                tr_s = d.select(specs=pick)
                for sd in range(a.seeds):
                    p, r, y = fit_predict(name, d, tr_s, tr_s, te_s, lam, lam,
                                          sd, a, fixed_epochs=True)
                    errs.append(metrics(p, r, y)["A"])
            out.append({"config": name, "n_train": n_tr,
                        "A_mean": float(np.mean(errs)),
                        "A_std": float(np.std(errs)), "n_runs": len(errs)})
            print(f"  {name:14s} N={n_tr}  A={np.mean(errs):.4f}"
                  f"±{np.std(errs):.4f}", flush=True)
    return out


def task_interp(d, names, a):
    allspec = np.unique(d.spec)
    pool = [s for s in allspec if s not in VAL_SPECS]
    inner = pool[0]
    fit_specs = [s for s in pool if s != inner]
    lam_all = np.arange(N_WL)
    odd, even = lam_all[1::2], lam_all[0::2]
    rows = []
    for name in names:
        variants = [("full", None, None, lam_all, lam_all)]
        if a.mode == "lam":
            variants.append(("lam", None, None, odd, even))
        else:
            variants.append(("angle", [0.0, 60.0], [30.0], lam_all, lam_all))
        for tag, tr_ang, te_ang, lam_tr, lam_te in variants:
            tr_s = d.select(specs=fit_specs, angles=tr_ang)
            va_s = d.select(specs=[inner], angles=tr_ang)
            te_s = d.select(specs=VAL_SPECS, angles=te_ang)
            errs = []
            for sd in range(a.seeds):
                p, r, y = fit_predict(name, d, tr_s, va_s, te_s, lam_tr, lam_te,
                                      sd, a)
                m = metrics(p, r, y)
                errs.append(m["A"])
                rows.append({"config": name, "variant": tag, "seed": sd, **m,
                             "n_train": int(len(tr_s)),
                             "n_test": int(len(te_s) * len(lam_te))})
            print(f"  {name:14s} {tag:5s} A={np.mean(errs):.4f}"
                  f"±{np.std(errs):.4f}  (train sets {len(tr_s)}, "
                  f"test {len(te_s) * len(lam_te)} samples)", flush=True)
    return rows


def _loo_one(label, d, a):
    specs = np.unique(d.spec)
    lam = np.arange(N_WL)
    classical = label in ("gp", "gbm")
    folds = []
    for i, g in enumerate(specs):
        tr_pool = [s for s in specs if s != g]
        inner = tr_pool[i % len(tr_pool)]
        tr_s = d.select(specs=[s for s in tr_pool if s != inner])
        va_s = d.select(specs=[inner])
        te_s = d.select(specs=[g])
        for sd in ([0] if classical else range(a.seeds)):
            m, _ = run_one(label, d, tr_s, va_s, te_s, lam, lam, sd, a)
            folds.append(m)
    mean = {k: float(np.mean([f[k] for f in folds])) for k in ("R", "T", "A")}
    std = {k: float(np.std([f[k] for f in folds])) for k in ("R", "T", "A")}
    return mean, std, folds


def task_search(d, a):
    """Random architecture search, certified by LOO. Written incrementally."""
    rng = np.random.default_rng(a.search_seed)
    out = a.out or os.path.join(_HERE, "..", "reports", "m2", "sweep",
                                "search.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    rows = []
    if os.path.exists(out):
        rows = json.load(open(out)).get("rows", [])
        print(f"resuming with {len(rows)} existing rows", flush=True)
    seen = {r["label"] for r in rows}
    t_start = time.time()
    for i in range(a.random):
        cfg = sample_config(rng)
        label = f"{cfg['kind']}:{json.dumps(cfg['params'], sort_keys=True)}"
        if label in seen:
            continue
        try:
            mean, std, _ = _loo_one(label, d, a)
        except Exception as exc:  # keep the search alive
            print(f"  [{i:3d}] FAIL {cfg['kind']} {exc}"[:140], flush=True)
            continue
        rows.append({"label": label, "kind": cfg["kind"],
                     "params": cfg["params"], "mean": mean, "std": std})
        seen.add(label)
        print(f"  [{len(rows):3d}] {cfg['kind']:4s} A={mean['A']:.4f}"
              f"±{std['A']:.4f} R={mean['R']:.4f} T={mean['T']:.4f} "
              f"{json.dumps(cfg['params'])}", flush=True)
        json.dump({"task": "search", "seeds": a.seeds, "rows": rows},
                  open(out, "w"), indent=2)
        if time.time() - t_start > 60.0 * a.budget_min:
            print(f"budget {a.budget_min} min reached after {len(rows)} rows",
                  flush=True)
            break
    return sorted(rows, key=lambda r: r["mean"]["A"])


def task_top(d, a):
    if not a.from_json:
        raise SystemExit("--task top needs --from-json")
    src = json.load(open(a.from_json))
    src = src.get("rows") or src.get("results")
    src = sorted(src, key=lambda r: r["mean"]["A"])[:a.top]
    labels = [r["label"] for r in src]
    print(f"certifying the best {len(labels)} with {a.seeds} seeds", flush=True)
    return task_loo(d, labels, a)


def main(argv=None):
    a = parse(argv)
    d = Data(a.data)
    if a.configs == "all":
        names = list(REGISTRY)
    elif a.configs == "classical":
        names = ["gbm", "gp"]
    else:
        names = [s.strip() for s in a.configs.split(",") if s.strip()]
    if a.from_json:
        src = json.load(open(a.from_json))
        src = src.get("rows") or src.get("results")
        src = sorted(src, key=lambda r: r["mean"]["A"])[:a.top]
        names = [r.get("label") or r.get("config") for r in src]

    out = a.out or os.path.join(_HERE, "..", "reports", "m2", "sweep",
                                f"{a.task}"
                                f"{'_' + a.mode if a.task == 'interp' else ''}"
                                ".json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    a.out = out
    print(f"task={a.task} configs={len(names)} device={a.device} "
          f"sets={d.n_sets} feat={d.n_feat}", flush=True)
    t0 = time.time()
    if a.task == "screen":
        res = task_screen(d, names, a)
        print("\nranked by A:")
        for r in res:
            print(f"  {r['config']:16s} {r['A']:.4f}  ({r['seconds']:.0f}s)")
    elif a.task == "loo":
        res = task_loo(d, names, a)
    elif a.task == "curve":
        res = task_curve(d, names, a)
    elif a.task == "search":
        res = task_search(d, a)
        print("\ntop 15:")
        for r in res[:15]:
            print(f"  {r['mean']['A']:.4f}±{r['std']['A']:.4f} "
                  f"{r['kind']:4s} {json.dumps(r['params'])}")
    elif a.task == "top":
        res = task_top(d, a)
    else:
        res = task_interp(d, names, a)

    with open(out, "w") as fh:
        payload = {"task": a.task, "params": vars(a)}
        # the search writes incrementally under "rows"; keep that key so a
        # finished run can still be resumed / re-certified
        payload["rows" if a.task == "search" else "results"] = res
        json.dump(payload, fh, indent=2, default=str)
    print(f"\nwrote {os.path.normpath(out)} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
