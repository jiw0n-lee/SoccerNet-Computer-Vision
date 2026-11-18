# NOTE: server-side search script (docker, /workspace paths, 100+ CPU cores, original module layout src/pure_v2/).
#       Kept as a record of the hyper-parameter search; not needed to reproduce the final numbers
#       (use ablation/reported_methods/run_final.py).
"""
Background tuner for Pure Classical v2 (runs INSIDE docker).

Stage 0  default (untuned) config  -> val, then one-time test  (reported as "v2 untuned")
Stage 1  random geometry configs x shared classify configs  -> VAL ONLY
Stage 2  best config per track (geometry-only / +image cues) -> one-time test

Selection score = 0.5 * val Macro-F1 + 0.5 * train 5-fold CV Macro-F1
(no test data; CV term damps the winner's curse seen with an 81-event val set).

Outputs: /workspace/results/pure_v2/tuning/{all_experiments.csv, final_summary.json}
"""
import json
import random
import subprocess
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/workspace/src/pure_v2")
import pure_classify as pc  # noqa: E402

ROOT = Path("/workspace")
TUNE = ROOT / "results/pure_v2/tuning"
TUNE.mkdir(parents=True, exist_ok=True)
N_GEOM = int(sys.argv[1]) if len(sys.argv) > 1 else 60
N_CLS = int(sys.argv[2]) if len(sys.argv) > 2 else 24

DEFAULT_GEOM = dict(line_mode="tophat", tophat_thr=10, tophat_k=9, hough_thr=20, min_len=18,
                    max_gap=6, top_lines=10, vp_margin=0.0, min_cross_deg=8, extent_tol=5,
                    tau=5.0, canny_low=30, canny_high=90, gauss_k=3)
DEFAULT_CLS = dict(w_fout=1.0, w_rec=1.0, w_gout=1.0, w_pout=0.5, max_cost=1.2, lam=0.5, topk=8)

GEOM_SPACE = dict(line_mode=["tophat", "tophat", "tophat_canny", "canny"],
                  tophat_thr=[7, 10, 13, 16], tophat_k=[7, 9, 11], hough_thr=[12, 15, 20, 30],
                  min_len=[12, 18, 25], max_gap=[4, 6, 10], top_lines=[8, 10, 12],
                  vp_margin=[-0.1, 0.0, 0.1], min_cross_deg=[6, 8, 12], extent_tol=[3, 5, 8],
                  tau=[4.0, 5.0, 7.0], canny_low=[20, 30, 50], canny_high=[60, 90, 150],
                  gauss_k=[1, 3, 5])
CLS_SPACE = dict(w_fout=[0.5, 1.0, 2.0], w_rec=[0.5, 1.0, 2.0], w_gout=[0.5, 1.0, 2.0],
                 w_pout=[0.0, 0.5, 1.0], max_cost=[1.0, 1.2, 1.5, 99.0], lam=[0.0, 0.5, 1.5, 3.0],
                 topk=[5, 10])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def geom_argv(g, tag):
    argv = ["python", "/workspace/src/pure_v2/pure_geometry.py", "--tag", tag, "--workers", "110"]
    for k, v in g.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    return argv


def run_geom(g, tag):
    out = ROOT / "results/pure_v2" / tag / "candidates.pkl"
    if out.exists():
        return True
    with open(ROOT / f"logs/pure_v2/{tag}.log", "w") as f:
        p = subprocess.run(geom_argv(g, tag), stdout=f, stderr=subprocess.STDOUT)
    return p.returncode == 0 and out.exists()


def cls_argv(tag, c, ic, suffix, final=False):
    argv = ["--tag", tag, "--image-cues", str(ic), "--out-suffix", suffix, "--quiet"]
    for k, v in c.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    return argv + (["--final"] if final else [])


def run_cls(job):
    tag, ci, c, ic = job
    try:
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            r = pc.main(cls_argv(tag, c, ic, f"_c{ci:02d}_ic{ic}"))
        return dict(geom=tag, cls_id=ci, image_cues=ic, **c,
                    val_f1=r["val"]["macro_f1"], val_acc=r["val"]["accuracy"],
                    val_auc=r["val"]["macro_auc"], train_cv_f1=r["train_cv_f1"],
                    C=r["svm"]["C"], gamma=r["svm"]["gamma"],
                    val_events_with_H=r["survival"]["val"]["events_with_H"],
                    val_frame_H=r["survival"]["val"]["frame_H_ratio"],
                    train_frame_H=r["survival"]["train"]["frame_H_ratio"],
                    test_events_with_H=r["survival"]["test"]["events_with_H"])
    except Exception:
        return dict(geom=tag, cls_id=ci, image_cues=ic, error=traceback.format_exc()[-300:])


def main():
    rng = random.Random(0)
    geoms = [("G000", DEFAULT_GEOM)]
    seen = {json.dumps(DEFAULT_GEOM, sort_keys=True)}
    while len(geoms) < N_GEOM + 1:
        g = {k: rng.choice(v) for k, v in GEOM_SPACE.items()}
        if g["canny_low"] >= g["canny_high"]:
            continue
        s = json.dumps(g, sort_keys=True)
        if s not in seen:
            seen.add(s)
            geoms.append((f"G{len(geoms):03d}", g))
    clss = [DEFAULT_CLS] + [{k: rng.choice(v) for k, v in CLS_SPACE.items()} for _ in range(N_CLS)]
    json.dump(dict(geoms=dict(geoms), cls=clss), open(TUNE / "search_space.json", "w"), indent=2)

    csv = TUNE / "all_experiments.csv"
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {r["geom"] for r in rows}
    summary = {}

    for gi, (tag, g) in enumerate(geoms):
        ptag = "tune_" + tag
        if ptag in done:
            continue
        t0 = time.time()
        if not run_geom(g, ptag):
            log(tag, "GEOMETRY FAILED")
            continue
        jobs = [(ptag, ci, c, ic) for ci, c in enumerate(clss) for ic in (0, 1)]
        if tag != "G000":
            pass
        with Pool(26) as pool:
            res = pool.map(run_cls, jobs)
        for r in res:
            r.update({"g_" + k: v for k, v in g.items()})
        rows += res
        df = pd.DataFrame(rows)
        df.to_csv(csv, index=False)
        cur = pd.DataFrame(res)
        cur = cur[cur.get("val_f1").notna()] if "val_f1" in cur else cur
        msg = " ".join(f"ic{ic}: val_f1={cur[cur.image_cues == ic].val_f1.max():.3f}"
                       for ic in (0, 1) if len(cur))
        log(f"{tag} ({gi}/{len(geoms)-1}) {time.time()-t0:.0f}s  frameH={cur.val_frame_H.iloc[0]:.3f} "
            f"valEvH={cur.val_events_with_H.iloc[0]}/81  {msg}")

        if tag == "G000":
            # Stage 0: untuned default -> one-time test
            for ic in (0, 1):
                import io, contextlib
                with contextlib.redirect_stdout(io.StringIO()):
                    r = pc.main(cls_argv(ptag, DEFAULT_CLS, ic, f"_default_ic{ic}", final=True))
                summary[f"untuned_ic{ic}"] = dict(val=r["val"], test=r["test"], survival=r["survival"])
                log(f"UNTUNED ic{ic}: val_f1={r['val']['macro_f1']:.4f}  TEST macro_f1={r['test']['macro_f1']:.4f}")
            json.dump(summary, open(TUNE / "final_summary.json", "w"), indent=2, default=str)

    # Stage 2: selection on val (+train CV) only, then one-time test
    df = pd.DataFrame(rows)
    df = df[df.val_f1.notna()].copy()
    df["sel_score"] = 0.5 * df.val_f1 + 0.5 * df.train_cv_f1
    if (TUNE / "final_summary.json").exists():
        summary = json.load(open(TUNE / "final_summary.json"))
    geom_by_tag = {"tune_" + t: g for t, g in geoms}
    for ic in (0, 1):
        best = df[df.image_cues == ic].sort_values("sel_score", ascending=False).iloc[0]
        c = clss[int(best.cls_id)]
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            r = pc.main(cls_argv(best.geom, c, ic, f"_BEST_ic{ic}", final=True))
        summary[f"tuned_ic{ic}"] = dict(geom_tag=best.geom, geom=geom_by_tag.get(best.geom), cls=c,
                                        sel_score=float(best.sel_score), val=r["val"],
                                        train_cv_f1=r["train_cv_f1"], test=r["test"],
                                        survival=r["survival"], svm=r["svm"])
        log(f"TUNED ic{ic}: {best.geom} cls{int(best.cls_id)} val_f1={r['val']['macro_f1']:.4f} "
            f"cv={r['train_cv_f1']:.4f}  TEST macro_f1={r['test']['macro_f1']:.4f}")
    json.dump(summary, open(TUNE / "final_summary.json", "w"), indent=2, default=str)
    log("DONE")


if __name__ == "__main__":
    main()
