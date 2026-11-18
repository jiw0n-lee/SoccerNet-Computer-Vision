# NOTE: server-side search script (docker, /workspace paths, 100+ CPU cores, original module layout src/pure_v2/).
#       Kept as a record of the hyper-parameter search; not needed to reproduce the final numbers
#       (use ablation/reported_methods/run_final.py).
"""
Round 2 tuner: centre-circle ellipse hypotheses on top of the best round-1 geometry configs.
Waits for round 1 to finish, then:
  * top-8 round-1 geometry configs (by selection score) x ellipse variants  -> VAL ONLY
  * overall best (round1 U round2) per track by selection score -> one-time TEST
Selection score = 0.5 * val Macro-F1 + 0.5 * train 5-fold CV Macro-F1  (test never used).
"""
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/workspace/src/pure_v2")
import pure_classify as pc  # noqa: E402
import tune_pure_v2 as t1  # noqa: E402

ROOT = Path("/workspace")
R1 = ROOT / "results/pure_v2/tuning"
R2 = ROOT / "results/pure_v2/tuning_round2"
R2.mkdir(parents=True, exist_ok=True)
log = t1.log

ELL_SPACE = dict(ell_min_support=[0.3, 0.35, 0.45], ell_max_tilt=[20.0, 25.0, 35.0],
                 ell_max_resid=[1.0, 1.2, 1.6], ell_line_span=[30, 40, 60])


def main():
    while True:
        f = R1 / "final_summary.json"
        if f.exists() and "tuned_ic1" in json.load(open(f)):
            break
        time.sleep(60)
    log("round 1 finished -> starting round 2")
    space = json.load(open(R1 / "search_space.json"))
    clss = space["cls"]
    r1 = pd.read_csv(R1 / "all_experiments.csv")
    r1 = r1[r1.val_f1.notna()].copy()
    r1["sel_score"] = 0.5 * r1.val_f1 + 0.5 * r1.train_cv_f1
    top = r1.groupby("geom").sel_score.max().sort_values(ascending=False).head(8).index.tolist()
    log("top round-1 geometries:", top)

    rng = random.Random(1)
    geoms = []
    for gtag in top:
        base = dict(space["geoms"][gtag.replace("tune_", "")])
        variants = [dict(ellipse=1)] + [dict(ellipse=1, **{k: rng.choice(v) for k, v in ELL_SPACE.items()})
                                        for _ in range(3)]
        for vi, v in enumerate(variants):
            geoms.append((f"E_{gtag.replace('tune_', '')}_{vi}", {**base, **v}))
    json.dump(dict(geoms=dict(geoms), cls=clss), open(R2 / "search_space.json", "w"), indent=2)

    csv = R2 / "all_experiments.csv"
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {r["geom"] for r in rows}
    for gi, (tag, g) in enumerate(geoms):
        ptag = "tune2_" + tag
        if ptag in done:
            continue
        t0 = time.time()
        if not t1.run_geom(g, ptag):
            log(tag, "GEOMETRY FAILED")
            continue
        jobs = [(ptag, ci, c, ic) for ci, c in enumerate(clss) for ic in (0, 1)]
        with Pool(26) as pool:
            res = pool.map(t1.run_cls, jobs)
        for r in res:
            r.update({"g_" + k: v for k, v in g.items()})
        rows += res
        pd.DataFrame(rows).to_csv(csv, index=False)
        cur = pd.DataFrame(res)
        cur = cur[cur.val_f1.notna()]
        log(f"{tag} ({gi + 1}/{len(geoms)}) {time.time() - t0:.0f}s frameH={cur.val_frame_H.iloc[0]:.3f} "
            f"valEvH={cur.val_events_with_H.iloc[0]}/81  "
            + " ".join(f"ic{ic}: val_f1={cur[cur.image_cues == ic].val_f1.max():.3f}" for ic in (0, 1)))

    # ---- overall selection (round1 U round2), val + train-CV only
    r2 = pd.DataFrame(rows)
    r2 = r2[r2.val_f1.notna()].copy()
    r2["sel_score"] = 0.5 * r2.val_f1 + 0.5 * r2.train_cv_f1
    allr = pd.concat([r1.assign(round=1), r2.assign(round=2)], ignore_index=True)
    allr.to_csv(R2 / "all_rounds.csv", index=False)
    summary = json.load(open(R1 / "final_summary.json"))
    gmap = {**{"tune_" + k: v for k, v in space["geoms"].items()},
            **{"tune2_" + k: v for k, v in dict(geoms).items()}}
    for ic in (0, 1):
        best = allr[allr.image_cues == ic].sort_values("sel_score", ascending=False).iloc[0]
        c = clss[int(best.cls_id)]
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            r = pc.main(t1.cls_argv(best.geom, c, ic, f"_OVERALL_ic{ic}", final=True))
        summary[f"overall_best_ic{ic}"] = dict(round=int(best["round"]), geom_tag=best.geom,
                                               geom=gmap.get(best.geom), cls=c,
                                               sel_score=float(best.sel_score), val=r["val"],
                                               train_cv_f1=r["train_cv_f1"], test=r["test"],
                                               survival=r["survival"], svm=r["svm"])
        log(f"OVERALL BEST ic{ic}: round{int(best['round'])} {best.geom} cls{int(best.cls_id)} "
            f"val_f1={r['val']['macro_f1']:.4f} cv={r['train_cv_f1']:.4f} "
            f"TEST macro_f1={r['test']['macro_f1']:.4f} acc={r['test']['accuracy']:.4f} "
            f"testEvH={r['survival']['test']['events_with_H']}/75")
    json.dump(summary, open(R2 / "final_summary.json", "w"), indent=2, default=str)
    log("DONE")


if __name__ == "__main__":
    main()
