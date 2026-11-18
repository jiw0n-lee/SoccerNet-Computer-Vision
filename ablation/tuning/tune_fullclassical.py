# NOTE: server-side search script (docker, /workspace paths, 100+ CPU cores, original module layout src/pure_v2/).
#       Kept as a record of the hyper-parameter search; not needed to reproduce the final numbers
#       (use ablation/reported_methods/run_final.py).
"""
FULLY classical pipeline: YOLO replaced by classical blob player detection.
No deep learning anywhere (no CCBV, no calib_*, no YOLO).

Steps
  1. classical player caches (2 detector variants)
  2. top-6 geometry configs of rounds 1+2 (selected earlier on val+trainCV) re-run with classical players
  3. shared classify configs x {geometry-only, +image cues}  -> VAL ONLY
  4. best per track by 0.5*val F1 + 0.5*train-CV F1 -> one-time TEST
Output: /workspace/results/pure_v2/tuning_fullclassical/
"""
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path("/workspace")
OUT = ROOT / "results/pure_v2/tuning_fullclassical"
OUT.mkdir(parents=True, exist_ok=True)

DETECTORS = {
    "cp_nosplit": ["--split", "0"],
    "cp_split": ["--min-in-field", "0.8", "--split-min-aspect", "0.6"],
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_cls_job(job):
    det, tag, ci, c, ic = job
    os.environ["PURE_PLAYER_FILE"] = str(ROOT / f"results/pure_v2/{det}.csv")
    import importlib
    import io
    import contextlib
    import pure_classify as pc
    pc.PLAYER_FILE = Path(os.environ["PURE_PLAYER_FILE"])
    argv = ["--tag", tag, "--image-cues", str(ic), "--out-suffix", f"_c{ci:02d}_ic{ic}", "--quiet"]
    for k, v in c.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = pc.main(argv)
        return dict(det=det, geom=tag, cls_id=ci, image_cues=ic, val_f1=r["val"]["macro_f1"],
                    train_cv_f1=r["train_cv_f1"], val_events_with_H=r["survival"]["val"]["events_with_H"])
    except Exception as e:
        return dict(det=det, geom=tag, cls_id=ci, image_cues=ic, error=str(e)[-200:])


def main():
    sys.path.insert(0, str(ROOT / "src/pure_v2"))
    # 1. classical player caches
    for det, args in DETECTORS.items():
        p = ROOT / f"results/pure_v2/{det}.csv"
        if not p.exists():
            log("detecting players:", det)
            subprocess.run(["python", str(ROOT / "src/pure_v2/classical_players.py"), "--out", str(p)] + args,
                           check=True)
    # 2. geometry configs
    allr = pd.read_csv(ROOT / "results/pure_v2/tuning_round2/all_rounds.csv")
    allr = allr[allr.val_f1.notna()]
    top = allr.groupby("geom").sel_score.max().sort_values(ascending=False).head(6).index.tolist()
    s1 = json.load(open(ROOT / "results/pure_v2/tuning/search_space.json"))
    s2 = json.load(open(ROOT / "results/pure_v2/tuning_round2/search_space.json"))
    gmap = {**{"tune_" + k: v for k, v in s1["geoms"].items()}, **{"tune2_" + k: v for k, v in s2["geoms"].items()}}
    clss = s1["cls"]
    log("geometries:", top)

    rows = []
    for det in DETECTORS:
        env = dict(os.environ, PURE_PLAYER_FILE=str(ROOT / f"results/pure_v2/{det}.csv"), PYTHONWARNINGS="ignore")
        for g in top:
            tag = f"fc_{det}_{g}"
            if not (ROOT / f"results/pure_v2/{tag}/candidates.pkl").exists():
                argv = ["python", str(ROOT / "src/pure_v2/pure_geometry.py"), "--tag", tag, "--workers", "110"]
                for k, v in gmap[g].items():
                    argv += ["--" + k.replace("_", "-"), str(v)]
                with open(ROOT / f"logs/pure_v2/{tag}.log", "w") as f:
                    subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
            jobs = [(det, tag, ci, c, ic) for ci, c in enumerate(clss) for ic in (0, 1)]
            with Pool(26) as pool:
                res = pool.map(run_cls_job, jobs)
            for r in res:
                r["src_geom"] = g
            rows += res
            cur = pd.DataFrame(res)
            log(f"{tag}: " + " ".join(f"ic{ic} val_f1={cur[cur.image_cues == ic].val_f1.max():.3f}"
                                      for ic in (0, 1)) + f" valEvH={cur.val_events_with_H.iloc[0]}/81")
            pd.DataFrame(rows).to_csv(OUT / "all_experiments.csv", index=False)

    # 4. select on val + train CV, test once
    df = pd.DataFrame(rows)
    df = df[df.val_f1.notna()].copy()
    df["sel_score"] = 0.5 * df.val_f1 + 0.5 * df.train_cv_f1
    summary = {}
    import contextlib
    import io
    for ic in (0, 1):
        b = df[df.image_cues == ic].sort_values("sel_score", ascending=False).iloc[0]
        os.environ["PURE_PLAYER_FILE"] = str(ROOT / f"results/pure_v2/{b.det}.csv")
        import pure_classify as pc
        pc.PLAYER_FILE = Path(os.environ["PURE_PLAYER_FILE"])
        c = clss[int(b.cls_id)]
        argv = ["--tag", b.geom, "--image-cues", str(ic), "--out-suffix", f"_FINAL_ic{ic}", "--quiet", "--final"]
        for k, v in c.items():
            argv += ["--" + k.replace("_", "-"), str(v)]
        with contextlib.redirect_stdout(io.StringIO()):
            r = pc.main(argv)
        summary[f"fullclassical_ic{ic}"] = dict(detector=b.det, geom_tag=b.geom, geom=gmap[b.src_geom], cls=c,
                                                sel_score=float(b.sel_score), val=r["val"],
                                                train_cv_f1=r["train_cv_f1"], test=r["test"],
                                                survival=r["survival"], svm=r["svm"])
        log(f"FULL-CLASSICAL ic{ic}: {b.geom} cls{int(b.cls_id)} val_f1={r['val']['macro_f1']:.4f} "
            f"cv={r['train_cv_f1']:.4f} TEST macro_f1={r['test']['macro_f1']:.4f} "
            f"acc={r['test']['accuracy']:.4f} testEvH={r['survival']['test']['events_with_H']}/75")
    json.dump(summary, open(OUT / "final_summary.json", "w"), indent=2, default=str)
    log("DONE")


if __name__ == "__main__":
    main()
