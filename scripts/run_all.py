"""批量运行全部 8 个案例(顺序执行), 结果写入 summary/batch_summary.json."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_global_config, load_cases, ROOT
from run_case import run_case

if __name__ == "__main__":
    cfg = load_global_config()
    cases = load_cases()
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    results = []
    t0 = time.time()
    for c in cases:
        if only and c["case_id"] not in only:
            continue
        try:
            res = run_case(c, cfg)
            res["status"] = "ok"
        except Exception as e:
            res = {"case_id": c["case_id"], "status": f"FAILED: {e!r}"}
            import traceback
            traceback.print_exc()
        results.append(res)
        print("=== batch progress:", res, flush=True)
    out = ROOT / "cases"
    out.mkdir(exist_ok=True)
    with open(out / "batch_summary.json", "w", encoding="utf-8") as f:
        json.dump({"results": results, "total_min": (time.time() - t0) / 60},
                  f, ensure_ascii=False, indent=2)
    print("batch done, total min =", (time.time() - t0) / 60)
