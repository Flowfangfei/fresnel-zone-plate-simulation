"""公共工具: 单位、参数、日志、版本信息. 单位约定: mm / nm."""
import json
import platform
import time
from pathlib import Path

import numpy as np

NM2MM = 1e-6
MM2NM = 1e6

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
CASES_DIR = ROOT / "cases"
VALIDATION_DIR = ROOT / "validation"


def load_global_config():
    import yaml
    with open(CONFIG_DIR / "global.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_cases():
    import csv
    cases = []
    with open(CONFIG_DIR / "cases.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cases.append({
                "case_id": row["case_id"],
                "lambda_d_nm": float(row["lambda_d_nm"]),
                "f_d_mm": float(row["f_d_mm"]),
                "lambda_i_nm": float(row["lambda_i_nm"]),
                "category": row["category"],
                "f_pred_mm": float(row["f_pred_mm"]),
                "z_max_init_mm": float(row["z_max_init_mm"]),
            })
    return cases


def _wl_str(v):
    return str(int(round(v))) if abs(v - round(v)) < 0.05 else f"{v:g}"


def case_dirname(c):
    return (f"{c['case_id']}_ld{_wl_str(c['lambda_d_nm'])}"
            f"_fd{int(round(c['f_d_mm']))}_li{_wl_str(c['lambda_i_nm'])}")


def case_dir(c):
    return CASES_DIR / case_dirname(c)


def versions():
    import scipy, h5py, matplotlib, imageio
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "h5py": h5py.__version__,
        "matplotlib": matplotlib.__version__,
        "imageio": imageio.__version__,
        "platform": platform.platform(),
    }


class RunLog:
    """逐案例运行记录, 落盘为 run_log.json."""
    def __init__(self, case_id):
        self.data = {"case_id": case_id, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "versions": versions(), "steps": [], "checks": {}}
        self._t0 = time.time()

    def step(self, name, **info):
        self.data["steps"].append({"name": name, "elapsed_s": round(time.time() - self._t0, 2), **info})
        print(f"[{self.data['case_id']}] {name} " +
              " ".join(f"{k}={v}" for k, v in info.items()), flush=True)

    def check(self, name, **info):
        self.data["checks"][name] = info

    def save(self, path):
        self.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.data["total_s"] = round(time.time() - self._t0, 2)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
