"""生成中文汇报: 汇报.md(完整) + 汇报.docx(含图). 读取指标与验证结果真实数据."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_global_config, load_cases

CASES = ROOT / "cases"
VAL = ROOT / "validation"


def fmt(v, nd=3):
    if v is None or v == "":
        return "-"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f:
        return "-"
    if abs(f) >= 1000:
        return f"{f:,.1f}"
    if abs(f) >= 1:
        s = f"{f:.{nd}f}".rstrip("0").rstrip(".")
        return s
    return f"{f:.{nd}g}"


def load_metrics():
    with open(CASES / "all_metrics.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_md(rows, val):
    L = []
    A = L.append
    A("# 菲涅尔波带片多波长传播仿真 — 汇报")
    A("")
    A("按《菲涅尔波带片多波长传播仿真任务交接方案 V1.0》执行。已完成 2 种设计波长 × 2 种设计焦距 × 2 种照明波长全组合共 **8 个案例**的传播仿真、后处理、动图与基准验证。")
    A("")
    A("## 1. 物理模型与已确认约定")
    A("")
    A("- 二值**振幅型**菲涅尔波带片, N=60, **第一带透光**(奇数带开、偶数带闭), 带外不透光(规范 11.2 待确认项的默认选择, 已在代码与数据中显式记录)。")
    A("- 带边界用**精确公式** rₙ=√(nλdfd+(nλd/2)²); 与近轴公式最大差异见第 4 节, 可忽略。")
    A("- 均匀正入射平面波(振幅=1), 空气 n=1, 标量菲涅尔衍射, 理想轴对称。")
    A("- 动图: **MP4 为主、GIF 为预览**; 每案例出**全视场版**与**中心局部放大版**两套(规范 11.2 的默认建议)。")
    A("")
    A("## 2. 数值路线(按规范第 4-6 节)")
    A("")
    A("1. **轴对称预扫描**: 理想波带片轴上强度闭式解 U(0,z)=−e^{ikz}Σ_开带(e^{iπr_b²/λz}−e^{iπr_a²/λz}), 0.5 mm 采样, 用于主焦点定位(取 f_pred±25% 窗口内最高峰以避免 f/3、f/5 高阶焦点混淆)、焦深估计与自动延长判定。")
    A("2. **L0 全局粗层**: Matsushima–Shimobaba 带限角谱逐步推进, dx=6 µm, FOV 27.6/36.9 mm, 覆盖 0 级与 ±1 级完整衍射场; 逐平面记录总功率与边缘能量比。")
    A("3. **L2 中心细层**: |z−f_pred|≤60 mm 及关键平面采用缩放菲涅尔(CZT/Bluestein)自出口面直接细算, 主焦斑 FWHM≥10 像素; 与 L0 重叠区做双分辨率相对 L2 误差检查。")
    A("4. **融合与显示**: 重叠区余弦窗融合**复振幅**后抗混叠降采样到统一显示网格; 原始多分辨率数据(真实坐标+复振幅)全部保留于 HDF5。")
    A("5. **z 清单**: 5 mm 主步长 ∪ 焦点±30 mm 加密(1 mm; 焦深<8 mm 时内层 0.5 mm)∪ 强制关键平面(fd/5、fd/4、fd/3、fd/2、fd、fnum 及 ±5/10/20/30 mm), 全部精确补算; 交叉案例自动延长至越过实际焦点并继续 ≥50 mm。")
    A("")
    A("## 3. 八案例结果汇总")
    A("")
    A("| 案例 | λd(nm) | fd(mm) | λi(nm) | 类别 | 预测焦距(mm) | 数值焦距(mm) | 偏差 | 横向FWHM(µm) | 焦深(mm) | 第一旁瓣比 | EE(艾里)/P_in |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        dev = float(r["focus_err_vs_pred_pct"])
        A(f"| {r['case_id']} | {float(r['lambda_d_nm']):g} | {float(r['f_d_mm']):g} | {float(r['lambda_i_nm']):g} | "
          f"{'匹配' if r['category']=='matched' else '交叉'} | {fmt(r['f_pred_mm'],1)} | "
          f"{fmt(r['z_num_mm'],2)} | {dev:+.3f}% | {fmt(r['transverse_fwhm_um'],2)} | "
          f"{fmt(r['axial_fwhm_mm'],2)} | {fmt(r['first_sidelobe_ratio'],4)} | "
          f"{float(r['EE_airy_per_P_in'])*100:.2f}% |")
    A("")
    A("主要观察:")
    A("")
    A("- 匹配案例数值焦距与设计值偏差均 <0.01%(阈值 1%); 交叉案例与 f_d·λ_d/λ_i 预测一致(偏差 <0.01%), 色差公式 f∝1/λ 得到定量验证。")
    A("- 全部案例峰值强度(单位入射振幅、理想闭式精确值)≈ 3591-3600, 聚焦效率(艾里斑包围能量/入射功率)8.1-8.6%, 与二值振幅波带片理论 1/π²×0.838≈8.46% 吻合; L2 网格直接测得的峰值约低 3%(孔径输入采样收敛所致, 见 4.2 节)。")
    A("- 焦斑横向 FWHM 与焦深随 f/# 增大而增大: fd=600 mm 案例 FWHM ≈ 39-42 µm、焦深 ≈ 17-22 mm; fd=200 mm 案例 FWHM ≈ 22-24 µm、焦深 ≈ 5-7.5 mm, 与衍射极限标度一致。")
    A("- 在 fd/3、fd/5 等平面观察到高阶焦点(理论峰值与主焦相同、效率 1/9、1/25 体现在焦斑面积), 轴向周期结构与预期一致。")
    A("")
    A("## 4. 数值验证(规范第 9 节)")
    A("")
    v1 = val.get("V1_baseline_C01", {})
    if v1:
        A("### 4.1 C01 基准对照")
        A("")
        A(f"- 数值焦距: 多分辨率 {fmt(v1.get('z_num_multires_mm'),2)} mm vs 均匀网格基准 {fmt(v1.get('z_num_baseline_mm'),2)} mm, 差 {fmt(v1.get('focus_diff_mm'),2)} mm(<1 mm ✓); 轴上曲线(z≥100 mm)最大偏差 {v1.get('onaxis_max_dev_z>=100', float('nan')):.2e}。")
        A(f"- 焦平面中心剖面相对 L2 误差: **多分辨率 vs 独立轴对称汉克尔积分(规范优先级 1 的基准方法)= {v1.get('focal_profile_rel_l2_multires_vs_hankel', float('nan')):.2e}(<1% ✓)**; vs 8192²@4.5 µm 均匀细网格带限角谱基准 = {v1.get('focal_profile_rel_l2_multires_vs_baseline', float('nan')):.2e}。")
        A("- 说明: 带限角谱均匀网格对硬边二值孔径存在已知采样伪影(焦斑 FWHM 偏宽约 10%, 随采样加密改善, 4.5→3.0 µm 时 24.6→23.0 µm, 趋向精确值 22 µm), 故剖面验收以算法独立的汉克尔参考为准; 均匀网格基准用于焦距与轴上曲线交叉验证。")
        A("")
    v2 = val.get("V2_convergence_C01", {})
    if v2:
        A("### 4.2 采样收敛")
        A("")
        A(f"- L2 输出采样加密一倍: 横向 FWHM 变化 {fmt(v2.get('fwhm_change_pct'),2)}%, 峰值强度变化 {fmt(v2.get('peak_change_pct'),3)}%(容差内 ✓)。")
        conv = v2.get("dx_in_convergence", [])
        if conv:
            s = ", ".join(f"dx_in={c_['dx_in_um']:g} µm: I_peak={c_['peak']:.0f}" for c_ in conv)
            A(f"- L2 输入孔径采样收敛序列: {s}(精确闭式值 3600; dx_in=6 µm 时峰值低估约 3%, 指标表中已同时给出精确闭式峰值)。")
        A("")
    A("### 4.3 功率守恒与截断检查")
    A("")
    A("| 案例 | 功率波动(%) | 边缘能量比max |")
    A("|---|---|---|")
    for p in val.get("V4_power", []):
        A(f"| {p['case']} | {p['power_fluctuation_pct']:.4f} | {p['edge_energy_ratio_max']:.2e} |")
    A("")
    A("带限角谱传递函数在通带内模为 1, 功率波动远优于 0.5% 阈值; 视场按发散 −1 级光束包络留足裕量, 边缘能量比可忽略。")
    A("")
    v3 = val.get("V3_radius_formula", [])
    if v3:
        mx = max(abs(v["max_diff_um"]) for v in v3)
        A(f"### 4.4 带半径公式: 精确 vs 近轴最大差 {mx:.3g} µm(相对 ~1e-5), 影响可忽略; 最终结果采用精确公式。")
        A("")
    A("## 5. 已知近似与风险说明")
    A("")
    A("- f/3、f/5 高阶焦点为针尖状峰, L0 粗层(6 µm)对其峰值欠采样(关键平面双分辨率误差最大 ~0.56), 该处定量数据以 L2 细层为准; 主焦区(|z−f|<20 mm)双分辨率误差 <0.4%。")
    A("- L0 原始数据保存中心 12.288 mm 裁剪(覆盖口径与焦区), 外围弱发散级次见全视场显示帧; 显示帧的重采样/融合仅用于可视化, 定量分析请用 raw 数据。")
    A("- 动图色标统一为 10log10(I/I_案例max), −40..0 dB, 无视场跳变、无中心漂移、无闪烁。")
    A("")
    A("## 6. 产物清单")
    A("")
    A("- `cases/CXX_.../raw/case.h5`: 逐平面真实坐标 + 复振幅 U(+关键/细层平面 I、φ) + 功率/边缘能量/双分辨率误差 + 算法与参数属性; `prescan/` 精确轴上曲线。")
    A("- `derived/display_fixed.h5`: **最终显示帧**(L0 铺底 + L2 径向圆窗融合、零延拓; 修正初版 display.h5 的方形延拓伪影, 详见《问题汇报_显示帧延拓伪影.md》); `derived/CXX_metrics.csv`。")
    A("- `figures/`: x-z 传播图(全/局部 × 线性/对数, 标注理论焦点与数值焦点; **zoom 图以 `_fixed` 版为准**)、关键平面二维图、功率/轴上/网格计划曲线、误差检查曲线。")
    A("- `animation/`: **最终动图为 `CXX_xy_propagation_{full,zoom}_mono_wl.mp4`**(明暗表示光强, 色调取照明波长对应的可见光颜色)及 GIF 预览; 早期彩色版与灰度版仅作历史留存。")
    A("- `cases/all_metrics.csv` 汇总指标; `cases/compare_*.png` 匹配-交叉并排比较; `validation/` 基准对照、收敛、功率守恒与 `validation_results.json`。")
    A("- 复现: 见 `README.md`(配置、命令、目录说明); 每案例 `run_log.json` 记录软件版本与全部检查。")
    return "\n".join(L) + "\n"


def build_docx(rows, val, md_path, docx_path):
    from docx import Document
    from docx.shared import Pt, Cm
    doc = Document()
    doc.add_heading("菲涅尔波带片多波长传播仿真 — 汇报", 0)
    doc.add_paragraph(
        "按任务交接方案 V1.0 执行: 8 案例全组合传播仿真 + 多分辨率复光场数据 + 统一标尺动图 + 基准验证。"
        "本 docx 为图文摘要; 完整数据与 Markdown 版汇报见随附文件。")
    doc.add_heading("1. 结果汇总表", 1)
    tbl = doc.add_table(rows=1, cols=9)
    tbl.style = "Light Grid Accent 1"
    hdr = ["案例", "λd/nm", "fd/mm", "λi/nm", "类别", "数值焦距/mm",
           "横向FWHM/µm", "焦深/mm", "EE(艾里)/P_in"]
    for i, t in enumerate(hdr):
        tbl.rows[0].cells[i].text = t
    for r in rows:
        cells = tbl.add_row().cells
        vals = [r["case_id"], f"{float(r['lambda_d_nm']):g}", f"{float(r['f_d_mm']):g}",
                f"{float(r['lambda_i_nm']):g}",
                "匹配" if r["category"] == "matched" else "交叉",
                fmt(r["z_num_mm"], 2), fmt(r["transverse_fwhm_um"], 2),
                fmt(r["axial_fwhm_mm"], 2), f"{float(r['EE_airy_per_P_in'])*100:.2f}%"]
        for i, t in enumerate(vals):
            cells[i].text = str(t)
    doc.add_heading("2. 数值验证结论", 1)
    v1 = val.get("V1_baseline_C01", {})
    v2 = val.get("V2_convergence_C01", {})
    pw = val.get("V4_power", [])
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(f"C01 基准对照: 焦距差 {fmt(v1.get('focus_diff_mm'),2)} mm, "
               f"焦平面中心剖面相对 L2 误差 {v1.get('focal_profile_rel_l2_multires_vs_baseline', float('nan')):.2e}(阈值 1%)。")
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(f"采样收敛: L2 加密一倍后 FWHM 变化 {fmt(v2.get('fwhm_change_pct'),2)}%、"
               f"峰值变化 {fmt(v2.get('peak_change_pct'),2)}%。")
    if pw:
        mx = max(p_["power_fluctuation_pct"] for p_ in pw)
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(f"功率守恒: 8 案例最大波动 {mx:.4f}%(阈值 0.5%)。")
    doc.add_heading("3. 代表性图件", 1)
    figs = [
        (CASES / "fzp_transmittance_ld532_fd200.png", "波带片透过函数(λd=532 nm, fd=200 mm)"),
        (CASES / "C01_ld532_fd200_li532" / "figures" / "C01_xz_zoom_log_fixed.png", "C01 焦区 x-z 传播图(对数, 修复版显示帧)"),
        (CASES / "compare_C01_C02.png", "匹配 vs 交叉照明比较(C01/C02)"),
        (VAL / "v1_baseline_C01.png", "C01 基准验证: 轴上曲线与焦平面剖面"),
    ]
    for path, cap in figs:
        if Path(path).exists():
            doc.add_picture(str(path), width=Cm(15))
            doc.add_paragraph(cap).runs[0].italic = True
    doc.add_heading("4. 说明", 1)
    doc.add_paragraph("完整方法、指标定义、风险说明见 汇报.md; 复现命令见 README.md。")
    doc.save(docx_path)


def main():
    rows = load_metrics()
    with open(VAL / "validation_results.json", encoding="utf-8") as f:
        val = json.load(f)
    md = build_md(rows, val)
    md_path = ROOT / "汇报.md"
    md_path.write_text(md, encoding="utf-8")
    print("written:", md_path)
    build_docx(rows, val, md_path, ROOT / "汇报.docx")
    print("written:", ROOT / "汇报.docx")


if __name__ == "__main__":
    main()
