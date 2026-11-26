# 菲涅尔波带片多波长传播仿真

> **修订说明(2026-07-29)**: 初版派生显示帧存在"L2 方形块插值延拓伪影", 已修复。
> **最终动图为 `animation/CXX_xy_propagation_{full,zoom}_mono_wl.mp4`**(明暗表示光强、色调取照明波长颜色),
> 最终显示帧为 `derived/display_fixed.h5`。详见 [归档文件说明](docs/文件说明.md) 与
> [显示帧修复报告](docs/问题汇报_显示帧延拓伪影.md)。raw 数据与定量指标不受该问题影响。

按《菲涅尔波带片多波长传播仿真任务交接方案 V1.0》实施。完成 2 种设计波长
(532/632.8 nm)× 2 种设计焦距 (200/600 mm)× 2 种照明波长的全组合传播仿真, 共 8 个案例。

## 物理模型与约定

- 二值**振幅型**菲涅尔波带片, 波带数 N=60, **第一带透光**(奇数带开、偶数带闭), 带外不透光。
- 带边界采用**精确公式** `r_n = sqrt(n·λd·fd + (n·λd/2)²)`; 近轴公式差异 < 0.001%(见 validation)。
- 均匀正入射平面波, 振幅=1; 空气中标量菲涅尔衍射; 理想轴对称。
- 主焦距预测 `f_actual ≈ fd·λd/λi` 仅用于定扫描范围; 最终焦点以数值轴上峰值为准。

## 数值路线

1. **预扫描(轴对称精确解)**: 理想波带片轴上强度有闭式解
   `U(0,z) = -e^{ikz} Σ_开带 (e^{iπr_b²/λz} - e^{iπr_a²/λz})`,
   用于主焦点定位(取 f_pred ±25% 窗口内最高峰, 避开 f/3、f/5 高阶焦点的干扰)、
   焦深估计与自动延长判定(主峰后再传播 ≥50mm 且轴上强度明显衰减)。
2. **L0 全局粗层**: Matsushima-Shimobaba 带限角谱逐步推进,
   dx=6µm, N=4608(fd=200 案例, FOV 27.6mm)/ 6144(fd=600, FOV 36.9mm),
   覆盖 0 级准直光、±1 级会聚/发散光的完整衍射场; 逐平面记录总功率与边缘能量比。
3. **L2 中心细层**: |z-f_pred|≤60mm 及关键平面, 用缩放菲涅尔(CZT/Bluestein)
   从出口面直接计算, 主焦斑 FWHM ≥10 像素; 与 L0 重叠区做双分辨率相对 L2 误差检查。
4. **融合**: 显示帧在重叠区按余弦窗融合**复振幅**(中心区细层、外区粗层), 再降采样到统一显示网格。
5. z 平面清单 = 5mm 主网格 ∪ 焦点±30mm 加密(1mm, 焦深<8mm 时内层 0.5mm)∪
   强制关键平面(fd/5、fd/4、fd/3、fd/2、fd、fnum、fnum±5/10/20/30mm), 全部精确补算。

## 公开数据与复现

[八案例汇总](cases/all_metrics.csv) · [基准验证](validation/validation_results.json) · [中文报告](docs/汇报.md)。各案例提供指标、选图与最终波长色视频。原始及派生 HDF5 保存在本地归档，文件大小和 SHA-256 见 [数据清单](data-manifest-sha256.csv)。下方目录同时列出运行脚本后产生的文件。

## 目录结构

```
fzp_simulation/
├─ config/            global.yaml(全部可调参数), cases.csv(8 案例矩阵)
├─ scripts/           全部源代码(见下)
├─ cases/
│  ├─ C01_ld532_fd200_li532/
│  │  ├─ raw/case.h5         原始数据: 出口面、预扫描、L0/L2 逐平面复振幅+真实坐标+误差
│  │  ├─ derived/display.h5  统一标尺显示帧(全视场/局部放大两套)
│  │  ├─ derived/CXX_metrics.csv
│  │  ├─ figures/            x-z 图(线性/对数)、关键平面图、功率/误差曲线
│  │  ├─ animation/          CXX_xy_propagation_{full,zoom}.mp4 + GIF 预览
│  │  └─ run_log.json
│  ├─ ... C08 ...
│  ├─ all_metrics.csv        汇总指标
│  ├─ compare_*.png          匹配 vs 交叉并排比较
│  └─ fzp_transmittance_*.png
├─ validation/        基准对照(8192²@4.5µm 均匀细网格)、收敛性、功率守恒、report
├─ frequency_sweeps/  入射频率连续扫描的 r-z 面光强数据、动图与关键帧
├─ object_image_sweeps/ 有限物距 r-z 动图、物距—频率像距网格与统计验证
├─ experimental_measurements/ 实测焦距数据、统计分析、图表与复测建议
├─ requirements.txt
└─ README.md
```

## 运行方法

```bash
# 环境(已含 numpy/scipy/matplotlib/h5py; 动图需要 imageio-ffmpeg)
python -m venv .venv --system-site-packages
.venv/Scripts/pip install -r requirements.txt   # Windows; Linux 用 .venv/bin/pip

# 自测(传播器正确性)
.venv/Scripts/python scripts/selftest.py

# 单案例 / 批量
.venv/Scripts/python scripts/run_case.py --case C01
.venv/Scripts/python scripts/run_all.py            # 8 案例顺序批量

# 指标汇总 / 后处理(图+动图) / 基准验证
.venv/Scripts/python scripts/metrics.py
.venv/Scripts/python scripts/postprocess.py        # 可加案例号只处理部分
.venv/Scripts/python scripts/validate.py

# 红光设计波带片（632.8 nm、200 mm）的入射频率扫描
.venv/Scripts/python scripts/make_rz_frequency_sweep.py

# 同一波带片的物距扫描、全因子物距—频率像距模拟和二元统计验证
.venv/Scripts/python scripts/make_object_image_frequency_study.py

# 固定632.8 nm入射，只画1/u与1/v的倒数线性关系
.venv/Scripts/python scripts/plot_object_image_reciprocal_relation.py

# 固定532 nm绿光照明的实测焦距数据分析
.venv/Scripts/python scripts/analyze_green_fzp_experiment.py
```

修改 `config/global.yaml` 可调整网格、步长、加密范围、显示范围等;
修改后重跑对应案例即可(一键重跑, 运行参数与软件版本见各案例 run_log.json)。

## 入射频率扫描扩展

`scripts/make_rz_frequency_sweep.py` 对设计波长 632.8 nm、设计焦距 200 mm 的
二值振幅型波带片做轴对称 r-z 面扫描。默认入射频率在 473.76–563.52 THz 间
等间隔变化，对应波长由 632.8 nm 变到 532 nm；每帧均由菲涅尔–汉克尔积分重新计算。
产物位于 `frequency_sweeps/FS01_ld632.8_fd200/`，包括 MP4、GIF 预览、关键帧总览、
压缩强度数据、参数 JSON 和逐频率焦点 CSV。

## 有限物距与二元成像关系扩展

`scripts/make_object_image_frequency_study.py` 将入射平面波改为轴上点物体产生的近轴
球面波。默认在 300–1200 mm 间取 48 个物距，生成固定 632.8 nm 入射的 r-z 面光强
动图和逐物距数值像距；再与 473.76–563.52 THz 的 48 个频率组成 2304 组全因子
网格，由轴上衍射积分逐点寻找主像位置。结果位于
`object_image_sweeps/OIS01_ld632.8_fd200/`，其中 `REPORT.md` 给出
$1/v=-1/u+[c/(f_d\lambda_d)]/\nu$ 的倒数域二元回归验证和适用范围。

若只考察物距变量，`scripts/plot_object_image_reciprocal_relation.py`使用固定632.8 nm
入射的48组数值像距，以$1/u$和$1/v$为横纵坐标绘制一元直线关系，并给出理论直线、
数值拟合、$R^2$和由截距反推的有效焦距。

## 实测焦距数据分析

`experimental_measurements/EM01_green_fzp_focus/` 保存用户提供的全绿光实验数据：
四组均用532 nm照明，其中632.8 nm设计片构成交叉实验。分析覆盖四组技术重复的
描述统计、重复性、相对色差—级次理论焦点的误差、配置×设计波长二因素分析和系统
偏差讨论。C03采用用户更正的$23.500\pm0.173$ cm汇总结果，其重建数据来源已在CSV
中明确标记。分析数据、派生统计量、中文总图及复测建议均在该目录中。

同目录的 `SIMULATION_CORRESPONDENCE_AND_SYNTHETIC_DEMO.md` 将四组实验与既有
C01/C03/C05/C07匹配/交叉仿真一一对应，并保留严格标注为
`SYNTHETIC_NOT_MEASURED`的历史方法演示。实验表共 12 行，其中 9 行来自逐次读数，C03 的 3 行由更正后的均值与标准差重建。红光合成数据单独保存。

## 数据说明

- `raw/case.h5`: 每平面组 `L0/zNNNN`、`L2/zNNNN`, 含 `x_mm`(真实坐标)、`U`(复振幅, complex64)、
  关键/细层平面另含 `I`、`phi`; 属性含 z、视场、采样间距、网格等级、算法、总功率、
  边缘能量比、双分辨率误差、耗时。L0 全分辨率计算后保存中心 2048²(12.288mm)裁剪
  (覆盖波带片口径与焦区); 外围弱场见显示帧。
- `prescan/I_onaxis_exact`: 精确轴上强度曲线(0.5mm 采样), 是焦点定位与焦深的基准。
- 色标: 动图统一为 `10log10(I/I_案例全局max)`, -40..0 dB; 跨案例比较图用各自归一曲线并注明。
- 已知近似: 显示帧的重采样/融合仅用于可视化; 定量分析请用 raw 数据。
  f/3、f/5 高阶焦点为针尖状峰(理论高度与主焦相同, 效率 1/9、1/25 体现在面积上),
  L0 粗网格对其峰值欠采样属预期, 主焦区(z≥100mm)与精确解偏差 < 0.1%。
