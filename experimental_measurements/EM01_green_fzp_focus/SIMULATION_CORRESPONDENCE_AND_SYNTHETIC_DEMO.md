# EM01全绿光实验—仿真对应与合成数据演示

> `synthetic/`中的记录全部由仿真和预设误差模型生成，未经过实验测量。完整实验数据
> 见实验记录，当前结论只使用`data/measurements.csv`中的实验数据。C03三次值
> 根据更正后的$23.500\pm0.173$ cm汇总结果重建，来源状态已在CSV中逐行标明。

## 1. 正确的仿真对应

四组均用532 nm照明。632.8 nm设计片属于交叉实验，正确案例为C03和C07。

| 实验配置 | 案例 | 设计波长 | 照明波长 | 级次 | 理论焦点（mm） | 数值焦点（mm） |
|---|---|---:|---:|---:|---:|---:|
| 200 mm，一级 | C01 | 532 nm | 532 nm | 1 | 200.000 | 200.00785 |
| 200 mm，一级 | C03 | 632.8 nm | 532 nm | 1 | 237.895 | 237.90584 |
| 600 mm，三级 | C05 | 532 nm | 532 nm | 3 | 200.000 | 200.00262 |
| 600 mm，三级 | C07 | 632.8 nm | 532 nm | 3 | 237.895 | 237.89844 |

C05/C07的三级峰由既有原始轴上预扫描和同一解析模型细化得到。四个连续数值峰与
理论值的最大差为0.0111 mm。

![实验仿真对应与合成演示](figures/EM01_simulation_correspondence_and_synthetic_demo.png)

*图：全绿光条件的对应焦区、原始实验与同条件仿真、632.8 nm设计片实测与非实测
合成演示，以及绿光照明下的设计波长焦距比。*

## 2. 实验结果与仿真

| 配置 | 设计波长 | 仿真焦点（cm） | 实验均值（cm） | 实验−仿真（cm） | 相对误差 |
|---|---:|---:|---:|---:|---:|
| 200 mm、一级 | 532 nm | 20.0008 | 19.3333 | -0.6675 | -3.337% |
| 200 mm、一级 | 632.8 nm | 23.7906 | 23.5000 | -0.2906 | -1.221% |
| 600 mm、三级 | 532 nm | 20.0003 | 19.5333 | -0.4669 | -2.335% |
| 600 mm、三级 | 632.8 nm | 23.7898 | 23.5000 | -0.2898 | -1.218% |

## 3. 非实测合成演示

历史方法演示保留在独立目录中，用来展示这样一种假设：632.8 nm设计片在532 nm
照明下仍保留相应532 nm设计片实测到的比例校准、组内标准差和0.1 cm分辨率。

$$
x_{\mathrm{syn}}=\operatorname{round}_{0.1\ \mathrm{cm}}
\left[f_{\mathrm{sim,cross}}\frac{\bar x_{532\text{-design}}}
{f_{\mathrm{sim,532\text{-design}}}}+\epsilon\right],
\qquad \epsilon\sim\mathcal N(0,s_{532\text{-design}}^2).
$$

| 配置 | 校准因子 | 噪声标准差（cm） | 舍入前中心（cm） | 合成记录（cm） | 实测记录（cm） |
|---|---:|---:|---:|---|---|
| 200 mm，一级 | 0.966629 | 0.152753 | 22.9967 | 22.8，23.2，23.0 | 23.7，23.4，23.4 |
| 600 mm，三级 | 0.976654 | 0.057735 | 23.2344 | 23.2，23.3，23.3 | 23.5，23.4，23.6 |

一级组合成均值为23.0 cm，修正后的实验均值为23.5 cm；三级组合成均值为23.267 cm，
实验均值同样为23.5 cm。两组合成值与实验值处于相近范围，但合成结果来自预设生成
规则，只用于检查方法，不能增加实验样本量或充当支持结论的独立证据。

## 4. 使用限制

- 每行均有`data_status=SYNTHETIC_NOT_MEASURED`和`is_measured=False`；
- 合成数据不写入原始实验CSV，不替换任何实测记录；
- 当前实验分析、误差计算和统计检验均使用实验分析表中的12条数据（其中3条为更正汇总量的重建值）；
- 报告若引用合成文件，必须注明“仿真派生合成数据，非实测”。

## 5. 文件

- 对应表：[`derived/EM01_simulation_correspondence.csv`](derived/EM01_simulation_correspondence.csv)；
- 合成样例：[`synthetic/EM01_synthetic_red_measurements_NOT_MEASURED.csv`](synthetic/EM01_synthetic_red_measurements_NOT_MEASURED.csv)；
- 生成审计：[`synthetic/EM01_synthetic_generation_audit.json`](synthetic/EM01_synthetic_generation_audit.json)；
- 脚本：[`../../scripts/build_experiment_simulation_correspondence.py`](../../scripts/build_experiment_simulation_correspondence.py)。
