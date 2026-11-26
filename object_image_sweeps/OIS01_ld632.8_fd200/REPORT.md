# 红光设计菲涅尔波带片的物距—频率—像距研究

## 参数与计算范围

- 波带片：二值振幅型，第一带透光，60 带；
- 设计波长：$\lambda_d=632.8\ \mathrm{nm}$；
- 设计焦距：$f_d=200\ \mathrm{mm}$；
- 物距：$u=300$–$1200\ \mathrm{mm}$，等间隔 48 点；
- 入射频率：$\nu=473.755$–$563.520\ \mathrm{THz}$，等间隔 48 点，对应
  $\lambda=632.8$–$532\ \mathrm{nm}$；
- 全因子网格：$48\times48=2304$ 组物距—频率组合。

物距动画固定使用设计波长 632.8 nm。入射场采用轴上点物体的近轴球面波，波带片后
的场用轴对称标量菲涅尔–汉克尔积分计算。每组参数的数值像距定义为公式预测位置
$0.90v$–$1.10v$ 范围内轴上光强最强峰的位置，并用峰值附近三点作抛物线细化。

## 二元成像公式

入射波长为 $\lambda=c/\nu$ 时，波带片的有效主焦距近似为

$$
f_{\mathrm{eff}}(\nu)=f_d\frac{\lambda_d}{\lambda}
=f_d\frac{\lambda_d\nu}{c}.
$$

有限物距的薄元件成像关系写成

$$
\frac{1}{u}+\frac{1}{v}=\frac{1}{f_{\mathrm{eff}}(\nu)}
=\frac{c}{f_d\lambda_d\nu},
$$

即

$$
\frac{1}{v}=-\frac{1}{u}+\frac{c}{f_d\lambda_d}\frac{1}{\nu}.
$$

因此，以衍射模拟得到的 $1/v$ 为响应量，以 $1/u$ 和 $1/\nu$ 为两个解释变量，拟合

$$
\frac{1}{v}=\beta_0+\beta_u\frac{1}{u}+\beta_\nu\frac{1}{\nu}.
$$

公式给出的系数为 $\beta_0=0$、$\beta_u=-1$、
$\beta_\nu=c/(f_d\lambda_d)=2.3687773\ \mathrm{THz/mm}$。

## 结果

| 指标 | 结果 |
|---|---:|
| 回归样本数 | 2304 |
| 倒数域 $R^2$ | 0.9999998453 |
| 调整 $R^2$ | 0.9999998451 |
| $\beta_0$ | $1.5720\times10^{-7}\ \mathrm{mm^{-1}}$ |
| $\beta_u$ | -0.9988088（相对公式值偏差 -0.1191%） |
| $\beta_\nu$ | 2.3681300 THz/mm（相对公式值偏差 -0.02733%） |
| 1% 工程等效检验 | 通过；两个斜率的 95% 区间均落在公式值 ±1% 内 |
| 公式像距残差 RMSE | 0.6183 mm |
| 公式像距相对残差 RMSE | 0.07622% |
| 最大绝对相对残差 | 0.5939% |

红光设计波长下，物距从 300 mm 增至 1200 mm 时，数值像距从 598.873 mm 减至
239.994 mm。全因子网格中的最大偏差出现在 $u=300\ \mathrm{mm}$、
$\nu=563.520\ \mathrm{THz}$（$\lambda=532\ \mathrm{nm}$）：公式像距为
1149.153 mm，数值像距为 1142.328 mm，偏差为 -6.824 mm（-0.5939%）。

倒数域回归几乎解释了全部变化，两个斜率也分别在 0.12% 和 0.03% 内接近公式值，
其 95% 区间相对公式值分别为 -0.1208% 至 -0.1174%、-0.03213% 至 -0.02252%，
均落在本研究采用的 ±1% 工程等效带内。
说明该二元成像公式很好地描述了物距和频率对主像位置的联合影响。小的系统偏差来自
有限孔径下“轴上强度峰值”与理想薄元件几何像面并不完全重合，尤其在像距较长、
焦深较大的组合中更明显。因此，这组结果支持公式的函数形式和工程精度，但不把公式
视为每个有限孔径衍射峰位置的严格恒等式。

回归样本来自确定性模拟网格，不是独立随机实验。统计标准误和 95% 区间只用于描述
该网格上的拟合稳定性，不能解释为真实实验噪声下的置信度。

## 固定632.8 nm入射下的倒数线性关系

去掉频率变量并固定在波带片设计波长632.8 nm后，有效焦距保持
$f_d=200\ \mathrm{mm}$，成像关系化为

$$
\frac{1}{v}=-\frac{1}{u}+\frac{1}{f_d}.
$$

横纵坐标均使用$\mathrm{m}^{-1}$时，理论直线为
$1/v=5-1/u$。对48个衍射模拟像距做一元线性拟合，得到

$$
\frac{1}{v}=4.999113-0.999009\frac{1}{u},
\qquad R^2=0.999999935.
$$

拟合斜率与理论值$-1$的相对差为-0.0991%，截距与理论值
$5\ \mathrm{m}^{-1}$的相对差为-0.01774%；由截距反推的焦距为200.035 mm。
模拟点在倒数坐标中几乎落在同一直线上，直接显示了物距增大时像距减小的成像规律。
这些点仍是确定性衍射模拟结果，$R^2$用于描述线性程度，不代表实验噪声下的统计置信度。

## 图与数据

![物距动画关键帧](figures/OIS01_rz_object_distance_keyframes.png)

*图 1：固定 632.8 nm 入射时三个代表物距的 r-z 面归一化光强，青色虚线为数值主像面。*

![物距—像距倒数线性关系](figures/OIS01_reciprocal_object_image_relation.png)

*图 2：固定632.8 nm入射时，衍射模拟得到的$1/u$—$1/v$关系。虚线为理论关系，
实线为数值结果的一元线性拟合。*

![二元公式统计验证](figures/OIS01_bivariate_formula_validation.png)

*图 3：数值像距、公式残差、公式—模拟对照和倒数域二元回归系数。*

![物距—频率—像距函数图像](figures/OIS01_object_frequency_image_function.png)

*图 4：2304 个数值像距构成的二元函数曲面，以及五个代表频率下的 $v(u)$ 截面曲线。*

- 动画：[`OIS01_rz_object_distance_sweep_mono_wl.mp4`](animation/OIS01_rz_object_distance_sweep_mono_wl.mp4)
  与 [`GIF 预览`](animation/OIS01_rz_object_distance_sweep_mono_wl_preview.gif)；
- 固定红光的逐物距像距：
  [`OIS01_object_distance_image_metrics.csv`](derived/OIS01_object_distance_image_metrics.csv)；
- 倒数坐标图的矢量版本与拟合统计：
  [`OIS01_reciprocal_object_image_relation.svg`](figures/OIS01_reciprocal_object_image_relation.svg)、
  [`OIS01_reciprocal_object_image_statistics.json`](derived/OIS01_reciprocal_object_image_statistics.json)；
- 2304 组逐点结果：
  [`OIS01_object_frequency_image_distances.csv`](derived/OIS01_object_frequency_image_distances.csv)；
- 二元函数图像的矢量版本：
  [`OIS01_object_frequency_image_function.svg`](figures/OIS01_object_frequency_image_function.svg)；
- 回归完整统计量：
  [`OIS01_bivariate_statistics.json`](derived/OIS01_bivariate_statistics.json)；
- r-z 强度与矩阵数据：`derived/*.npz`。

## 数值校验

- r-z 快速汉克尔积分的轴上归一化曲线与开环带解析积分相比，最大相对 L2 误差为
  1.033%，低于 2% 验收阈值；
- 三组代表参数下，解析开环带轴上振幅与 131073 点径向数值积分的最大相对幅度差为
  $2.69\times10^{-6}$；
- 把主像局部扫描从 1601 点加密到 6401 点，四组抽样像距的最大变化小于
  $1.0\times10^{-5}\ \mathrm{mm}$；
- 项目传播器自测全部通过；MP4 为 H.264、1296×744、12 fps、7.83 s。

## 适用范围

模型假设理想轴对称、空气、标量近轴传播、薄波带片和轴上点物体。未包含材料色散、
波带片厚度、加工误差、偏轴像差、有限物体尺寸或部分相干性。当前统计结论只覆盖本页
列出的物距和频率范围。
