"""传播算法:
1. BandLimitedAS   — Matsushima-Shimobaba 带限角谱, 逐步推进, 全局粗层 L0.
2. scaled_fresnel_czt — 缩放菲涅尔(Bluestein/chirp-z), 出口面直接到任意 z, 中心细层 L2.
3. hankel_fresnel  — 轴对称菲涅尔-汉克尔直接积分, 预扫描与基准验证.
所有数组采用"中心排序"(x = (arange(N)-N//2)*dx), FFT 前后做 ifftshift/fftshift.
"""
import numpy as np
from scipy.special import j0
from scipy.signal import CZT


# ---------------------------------------------------------------- 工具
def centered_coords(n, dx):
    return (np.arange(n) - n // 2) * dx


def radial_profile(U, x, y, bin_width=None):
    """复振幅的径向强度剖面(方位平均). 返回 r_bins, I_mean(r).
    bin_width: 径向 bin 宽(mm), 缺省取像素间距; 细 bin 用于 FWHM 精确测量."""
    r = np.hypot(x[:, None], y[None, :])
    I = np.abs(U) ** 2
    dx = x[1] - x[0]
    bw = bin_width if bin_width else dx
    r_max = min(x.max(), y.max())
    n_bins = max(int(r_max / bw), 8)
    edges = np.linspace(0, r_max, n_bins + 1)
    inds = np.clip(np.digitize(r.ravel(), edges) - 1, 0, n_bins - 1)
    sums = np.bincount(inds, weights=I.ravel(), minlength=n_bins)
    cnts = np.bincount(inds, minlength=n_bins)
    valid = cnts > 0                       # 剔除空 bin(细 bin 下笛卡尔采样径向距离离散)
    prof = np.zeros(n_bins)
    prof[valid] = sums[valid] / cnts[valid]
    r_mid = 0.5 * (edges[:-1] + edges[1:])
    return r_mid[valid], prof[valid]


# ---------------------------------------------------------------- 1) 带限角谱
class BandLimitedAS:
    """固定采样 dx 的带限角谱步进传播器.
    内部全程使用非移位(fftfreq)序, 避免每步三次全数组移位;
    输入/输出数组均为非移位序(坐标 x = fftfreq(n)*n*dx), 展示时用 np.fft.fftshift.
    """

    def __init__(self, n, dx_mm, lam_mm, dtype=np.complex64, cache_size=4):
        self.n, self.dx, self.lam = n, dx_mm, lam_mm
        self.dtype = dtype
        fx = np.fft.fftfreq(n, d=dx_mm)
        self.FX, self.FY = np.meshgrid(fx, fx, indexing="xy")
        self._cache = {}
        self._cache_order = []
        self._cache_size = cache_size

    def transfer(self, dz):
        key = round(float(dz), 6)
        if key in self._cache:
            return self._cache[key]
        lam = self.lam
        du = 1.0 / (self.n * self.dx)
        S = 1.0 + (2.0 * du * dz) ** 2
        f2 = self.FX ** 2 + self.FY ** 2
        band = ((S * self.FX ** 2 + self.FY ** 2) <= 1.0 / lam ** 2) & \
               ((self.FX ** 2 + S * self.FY ** 2) <= 1.0 / lam ** 2)
        root = np.zeros_like(f2)
        root[band] = np.sqrt(np.maximum(1.0 / lam ** 2 - f2[band], 0.0))
        H = np.zeros(f2.shape, dtype=np.complex64)
        H[band] = np.exp(2j * np.pi * dz * root[band])
        self._cache[key] = H
        self._cache_order.append(key)
        while len(self._cache_order) > self._cache_size:
            old = self._cache_order.pop(0)
            if old != key:
                self._cache.pop(old, None)
        return H

    def step(self, U_unshifted, dz):
        """非移位序复振幅推进 dz (mm), 原数组不被修改."""
        A = np.fft.fft2(U_unshifted)
        A *= self.transfer(dz)
        return np.fft.ifft2(A).astype(self.dtype)


def unshifted_coords(n, dx):
    """与 np.fft.fftfreq 一致的物理坐标序."""
    return np.fft.fftfreq(n, d=1.0 / (n * dx))



# ---------------------------------------------------------------- 2) 缩放菲涅尔 CZT
def _czt_axis(g, dx1, dx2, z, lam, n_out, axis):
    """沿 axis 做带中心偏移的缩放傅里叶变换(菲涅尔核中的 FT 部分)."""
    n1 = g.shape[axis]
    Delta = dx1 * dx2 / (lam * z)
    w = np.exp(-2j * np.pi * Delta)
    m = np.arange(n1)
    p = np.arange(n_out)
    pre = np.exp(1j * np.pi * m * n_out * Delta)      # e^{+i pi m N2 Delta}
    post = np.exp(1j * np.pi * p * n1 * Delta)        # e^{+i pi p N1 Delta}
    const = np.exp(-1j * np.pi * n1 * n_out * Delta / 2.0)
    shape = [1] * g.ndim
    shape[axis] = n1
    g = g * pre.reshape(shape)
    czt = CZT(n1, n_out, w)
    out = czt(g, axis=axis)
    shape[axis] = n_out
    return out * post.reshape(shape) * const


def scaled_fresnel_czt(U1, dx1, dx2, z, lam, n_out):
    """缩放菲涅尔衍射: U1(中心排序, 采样 dx1) -> z 处 U2(n_out x n_out, 采样 dx2).
    返回 U2, x2 (坐标数组)."""
    k = 2.0 * np.pi / lam
    n1 = U1.shape[0]
    x1 = centered_coords(n1, dx1)
    chirp1 = np.exp(1j * np.pi * (x1[:, None] ** 2 + x1[None, :] ** 2) / (lam * z))
    g = U1.astype(np.complex128) * chirp1 * dx1 * dx1
    tmp = _czt_axis(g, dx1, dx2, z, lam, n_out, axis=1)
    tmp = _czt_axis(tmp, dx1, dx2, z, lam, n_out, axis=0)
    x2 = centered_coords(n_out, dx2)
    pref = np.exp(1j * k * z) / (1j * lam * z)
    chirp2 = np.exp(1j * np.pi * (x2[:, None] ** 2 + x2[None, :] ** 2) / (lam * z))
    return (pref * chirp2 * tmp).astype(np.complex64), x2


# ---------------------------------------------------------------- 3) 轴对称菲涅尔-汉克尔
def hankel_on_axis(edges, z_array, lam, first_zone="open"):
    """轴上复振幅 U(0,z) 精确闭式解.
    t(r) 分带常数 => 每个开带 ∫ e^{i pi r^2/(lam z)} r dr 解析可积:
    U(0,z) = -e^{ikz} * sum_open_zones ( e^{i pi r_b^2/(lam z)} - e^{i pi r_a^2/(lam z)} )
    edges: 带边界 r_1..r_N (mm); r_0 = 0; first_zone='open' 表示奇数带透光.
    """
    edges = np.asarray(edges, dtype=float)
    r2 = edges ** 2
    r2 = np.concatenate([[0.0], r2])
    n_idx = np.arange(1, len(r2))          # 带序号 1..N
    open_mask = (n_idx % 2 == 1) if first_zone == "open" else (n_idx % 2 == 0)
    ra2, rb2 = r2[:-1][open_mask], r2[1:][open_mask]
    z_array = np.atleast_1d(np.asarray(z_array, dtype=float))
    k = 2.0 * np.pi / lam
    pa = np.exp(1j * np.pi * ra2[None, :] / (lam * z_array[:, None]))
    pb = np.exp(1j * np.pi * rb2[None, :] / (lam * z_array[:, None]))
    return -np.exp(1j * k * z_array) * np.sum(pb - pa, axis=1)


def hankel_radial(t_r, r, r_out, z, lam):
    """单平面径向复振幅 U(r_out, z): J0 矩阵积分."""
    r = np.asarray(r, dtype=float)
    dr = r[1] - r[0]
    w = np.ones_like(r)
    w[0] = w[-1] = 0.5
    k = 2.0 * np.pi / lam
    A = t_r * np.exp(1j * np.pi * r ** 2 / (lam * z)) * r * w * dr
    J = j0(2.0 * np.pi * np.outer(r_out, r) / (lam * z))
    integ = J @ A
    pref = (2.0 * np.pi * np.exp(1j * k * z) / (1j * lam * z))
    return pref * np.exp(1j * np.pi * r_out ** 2 / (lam * z)) * integ
