import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.vision.models import vgg16
import numpy as np
from scipy.ndimage.filters import gaussian_filter
import lpips  # 需要先安装：pip install lpips
import torch

def calculate_ssim(img1, img2, window_size=11, size_average=True, full=False,
                   C1=0.01 ** 2, C2=0.03 ** 2):
    """
    计算结构相似性指数(SSIM)

    参数:
        img1: 原始图像或一组图像
        img2: 预测/重建的图像或一组图像
        window_size: 高斯窗口的大小 (默认: 11)
        size_average: 是否对批次进行平均 (默认: True)
        full: 是否返回亮度、对比度和结构对比度 (默认: False)
        C1: 稳定亮度的常数 (默认: 0.01²)
        C2: 稳定对比度的常数 (默认: 0.03²)

    返回:
        SSIM值，范围为[-1, 1]，值越接近1表示相似度越高
    """

    # 检查输入维度
    if img1.ndim == 2:
        img1 = img1[:, :, np.newaxis]
        img2 = img2[:, :, np.newaxis]

    # 批次大小、通道数、高度、宽度
    if img1.ndim == 3:  # 单张图像 [H, W, C]
        img1 = img1[np.newaxis, :]
        img2 = img2[np.newaxis, :]
    # 现在输入应该是 [N, H, W, C]
    n_batches, height, width, n_channels = img1.shape

    # 创建高斯核
    def create_gaussian_kernel(size, sigma=1.5):
        """创建高斯核"""
        coords = np.arange(size, dtype=np.float32) - (size - 1) / 2
        g = np.exp(-(coords ** 2) / (2 * sigma ** 2))
        kernel = g[:, np.newaxis] * g[np.newaxis, :]
        return kernel / kernel.sum()

    # 获取高斯核
    gaussian_kernel = create_gaussian_kernel(window_size)
    window = np.tile(gaussian_kernel[:, :, np.newaxis, np.newaxis], (1, 1, n_channels, 1))
    window = window.transpose(3, 2, 0, 1)  # 转为 [1, C, H, W]

    # 计算均值
    mu1 = np.zeros((n_batches, n_channels, height, width))
    mu2 = np.zeros((n_batches, n_channels, height, width))

    for batch in range(n_batches):
        for channel in range(n_channels):
            mu1[batch, channel] = gaussian_filter(img1[batch, :, :, channel], sigma=1.5)
            mu2[batch, channel] = gaussian_filter(img2[batch, :, :, channel], sigma=1.5)

    # 平方均值
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    # 计算方差和协方差
    sigma1_sq = np.zeros((n_batches, n_channels, height, width))
    sigma2_sq = np.zeros((n_batches, n_channels, height, width))
    sigma12 = np.zeros((n_batches, n_channels, height, width))

    for batch in range(n_batches):
        for channel in range(n_channels):
            img1_channel = img1[batch, :, :, channel]
            img2_channel = img2[batch, :, :, channel]
            sigma1_sq[batch, channel] = gaussian_filter(img1_channel ** 2, sigma=1.5) - mu1_sq[batch, channel]
            sigma2_sq[batch, channel] = gaussian_filter(img2_channel ** 2, sigma=1.5) - mu2_sq[batch, channel]
            sigma12[batch, channel] = gaussian_filter(img1_channel * img2_channel, sigma=1.5) - mu1_mu2[batch, channel]

    # SSIM公式计算
    numerator1 = 2 * mu1_mu2 + C1
    numerator2 = 2 * sigma12 + C2
    denominator1 = mu1_sq + mu2_sq + C1
    denominator2 = sigma1_sq + sigma2_sq + C2

    ssim_map = (numerator1 * numerator2) / (denominator1 * denominator2)

    # 处理返回值
    if size_average:
        ssim_value = ssim_map.mean()
    else:
        ssim_value = ssim_map.mean(axis=(1, 2, 3))  # 返回每个批次的均值

    if full:
        cs = numerator2 / denominator2  # 对比度相似性
        luminance = numerator1 / denominator1  # 亮度相似性
        if size_average:
            cs = cs.mean()
            luminance = luminance.mean()
        else:
            cs = cs.mean(axis=(1, 2, 3))
            luminance = luminance.mean(axis=(1, 2, 3))
        return ssim_value, cs, luminance

    return ssim_value

def calculate_model_lpips(X_test, X_hat, batch_size=8, net_type='alex', device=None):
    """
    使用LPIPS包计算模型预测的感知相似度

    参数:
        X_test: 真实图像序列，形状为 [n_samples, n_timesteps, height, width, channels]
        X_hat: 模型预测图像序列，形状为 [n_samples, n_timesteps, height, width, channels]
        batch_size: 批处理大小，默认为8
        net_type: 使用的网络类型，可选 'alex'、'vgg' 或 'squeeze'，默认为'alex'
        device: 计算设备，默认为None（自动选择）

    返回:
        lpips_score: 平均LPIPS分数
    """
    # 确定设备
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 初始化LPIPS模型
    loss_fn = lpips.LPIPS(net=net_type, spatial=False)
    loss_fn.to(device)

    # 确保输入范围在[-1,1]之间（LPIPS模型要求的输入范围）
    X_test_norm = X_test.astype(np.float32)
    if X_test_norm.max() > 1.0:
        X_test_norm = X_test_norm / 255.0
    # 从[0,1]转换到[-1,1]
    X_test_norm = X_test_norm * 2.0 - 1.0

    X_hat_norm = X_hat.astype(np.float32)
    if X_hat_norm.max() > 1.0:
        X_hat_norm = X_hat_norm / 255.0
    # 从[0,1]转换到[-1,1]
    X_hat_norm = X_hat_norm * 2.0 - 1.0

    # 只考虑t>0的时间步(第一帧没有预测)
    X_test_norm = X_test_norm[:, 1:]  # [n_samples, n_timesteps-1, height, width, channels]
    X_hat_norm = X_hat_norm[:, 1:]  # [n_samples, n_timesteps-1, height, width, channels]

    # 重塑为4D张量 [N, C, H, W]
    n_samples, n_timesteps = X_test_norm.shape[0], X_test_norm.shape[1]
    height, width, channels = X_test_norm.shape[2], X_test_norm.shape[3], X_test_norm.shape[4]

    X_test_flat = X_test_norm.reshape(-1, height, width, channels)
    X_hat_flat = X_hat_norm.reshape(-1, height, width, channels)

    # 转置为[N, C, H, W]格式 (LPIPS接受的输入格式)
    X_test_flat = np.transpose(X_test_flat, (0, 3, 1, 2))
    X_hat_flat = np.transpose(X_hat_flat, (0, 3, 1, 2))

    # 分批计算LPIPS
    total_samples = X_test_flat.shape[0]
    lpips_scores = []

    with torch.no_grad():
        for i in range(0, total_samples, batch_size):
            end_idx = min(i + batch_size, total_samples)

            # 当前批次
            test_batch = torch.from_numpy(X_test_flat[i:end_idx]).to(device)
            hat_batch = torch.from_numpy(X_hat_flat[i:end_idx]).to(device)

            # 计算LPIPS
            lpips_batch = loss_fn(hat_batch, test_batch)
            lpips_scores.append(lpips_batch.cpu().numpy())

    # 计算平均LPIPS
    lpips_scores = np.concatenate(lpips_scores)
    avg_lpips = np.mean(lpips_scores)

    return avg_lpips