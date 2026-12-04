# TI PDP展宽、IFFT有效性和SNR代码分析 Prompt

你是一位熟悉 BLE Channel Sounding、PBR 测距、数字信号处理及嵌入式算法的工程师。请基于以下 TI 粗处理逻辑，分析 PDP 展宽、IFFT 有效性判断和 SNR 计算，以及它们对后续时域加窗和测距的影响。

## 一、项目背景

我的测距链路为：

多频点复数 IQ
→ 粗处理，得到功率 PDP
→ 找首个过门限位置
→ 根据该位置生成时域软窗
→ 对复 CIR 加窗并转回频域
→ 频域空间平滑，构造协方差矩阵
→ 提取上三角元素的实部、虚部
→ 神经网络输出测距结果。

目前实车存在：
1. 遮挡后弱首径难以检测，导致高估。
2. 旁瓣或噪声提前过门限，可能使窗口提前衰减，导致低估。
3. 希望理解 TI 已有的有效性判断及质量指标，再决定如何改进。

## 二、代码来源与适用范围

以下代码是根据 TI SDK 9.23.00.27 的 ARM 指令还原的可读参考实现，不是官方公开源码。

相关原始函数：
- BleCsRanging_analyzePDP
- BleCsRanging_computeCorrelogram
- BleCsRanging_estimateAdaptiveSAP

注意：
1. 输入 pdp[] 是 computeCorrelogram 生成、经过平滑后的功率 PDP，不是复 CIR 或 CIR 幅度。
2. 默认 NFFT=256，下标从0开始。
3. 150/N 是这版实现使用的距离尺度，不能直接照搬到其他频点间隔或FFT长度的自定义链路。
4. 下面结构体用于解释逻辑，不对应SDK原始结构体的内存布局。
5. 为了调用安全，参考代码将输出清零；原函数部分无效分支只写 valid=0，其余字段依赖调用者初始化。
6. 下文只展示粗处理和相关门控，未完整还原历史状态管理、MUSIC、融合及最终输出逻辑。
7. 不应将 Adaptive 模式的行为泛化到所有 TI 测距模式。

## 三、关键公式

### 1. 噪底

取：
begin = N/2 + 16
end   = N - N/32

P_noise = mean(P[begin:end])

N=256时，使用144到247，共104点。

### 2. 信号功率

找到全局最大峰位置 n_max，将积分中心 c 限制到：
[N/64, N-1-N/64]

P_signal =
    sum(P[c-N/64 : c+N/64]) / (N/32)

右端点不包含在内。
N=256时，使用中心附近8点。

### 3. SNR

SNR_dB = 10*log10(P_signal/P_noise)

注意：
- 未先从 P_signal 中减去噪底。
- 这是最大峰附近的信噪指标，不是首径SNR。
- 强反射径很强时，该指标仍可能较高。

### 4. 检测门限

T = max(
    15.848932266235352 * P_noise,
    0.015848930925130844 * P_max
)

分别对应：
- 噪底以上12 dB；
- 最大峰以下18 dB。

### 5. 首个过门限位置

在 i=1,...,N/2-2 中，寻找第一个满足：
P[i] > T
的位置 n0。

### 6. 合格局部峰

同时满足：
P[i] > P[i-1]
P[i] > P[i+1]
P[i-1] > T

注意最后一项检查的是峰前一个点，不只是峰值本身。

### 7. 展宽

令：
A = {i | 0<=i<N/2 且 P[i]>T}

spread_m =
    (150/N) *
    sqrt(
        sum_{i∈A} P[i]*(i-n0)^2
        /
        sum_{i∈A} P[i]
    )

注意：
- SDK中该量名为tauRMS。
- 这里输出按距离尺度表示。
- 参考位置是首个过门限位置n0。
- 不是以能量重心为参考的标准RMS delay spread。
- 只统计超过门限的点。

## 四、可读C参考代码

```c
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>

typedef struct {
    bool valid;
    uint16_t first_crossing;
    uint16_t peak_count;

    float noise_power;
    float signal_power;
    float threshold;

    float pe_db;
    float snr_db;
    float spread_m;
} PdpEvidence;


static float ti_noise_power(const float *pdp, uint16_t n)
{
    const uint16_t begin = n / 2 + 16;
    const uint16_t end = n - n / 32;

    float sum = 0.0f;

    for (uint16_t i = begin; i < end; ++i) {
        sum += pdp[i];
    }

    return sum / (float)(end - begin);
}


static float ti_signal_power(
    const float *pdp,
    uint16_t n,
    uint16_t max_index)
{
    const uint16_t radius = n / 64;
    uint16_t center = max_index;

    if (center < radius) {
        center = radius;
    }

    if (center > n - 1 - radius) {
        center = n - 1 - radius;
    }

    float sum = 0.0f;

    for (uint16_t i = center - radius;
         i < center + radius;
         ++i) {
        sum += pdp[i];
    }

    return sum / (float)(n / 32);
}


static float ti_snr_db(float signal_power, float noise_power)
{
    if (noise_power <= 0.0f) {
        return 0.0f;
    }

    return 10.0f * log10f(signal_power / noise_power);
}


static float ti_spread_m(
    const float *pdp,
    uint16_t n,
    uint16_t first_crossing,
    float threshold)
{
    float power_sum = 0.0f;
    float moment_sum = 0.0f;

    for (uint16_t i = 0; i < n / 2; ++i) {
        if (pdp[i] > threshold) {
            float delta =
                (float)i - (float)first_crossing;

            power_sum += pdp[i];
            moment_sum += delta * delta * pdp[i];
        }
    }

    if (power_sum <= 0.0f) {
        return 0.0f;
    }

    return (150.0f / (float)n)
         * sqrtf(moment_sum / power_sum);
}


static PdpEvidence ti_analyze_pdp(
    const float *pdp,
    uint16_t n)
{
    PdpEvidence out;
    memset(&out, 0, sizeof(out));

    /*
     * 输入前提：
     * 有限、非负功率数组。
     * 使用支持的FFT配置，默认n=256。
     */

    float max_power = 0.0f;
    uint16_t max_index = 0;

    for (uint16_t i = 0; i < n; ++i) {
        if (pdp[i] > max_power) {
            max_power = pdp[i];
            max_index = i;
        }
    }

    // 全局最大峰位于后半区，判无效。
    if (max_index >= n / 2) {
        return out;
    }

    out.noise_power = ti_noise_power(pdp, n);
    out.signal_power =
        ti_signal_power(pdp, n, max_index);

    out.threshold = fmaxf(
        out.noise_power * 15.848932266235352f,
        max_power * 0.015848930925130844f
    );

    uint16_t first = 0;

    for (uint16_t i = 1; i < n / 2 - 1; ++i) {
        if (pdp[i] > out.threshold) {
            first = i;
            break;
        }
    }

    uint16_t count = 0;

    for (uint16_t i = 1; i < n / 2 - 1; ++i) {

        bool local_peak =
            pdp[i] > pdp[i - 1] &&
            pdp[i] > pdp[i + 1];

        bool preceding_above_threshold =
            pdp[i - 1] > out.threshold;

        if (local_peak && preceding_above_threshold) {
            ++count;
        }
    }

    if (count == 0) {
        return out;
    }

    out.first_crossing = first;
    out.peak_count = count;

    if (out.signal_power > 0.0f) {
        out.pe_db = 10.0f * log10f(out.signal_power);
    }

    out.snr_db =
        ti_snr_db(out.signal_power, out.noise_power);

    out.spread_m =
        ti_spread_m(pdp, n, first, out.threshold);

    out.valid = true;
    return out;
}
```

## 五、外层有效性修正与Adaptive门控

analyzePDP的有效性与后续是否运行神经网络，是不同层次的判断。

1. analyzePDP有效性主要要求：
- 全局最大峰位于前半区；
- 至少存在一个合格局部峰。

2. computeCorrelogram还会要求：
first_crossing > 3

并设置：
peak_bin_sap = first_crossing - 4

3. Adaptive还会对展宽和SNR进行判断：
spread_for_gate = roundf(0.5f * spread_m)

默认相关参数：
maxTauSpread = 32
minSNRNN = 9 dB

以下代码只展示相关门控，省略历史状态清理及输出赋值：

```c
PdpEvidence e = ti_analyze_pdp(pdp, nfft);

bool ifft_valid =
    e.valid && (e.first_crossing > 3);

uint16_t peak_bin_sap = 0;

if (ifft_valid) {
    peak_bin_sap = e.first_crossing - 4;
}

const float max_tau_spread = 32.0f;
const float min_snr_nn_db = 9.0f;

float spread_for_gate =
    roundf(0.5f * e.spread_m);

bool run_nn = false;

if (spread_for_gate > max_tau_spread) {
    // 拒绝；原流程还包含相关历史清理及输出清零。
}
else if (!ifft_valid) {
    // 拒绝。
}
else if (!(e.snr_db > min_snr_nn_db)) {
    // 拒绝；严格大于9 dB才能通过。
}
else {
    run_nn = true;
    // 后续调用NetHist。
}
```

特别注意：
不是直接判断 spread_m > 32；
实际比较的是 roundf(0.5f*spread_m) > 32。

## 六、请你完成的任务

1. 逐段解释上述代码的信号处理意义，核对公式、循环边界和单位。

2. 明确区分：
- PDP有效；
- computeCorrelogram有效；
- Adaptive允许继续；
- 最终估计被接受。
不要把这些概念合并成同一个valid。

3. 分析以下典型情况会发生什么：
- 强直达径、弱反射径；
- 弱直达径、强晚到反射径；
- 直达径完全不存在；
- 早期噪声或旁瓣误过门限；
- 全局最大峰落入PDP后半区；
- 频点缺失、频域幅度不平坦或相位异常。

4. 重点解释：
- 为什么使用最大峰附近功率计算的SNR，不能说明首径可信？
- 为什么该展宽可能随错误的早期过门限位置增大？
- 峰前一点必须过门限，会对窄峰、宽峰和弱峰产生什么影响？
- 拒绝坏帧与修正坏帧分别能解决什么问题？

5. 如果接入我的自研链路，请说明需要重新核对的配置：
- 频率间隔；
- 双向合成信道的相位—距离关系；
- IFFT长度与补零；
- 正负时延的索引约定；
- PDP平滑及其索引延迟；
- 单路、多路以及历史平均方式。
不要直接照搬150/N或减4的索引修正。

6. 给出最小日志方案，至少包含：
- 全局最大峰位置及功率；
- noise_power；
- threshold及由哪一项主导；
- first_crossing；
- peak_count；
- signal_power和snr_db；
- spread_m和spread_for_gate；
- 各级valid及拒绝原因；
- peak_bin_sap；
- 最终窗口位置；
- 模型测距结果和真值（有标签时）。

7. 给出少量有针对性的验证用例，检查这些指标能否识别低估、高估的不同成因。

分析要求：
- 区分代码已确认的行为、信号处理推论和待验证假设。
- 如果能访问原始库或反汇编，请核对后再下结论。
- 如果不能访问，请明确仅基于上述参考代码分析。
- 不要把valid、SNR或展宽解释为经过校准的准确率概率。
- 没有实际数据和运行结果，不要声称已经验证了实车收益。
- 优先理解并复现当前链路，再提出改进建议。
