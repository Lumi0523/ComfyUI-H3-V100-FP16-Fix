# ComfyUI-H3-V100-FP16-Fix

给 V100（sm_70）及更老的显卡用的 MiniMax-H3 fp16 溢出修复节点。

V100 没有 bf16，只能跑 fp16；H3 的 adaln 调制在 sigma≈1 的头几步会把个别层的幅值顶过 fp16 上限（65504），结果就是黑屏、花屏或者整段糊掉。这个节点让绝大多数层照常吃 fp16 的 Tensor Core，只在真正越界的那一层当次用 FP32 重算，算完再把结果还回去——对外看整张图的 dtype 流向和原生 ComfyUI 完全一致。

**适用范围**

- 适用：V100 / P100 这类没有 bf16 的 sm_70 及更老架构
- 不适用：30 / 40 / 50 系。它们 fp16、bf16 或 fp8 原生就够，挂上这个节点只会更慢
- 实测环境：Windows + ComfyUI **0.45.0** + Python 3.11 + torch 2.8 (cu129) + V100 32G
- 版本兼容：本插件会 monkey patch `comfy.ldm.minimax.vae`、`comfy.ldm.modules.attention`、`comfy.model_management` 等内部实现，**ComfyUI 升级后可能直接失效**。换版本请先用 `safe` 模式试跑一轮再出片

## 安装

克隆到 ComfyUI 的 `custom_nodes` 目录下，然后重启 ComfyUI：

```bash
cd ComfyUI/custom_nodes
git clone https://gitcode.com/gcw_xqpGIvOz/ComfyUI-H3-V100-FP16-Fix.git
```

依赖只有 PyTorch（ComfyUI 自带），`requirements.txt` 一般不用单独执行。

## 用法

### 找到节点

在节点菜单里搜 "V100"，分类在 **H3 Fix** 下，节点名是 `H3 V100 FP16 修复`。

![节点位置](https://raw.gitcode.com/user-images/assets/11503809/faccfe26-4d81-4fba-86ac-96452cb2e16b/image.png)

### 接线

接在模型加载之后、采样与缓存节点的前面：

```
UNETLoader / HyperFlowLoader → [H3 V100 FP16 修复] → EasyCache / TeaCache / Spectrum → 采样器
```

![接线位置](https://raw.gitcode.com/user-images/assets/11503809/957f5806-0ea2-4c26-80d6-143b659e6ac6/image.png)

节点只有一个 model 输入、一个 model 输出，接错位置不会报错，但也不会生效。

### 四种模式

![模式选择](https://raw.gitcode.com/user-images/assets/11503809/8f7249be-ab53-47ed-a94f-815d82560c6c/image.png)

| 模式 | 行为 | 建议 |
| --- | --- | --- |
| `fast` | 所有叶子层默认 fp16，出口每次检查，越界才当次 FP32 重算；同一层连中 3 次后固定 FP32 | **默认，出片用这个** |
| `tc` | 叶子 fp16 + 预降级名单（`keep_fp32.txt`），全程不切 dtype | 想锁死名单、要可复现时用 |
| `probe` | 跑 safe 并逐层体检幅值，产出 `keep_fp32.txt` | 只用来探名单，**会黑屏，别出片** |
| `safe` | 逐模块 FP32，最稳但最慢 | 兜底、排查、换 ComfyUI 版本后验证 |

![模式说明](https://raw.gitcode.com/user-images/assets/11503809/4db8e832-2192-4484-85e6-58a71c8bcdc9/image.png)

## 启动日志

加载成功后控制台会打印一段自检，看到 `[H3-V100-Fix] v49 已生效` 就说明插件生效了：

```
======================================================================
[H3-V100-Fix] v49 已生效（接缝去闪版）   模式 = fast
[H3-V100-Fix]   降级冷却            : 2 步（到期自动回 fp16 重测）
[H3-V100-Fix]   入口阈值 / 出口阈值   : 52000 / 64000
[H3-V100-Fix]   出口检查            : 每次调用（检出 Inf/NaN 即 FP32 重算）
[H3-V100-Fix]   永久降级(旧行为)    : 关
[H3-V100-Fix]   叶子 fp16(TensorCore) : 417 个（默认全走 fp16，越界才当次重算）
[H3-V100-Fix]   热点自适应          : 开（连中 3 次固定 FP32）
[H3-V100-Fix]   沿用旧 probe 名单    : 关（现场重新判）
[H3-V100-Fix]   学习名单            : 开 → <你的ComfyUI目录>\custom_nodes\ComfyUI-H3-V100-FP16-Fix\learned_fp32（本分辨率 + 全局累计，重启沿用）
[H3-V100-Fix]   整块钉住            : 关（只钉越界的那一层；H3FIX_PIN_BLOCK=1 可开）
[H3-V100-Fix]   全局名单            : 0 层
[H3-V100-Fix]   norm 强制 FP32        : 256 个
[H3-V100-Fix]   预降级 FP32           : 0 个
[H3-V100-Fix]   容器跳过(不改 dtype)  : 341 个
[H3-V100-Fix]   FinalLayer 豁免       : 1 个
[H3-V100-Fix]   出口还原输入 dtype     : 已开启
[H3-V100-Fix]   强制 FP32 累加         : 已开启
======================================================================
```

## 第一次用 fast 模式

头一次采样时插件会现场判定哪些层会越界，日志里能看到"钉住 FP32"的提示，这一步会慢一点，属正常。之后名单会记在 `learned_fp32/` 里，重启沿用。

![首次采样](https://raw.gitcode.com/user-images/assets/11503809/e7a4eb5f-841a-4830-9817-79b2b122dae5/image.png)

**采样不黑屏，就说明插件起作用了。** 如果还是黑，往下看常见问题。

## 环境变量

全部可选，默认值已经够用。Windows 下在启动 ComfyUI 前用 `$env:NAME="value"` 设置。

**采样安全**

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `H3FIX_DANGER_IN` | `52000` | 入口阈值，超过就不试 fp16 直接走 FP32 |
| `H3FIX_DANGER_OUT` | `64000` | 出口阈值，超过或出现 Inf/NaN 就用 FP32 重算该层 |
| `H3FIX_DEMOTE_STEPS` | `2` | 越界后该层跑几步 FP32，到期自动回 fp16 重测 |
| `H3FIX_STICKY` | `0` | 设为 `1` 恢复旧行为：一旦越界就整进程永久 FP32 |
| `H3FIX_FAST_HOT_N` | `3` | fast 模式下同一层连中几次后固定 FP32 |
| `H3FIX_FAST_DEMOTE` | `1` | 设为 `0` 关掉上面的自适应，永远每次重算 |
| `H3FIX_FAST_PRELOAD` | `0` | 设为 `1` 让 fast 沿用旧的 `keep_fp32.txt` 名单 |

**学习名单**

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `H3FIX_LEARN` | `1` | 设为 `0` 彻底关掉自动学习。关了就失去保底，不建议 |
| `H3FIX_LEARN_SEED` | `1` | 首次启动时把老的 `keep_fp32.txt` 探针名单导入全局名单 |
| `H3FIX_LEARN_DIR` | 插件目录/`learned_fp32` | 名单存放位置 |
| `H3FIX_PIN_BLOCK` | `0` | 设为 `1` 时一个叶子越界就连带整个 block 一起钉 FP32 |

**诊断与 VAE**

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `H3FIX_PROFILE` | `0` | 设为 `1` 打印各路径耗时（tc / norm / fp32 / final / attn） |
| `H3FIX_VAE_DEBLEND` | `1` | 设为 `0` 关掉 VAE 每 17 帧的接缝去闪 |
| `H3FIX_VAE_DEBLEND_STR` | `1.0` | 去闪强度，越大越糊 |
| `H3FIX_VAE_FULL` | `0` | 设为 `1` 开启短片段整段解码，≤48 token 时不切块，没有 17 帧接缝 |
| `H3FIX_VAE_FULL_MAX_T` | `48` | 整段解码的长度上限，超了自动回退分块 |
| `H3VAE_CLIP_LEN` | 跟随模型 | 覆盖 VAE 分块的原始帧长度，一般不动 |
| `H3VAE_TOKEN_DROP` | 跟随模型 | 覆盖分块步进的 token 丢弃量，一般不动 |

## 常见问题

**采样黑屏或花屏**
先把模式改成 `safe` 跑一轮，能出片就说明是 fp16 越界没兜住，再回 `fast` 看日志钉了哪些层。注意 `probe` 模式本来就是全 fp16 裸跑，黑屏是它的正常表现。

**日志里"全局名单"层数越来越多**
这是学习机制在累积本机发现过的坏层，不是 bug。想从头测，把 `learned_fp32/` 下的 `keep_fp32_*.txt` 删掉（或挪走）再重启；想彻底不学，设 `H3FIX_LEARN=0`，但越界层就只能靠当次重算兜着。

**换分辨率或换模型后又要重新学**
名单按"分辨率 + 帧数"分文件存，键变了就重新判定一遍，属于预期行为。全局名单会跨分辨率沿用，所以通常不会重学太多。

**装了没反应**
先看启动日志有没有 `[H3-V100-Fix] v49 已生效`。没有就是没加载上：确认目录层级是 `custom_nodes/ComfyUI-H3-V100-FP16-Fix/__init__.py`，不要多套一层文件夹；改完记得重启，ComfyUI 不会热加载插件。

**节点接在哪**
模型加载器的 model 输出之后、缓存节点和采样器之前。接到采样器后面等于没接。

## 已知限制

- 只解决 fp16 溢出，不负责提速。省下来的时间来自"该 fp16 的层真的跑了 fp16"，不是额外优化
- 依赖 ComfyUI 内部实现，跨版本可能失效；失效时通常表现为报 AttributeError 或直接没日志
- `fast` 模式第一次采样会慢一点，要现场判层；判完写进名单，重启才沿用
- 学习名单是本机状态，不要提交进仓库（`.gitignore` 已挡）
- 目前只在 Windows 上验证过，Linux 理论可行但没测

## 性能参考

同一台 V100 32G、H3 Flash Q8 + 6 步 + euler 的实测，仅供估算，不是承诺：

| 场景 | 仅采样耗时 |
| --- | --- |
| 480p / 5 秒 / 6 步 | ≈ 2.5 分钟 |
| 480p / 10 秒 / 6 步 | ≈ 6.5 分钟 |
| 768p / 10 秒 / 6 步 | ≈ 38 分钟 |
| 768p / 10 秒 / 20 步 + EasyCache | ≈ 80 分钟 |

分辨率翻倍、帧数翻倍时耗时不是线性涨，时序注意力有平方项。

## License

GPL-3.0。本插件修改的是 ComfyUI 的内部实现，按 GPL-3.0 分发，详见 [LICENSE](LICENSE)。

Copyright (C) 2026 <你的名字>

仓库内不含任何模型权重，MiniMax-H3 的使用请遵守其原始许可。
