# -*- coding: utf-8 -*-
"""
ComfyUI-H3-V100-FP16-Fix  v46
=============================================================
v46 新增 fast 模式（关掉 Turbo LoRA 之后的主用档）
----------------------------------------------------
Turbo LoRA 关掉以后，模型回到常规多步采样，adaln 的极端调制不再出现，
绝大多数层可以长期稳定跑 fp16。于是默认策略从"先证明安全"翻转为
"默认全部 fp16，出问题只重算这一次"：

  * 叶子一律走 fp16 → 吃满 Tensor Core
  * 不做入口 absmax 扫描，没有"测量期"，同步次数减半
  * 出口仍然每次调用都查（这是 14:12 花屏事故买来的唯一教训，不能省）
  * 一旦当次输出越界：立刻用 FP32 重算这一层、返回重算结果，不预先降级
  * 同一层连续命中 H3FIX_FAST_HOT_N 次后才固定 FP32，避免每步付双份钱

v44.1 相对 v44：把“测量”挪到“钳位”之前，打印的越界值改为真实幅值
（v44 先钳到 ±60000 再测量，所以日志里永远印 60000.0，看不到真数）。
阈值改为可用环境变量 H3FIX_DANGER_IN / H3FIX_DANGER_OUT 调整。

v43 的问题
----------
v43 在“根节点”整体开 autocast(fp16)，于是 ComfyUI 自己代码里手工拼装的
缓冲区被 autocast 产出的 half 灌进去，类型不匹配：
    comfy/ldm/minimax/model.py  _embed_and_pack
    all_video_rows[img_update] = video_rows
    -> Index put requires the source and destination dtypes match

v44 的修法
----------
不动整张图的 dtype 流向：
  * 根节点完全不转换 dtype、不开 autocast，只负责计时
  * 只在“叶子模块”内部短暂开 autocast(fp16) 让矩阵乘落到 Tensor Core，
    算完立刻把输出还原成该模块输入的 dtype
  * 对外看，整张图的类型和原生 ComfyUI 完全一致，
    缓冲区拼装、index_put、in-place 赋值都不会再碰到类型冲突

四条路径
--------
fast   叶子默认 fp16（吃满 Tensor Core），当次越界就用 FP32 重算这一次（v46 默认）
tc     叶子 fp16 + 预降级名单（keep_fp32.txt），全程不切 dtype
safe   逐模块 FP32 安全路径（等价 v41，已知不崩，兜底用）
probe  跑 safe + 逐层幅值体检，产出 keep_fp32.txt

为什么只对叶子下手
------------------
容器模块（blocks.N 之类）本身不持有算术，它的输出类型由子模块决定。
如果去包容器并且改它的 dtype，就会把“类型契约”从边界往下传染，
正是 v43 踩的坑。只在叶子上“借一半精度、算完还回去”，
任何一层都看不到 fp16 泄漏，约束天然成立。

安全网方向（与 v39 相反）
------------------------
只做“越界才降级”，绝不用 isfinite 当作放行依据。
  * 体检期内入口幅值越界 -> 当次直接改走 FP32，不先产出坏结果
  * 出口幅值越界/非有限 -> 当次立刻用 FP32 重算该层，并进入降级冷却

v45 相对 v44.1 的两处改动
------------------------
1) 降级不再是永久的：越界后只让该层跑 _DEMOTE_STEPS 步 FP32（默认 2 步），
   到期自动回 fp16 重新测量。原实现一旦降级就整进程 FP32，而越界几乎只出现
   在 sigma≈1 的第一步——等于每一步都在为第一步付钱。
   H3FIX_DEMOTE_STEPS 调长度（1=只本步），H3FIX_STICKY=1 恢复旧的永久行为。
2) 出口越界时先 FP32 重算再返回，不再把钳到 ±60000 的失真结果交回去。
3) 出口检查从“仅测量期”改成“每次调用”——否则测量期一过就进入裸奔状态，
   fp16 算出的 NaN 会被 _guard 的 nan_to_num 悄悄变成 0 继续往下灌。
"""
import math
import os
import time

import torch

_SAFE_MAX = 65504.0          # fp16 最大有限值；钳位设在这里才对合法值零损伤
# 两条阈值分工不同，别都贴上限：
#   DANGER_IN  入口线 = "不值得试 fp16" 的门槛，抬太高只会白算一遍再重算
#   DANGER_OUT 出口线 = "检出错结果" 的门槛，贴着上限但要给下游放大留余量
_DANGER_IN = float(os.environ.get("H3FIX_DANGER_IN", "52000"))
_DANGER_OUT = float(os.environ.get("H3FIX_DANGER_OUT", "64000"))
_PROBATION = 6
# 降级冷却步数（含触发当步）。默认 2 = 本步 + 下一步按 FP32 跑，之后自动回 fp16 重试。
# 越界几乎只出现在 sigma≈1 的第一步，永久降级会把后面每步都白白拖成 FP32。
_DEMOTE_STEPS = int(os.environ.get("H3FIX_DEMOTE_STEPS", "2"))
# 想恢复 v44.1 的永久降级老行为：H3FIX_STICKY=1
_STICKY = os.environ.get("H3FIX_STICKY", "0").strip() == "1"

# ---- fast 模式（关掉 Turbo LoRA 之后用这一个）-------------------------------
# 语义：所有叶子默认 fp16（吃满 Tensor Core），只有"当次输出越界"才用 FP32 重算这一次；
#      不预降级、不扫描入口，也就不存在"测量期"的额外同步开销。
# 免得起抖动：连续命中 H3FIX_FAST_HOT_N 次之后，才把这层固定成 FP32，
#      免得每一步都为同一个坏层付两份钱。H3FIX_FAST_DEMOTE=0 可关掉这个自适应。
_FAST_HITS = {}
_FAST_HOT_N = int(os.environ.get("H3FIX_FAST_HOT_N", "3"))
_FAST_DEMOTE = os.environ.get("H3FIX_FAST_DEMOTE", "1").strip() == "1"
# keep_fp32.txt 是 probe 在"带 Turbo LoRA"的条件下探出来的。LoRA 一关，调制幅度就变了，
# 那份名单未必还成立，所以 fast 默认不预加载，让现场重新判；想要沿用旧名单就设 =1。
_FAST_PRELOAD = os.environ.get("H3FIX_FAST_PRELOAD", "0").strip() == "1"

_MARK = "_h3fix_v44"
_DIR = os.path.dirname(os.path.abspath(__file__))
_PROBE_FILE = os.path.join(_DIR, "keep_fp32.txt")

_FORCED_FP32 = set()
_FP32_UNTIL = {}
_PROB = {}
_WARNED = set()
_TIME = {"tc": 0.0, "norm": 0.0, "fp32": 0.0, "final": 0.0, "attn": 0.0, "sdpa": 0.0}
_ATTN_HOOKED = [False]
_SDPA_HOOKED = [False]
_SDPA_SHAPES = {}
_SDPA_EVENTS = []
_STEP = [0]
_MODE = ["safe"]
_PROBE_HITS = {}


# ================= 树状工具 =================
def _walk(o, fn):
    if isinstance(o, torch.Tensor):
        return fn(o)
    if isinstance(o, tuple):
        return tuple(_walk(i, fn) for i in o)
    if isinstance(o, list):
        return [_walk(i, fn) for i in o]
    if isinstance(o, dict):
        return {k: _walk(v, fn) for k, v in o.items()}
    return o


def _absmax(o):
    """一张量最大绝对值。amax/amin 在 GPU 上合成，只 .item() 一次——
    每次 .item() 都会强制同步整条队列，拆成两次会把同步开销翻倍。
    NaN 一律按 inf 处理，交给调用方重算。"""
    box = [0.0]

    def f(t):
        if t.is_floating_point() and t.numel() > 0:
            m = float(torch.maximum(t.amax(), t.amin().neg()).item())
            if not math.isfinite(m):
                box[0] = float("inf")
                return t
            if m > box[0]:
                box[0] = m
        return t

    _walk(o, f)
    return box[0]


def _first_dtype(o):
    box = [None]

    def f(t):
        if box[0] is None and t.is_floating_point():
            box[0] = t.dtype
        return t

    _walk(o, f)
    return box[0]


def _to_fp32(o):
    """转 fp32。保留 clamp：fp32 分支的输入若是上游漏出来的 Inf，
    不先压住就会在 fp32 里继续变 Inf，重算也救不回来（这是 14:12 那版花屏的成因之一）。"""
    def f(t):
        if t.is_floating_point():
            t = torch.clamp(t, -_SAFE_MAX, _SAFE_MAX)
            if t.dtype != torch.float32:
                t = t.to(torch.float32)
        return t

    return _walk(o, f)


def _guard(o):
    """清 Inf/NaN 并钳位，不改 dtype。"""
    def f(t):
        if not t.is_floating_point():
            return t
        t = torch.nan_to_num(t, nan=0.0, posinf=_SAFE_MAX, neginf=-_SAFE_MAX)
        t = torch.clamp(t, -_SAFE_MAX, _SAFE_MAX)
        return t

    return _walk(o, f)


def _restore(o, want):
    """把输出还原成模块输入的 dtype，保证整图类型流向不被改变。"""
    if want is None:
        return o

    def f(t):
        if t.is_floating_point() and t.dtype != want:
            t = t.to(want)
        return t

    return _walk(o, f)


# ================= 量化权重代理 =================
class _QuantProxy:
    def __init__(self, orig, dtype):
        object.__setattr__(self, "_orig", orig)
        object.__setattr__(self, "_dtype", dtype)
        object.__setattr__(self, "_cache", None)

    def dequantize(self):
        if object.__getattribute__(self, "_cache") is None:
            w = object.__getattribute__(self, "_orig").dequantize()
            object.__setattr__(self, "_cache", w.to(object.__getattribute__(self, "_dtype")))
        return object.__getattribute__(self, "_cache")

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "_orig"), k)


def _is_quant(o):
    return hasattr(o, "dequantize")


class _WeightSwap:
    def __init__(self, module, target_dtype):
        self.m = module
        self.dtype = target_dtype
        self._params = []
        self._attrs = []

    def __enter__(self):
        m = self.m
        for name, p in list(m._parameters.items()):
            if isinstance(p, torch.Tensor) and p.dtype == torch.float16:
                if self.dtype != torch.float16:
                    self._params.append((name, p))
                    m._parameters[name] = p.detach().to(self.dtype)
        for name, v in list(vars(m).items()):
            if _is_quant(v):
                self._attrs.append((name, v))
                setattr(m, name, _QuantProxy(v, self.dtype))
        return self

    def __exit__(self, *e):
        for name, p in self._params:
            self.m._parameters[name] = p
        for name, v in self._attrs:
            setattr(self.m, name, v)
        return False


# ================= 分类 =================
_NORM_KEYS = ("norm", "adaln", "modulation", "layernorm", "groupnorm")


def _is_norm(name, module):
    cls = module.__class__.__name__.lower()
    nm = name.lower()
    return any(k in cls or k in nm for k in _NORM_KEYS)


def _is_final(name, module):
    return "FinalLayer" in module.__class__.__name__


def _is_leaf(module):
    try:
        return len(list(module.children())) == 0
    except Exception:
        return True


# ================= 执行体 =================
def _fp32_body(module, orig, args, kwargs, cast_in=True):
    a32 = tuple(_to_fp32(a) for a in args) if cast_in else args
    k32 = {k: _to_fp32(v) for k, v in kwargs.items()} if cast_in else kwargs
    with _WeightSwap(module, torch.float32):
        with torch.autocast(device_type="cuda", enabled=False):
            out = orig(*a32, **k32)
    return out


def _wrap_safe(module, name):
    orig = module.forward

    def fwd(*args, **kwargs):
        want = _first_dtype((args, kwargs))
        t0 = time.perf_counter()
        out = _fp32_body(module, orig, args, kwargs)
        _TIME["fp32"] += time.perf_counter() - t0
        out = _guard(out)
        if _MODE[0] == "probe" and _is_leaf(module):
            _probe_record(name, (args, kwargs), out)
        return _restore(out, want)

    module.forward = fwd
    setattr(module, _MARK, True)


def _wrap_tc(module, name):
    """叶子模块：内部 fp16 算术，出口还原成输入 dtype。"""
    orig = module.forward

    def fwd(*args, **kwargs):
        want = _first_dtype((args, kwargs))

        if _is_forced(name):
            t0 = time.perf_counter()
            out = _fp32_body(module, orig, args, kwargs)
            _TIME["fp32"] += time.perf_counter() - t0
            return _restore(_guard(out), want)

        n = _PROB.get(name, 0)
        if n < _PROBATION:
            _PROB[name] = n + 1
            ain = _absmax((args, kwargs))
            if ain > _DANGER_IN:
                _demote(name, "输入 %.0f 越界" % ain)
                t0 = time.perf_counter()
                out = _fp32_body(module, orig, args, kwargs)
                _TIME["fp32"] += time.perf_counter() - t0
                return _restore(_guard(out), want)

            t0 = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = orig(*args, **kwargs)
            _TIME["tc"] += time.perf_counter() - t0
            # 先量真值再钳位，否则打印出来的永远是钳位线本身
            raw = _absmax(out)
            if (not math.isfinite(raw)) or raw > _DANGER_OUT:
                _demote(name, "输出 %s 越界" % ("Inf" if not math.isfinite(raw) else "%.0f" % raw))
                # 钳位后的值是垃圾，不能当这一步的结果交回去：立刻用 FP32 重算这一层
                t1 = time.perf_counter()
                out = _fp32_body(module, orig, args, kwargs)
                _TIME["fp32"] += time.perf_counter() - t1
            return _restore(_guard(out), want)

        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = orig(*args, **kwargs)
        _TIME["tc"] += time.perf_counter() - t0
        # 出口检查必须每一层、每一次都做。14:12 那版为了省同步只查 mlp.fc2/attn.out_proj，
        # 结果 fc1/qkv_proj 漏出的 Inf 直接喂进下一层，fp32 重算也救不回来 → 花屏。
        raw = _absmax(out)
        if (not math.isfinite(raw)) or raw > _DANGER_OUT:
            _demote(name, "输出 %s 越界" % ("Inf/NaN" if not math.isfinite(raw) else "%.0f" % raw))
            t1 = time.perf_counter()
            out = _fp32_body(module, orig, args, kwargs)
            _TIME["fp32"] += time.perf_counter() - t1
        return _restore(_guard(out), want)

    module.forward = fwd
    setattr(module, _MARK, True)


def _fast_hit(name, raw):
    """记一次"当次越界重算"。命中够多就把这层固定成 FP32，不再每步付双份。"""
    c = _FAST_HITS.get(name, 0) + 1
    _FAST_HITS[name] = c
    tag = "Inf/NaN" if not math.isfinite(raw) else "%.0f" % raw
    if c <= 2:
        print("[H3FIX v49] 当次越界→FP32 重算：%s (%s) 第 %d 次" % (name, tag, c))
    _learn(name)
    if _FAST_DEMOTE and c >= _FAST_HOT_N and name not in _FORCED_FP32:
        _FORCED_FP32.add(name)
        print("[H3FIX v49] 热点固定 FP32：%s（命中 %d 次，后续不再试 fp16）" % (name, c))


def _wrap_fast(module, name):
    """fast 叶子：默认 fp16（Tensor Core），当次越界才用 FP32 重算这一次。

    与 tc 的区别：
      * 不做入口 absmax 扫描（少一半同步，也就没有"测量期"这回事）
      * 不预先降级，先把最大面积的计算留给 fp16
      * 出口仍然是"每次调用都查"——这是 14:12 花屏事故唯一买来的教训，不能省
    """
    orig = module.forward

    def fwd(*args, **kwargs):
        want = _first_dtype((args, kwargs))

        if _is_forced(name):
            t0 = time.perf_counter()
            out = _fp32_body(module, orig, args, kwargs)
            _TIME["fp32"] += time.perf_counter() - t0
            return _restore(_guard(out), want)

        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = orig(*args, **kwargs)
        _TIME["tc"] += time.perf_counter() - t0

        raw = _absmax(out)
        if (not math.isfinite(raw)) or raw > _DANGER_OUT:
            t1 = time.perf_counter()
            out = _fp32_body(module, orig, args, kwargs)
            _TIME["fp32"] += time.perf_counter() - t1
            _fast_hit(name, raw)
        return _restore(_guard(out), want)

    module.forward = fwd
    setattr(module, _MARK, True)


def _wrap_norm(module, name):
    orig = module.forward

    def fwd(*args, **kwargs):
        want = _first_dtype((args, kwargs))
        t0 = time.perf_counter()
        out = _fp32_body(module, orig, args, kwargs)
        _TIME["norm"] += time.perf_counter() - t0
        return _restore(_guard(out), want)

    module.forward = fwd
    setattr(module, _MARK, True)


def _wrap_final(module, name):
    """FinalLayer：不动内部结构（保 Spectrum 的 PDD 契约），只做出口兜底。"""
    orig = module.forward

    def fwd(*args, **kwargs):
        want = _first_dtype((args, kwargs))
        t0 = time.perf_counter()
        out = orig(*args, **kwargs)
        _TIME["final"] += time.perf_counter() - t0
        return _restore(_guard(out), want)

    module.forward = fwd
    setattr(module, _MARK, True)


_PROFILE_ON = os.environ.get("H3FIX_PROFILE", "0").strip() == "1"
_PROFILED = [False]


def _profile_one(fn, *a, **k):
    """只对第二步做一次 kernel 级剖析，把 GPU 时间 top15 打出来。
    目的：找出没被 _TIME 覆盖的那 120 多秒究竟花在哪些核上（还是 memcpy）。"""
    try:
        from torch.profiler import ProfilerActivity, profile
    except Exception as e:
        print("[H3FIX v49] 无法加载 torch.profiler：%s" % e)
        return fn(*a, **k)
    print("[H3FIX v49] 开始剖析本步（会明显变慢，只做一次）…")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        out = fn(*a, **k)
    try:
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15, max_name_column_width=46))
        print("[H3FIX v49] 若 Self CUDA 最高的那几行是 memcpy/Memcpy → 是搬运；"
              "若是 gemm/conv/attention → 是算力。")
    except Exception as e:
        print("[H3FIX v49] 剖析结果打印失败：%s" % e)
    return out


def _wrap_root_tc(module, name):
    """tc 根节点：完全不碰 dtype，只计时。"""
    orig = module.forward

    def fwd(*args, **kwargs):
        for k in _TIME:
            _TIME[k] = 0.0
        _STEP[0] += 1
        _ensure_key(kwargs.get("minimax_payload"))
        t0 = time.perf_counter()
        if _PROFILE_ON and _STEP[0] == 2 and not _PROFILED[0]:
            _PROFILED[0] = True
            out = _profile_one(orig, *args, **kwargs)
        else:
            out = orig(*args, **kwargs)
        _report(time.perf_counter() - t0)
        return out

    module.forward = fwd
    setattr(module, _MARK, True)


def _wrap_root_safe(module, name):
    orig = module.forward

    def fwd(*args, **kwargs):
        for k in _TIME:
            _TIME[k] = 0.0
        _STEP[0] += 1
        _ensure_key(kwargs.get("minimax_payload"))
        want = _first_dtype((args, kwargs))
        t0 = time.perf_counter()
        out = _fp32_body(module, orig, args, kwargs)
        _TIME["fp32"] += time.perf_counter() - t0
        out = _guard(out)
        if _MODE[0] == "probe":
            _flush_probe()
        _report(time.perf_counter() - t0)
        return _restore(out, want)

    module.forward = fwd
    setattr(module, _MARK, True)


def _is_forced(name):
    """该层此刻是否必须走 FP32：学习名单（本分辨率 + 全局）/ 预降级 / 粘性 / 冷却窗口。"""
    if name in _FORCED_FP32:
        return True
    key = _RES_KEY[0]
    if key and name in _LEARNED.get(key, ()):
        return True
    if _LEARN_ON:
        if not _GLOBAL[1]:
            _global_names()
        if name in _GLOBAL[0]:
            return True
    until = _FP32_UNTIL.get(name)
    return until is not None and _STEP[0] <= until


def _demote(name, why):
    """把一层降级。默认只降 _DEMOTE_STEPS 步（含当步），到期自动回 fp16 重测。"""
    _notice(name, why)
    if _STICKY:
        _FORCED_FP32.add(name)
        return
    _FP32_UNTIL[name] = _STEP[0] + max(1, _DEMOTE_STEPS) - 1
    _PROB[name] = 0          # 冷却结束后重新进入测量期，而不是一路裸奔


def _hook_attention():
    """给注意力的所有入口加上计时。

    只改 optimized_attention 会漏：quad 路径直接调 attention_quad，KJNodes 之类的包
    还在 import 时用 `from ... import optimized_attention` 绑定了本地引用，改模块属性
    对它们无效。所以这里把该模块里所有 attention_* 入口都包一层，并替换已加载模块中
    的旧引用；用深度计数保证只在最外层累加，避免嵌套重复计时。"""
    if _ATTN_HOOKED[0]:
        return
    try:
        import sys
        import comfy.ldm.modules.attention as _am

        targets = {}
        for nm, fn in list(vars(_am).items()):
            if not callable(fn) or nm.startswith("_"):
                continue
            if nm == "optimized_attention" or nm.startswith("attention_"):
                targets[nm] = fn
        if not targets:
            print("[H3FIX v49] 没找到可挂的注意力入口")
            return

        depth = [0]

        def make(orig):
            def timed(*a, **k):
                outer = depth[0] == 0
                depth[0] += 1
                t = time.perf_counter()
                try:
                    return orig(*a, **k)
                finally:
                    depth[0] -= 1
                    if outer:
                        _TIME["attn"] += time.perf_counter() - t
            timed._h3fix_timed = True
            return timed

        new_of = {}
        for nm, fn in targets.items():
            w = make(fn)
            setattr(_am, nm, w)
            new_of[fn] = w

        n = 0
        for mod in list(sys.modules.values()):
            if mod is None or mod is _am:
                continue
            try:
                for attr, val in list(vars(mod).items()):
                    if callable(val) and val in new_of:
                        setattr(mod, attr, new_of[val])
                        n += 1
            except Exception:
                continue
        _ATTN_HOOKED[0] = True
        print("[H3FIX v49] attention 计时已挂载：%d 个入口，替换 %d 处外部引用"
              % (len(targets), n))
    except Exception as e:
        print("[H3FIX v49] attention 计时挂载失败：%s" % e)
    _hook_sdpa()


def _hook_sdpa():
    """在 SDPA 出口再挂一层计时，独立记到 sdpa 桶。

    H3 的 Attention 实际落到 comfy.ops.scaled_dot_product_attention，上面那圈入口
    在某些路径上一个都不经过（日志里 attn 恒为 0.0s 就是这个原因）。这里直接包终点，
    并且记录序列长度分布，用来分辨视频注意力（几万 token）和 VAE 里的小注意力。"""
    if _SDPA_HOOKED[0]:
        return
    try:
        import comfy.ops as _ops

        depth = [0]

        def make(orig):
            def timed(*a, **k):
                if depth[0] > 0:          # 嵌套调用只算最外层
                    return orig(*a, **k)
                depth[0] += 1
                n = 0
                try:
                    q = a[0] if a else k.get("query")
                    n = int(q.shape[-2])
                except Exception:
                    pass
                # CUDA 是异步的，wall clock 只能量到发射耗时（永远是 0.0s）。
                # 所以记一对事件，等这一步收尾再同步算差值。
                try:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    out = orig(*a, **k)
                    ev1.record()
                    _SDPA_EVENTS.append((ev0, ev1, n))
                    return out
                except Exception:
                    return orig(*a, **k)
                finally:
                    depth[0] -= 1
            timed._h3fix_sdpa = True
            return timed

        cnt = 0
        for mod, attr in ((_ops, "scaled_dot_product_attention"),
                          (torch.nn.functional, "scaled_dot_product_attention")):
            fn = getattr(mod, attr, None)
            if callable(fn) and not getattr(fn, "_h3fix_sdpa", False):
                setattr(mod, attr, make(fn))
                cnt += 1

        # comfy.ops 里已经被别处 from-import 走的旧引用一并替换
        import sys
        new = getattr(_ops, "scaled_dot_product_attention")
        for mod in list(sys.modules.values()):
            if mod is None or mod is _ops:
                continue
            try:
                for attr, val in list(vars(mod).items()):
                    if callable(val) and attr == "scaled_dot_product_attention" and not getattr(val, "_h3fix_sdpa", False):
                        setattr(mod, attr, new)
            except Exception:
                continue

        _SDPA_HOOKED[0] = True
        print("[H3FIX v49] SDPA 计时已挂载：%d 个出口" % cnt)
    except Exception as e:
        print("[H3FIX v49] SDPA 计时挂载失败：%s" % e)


# ================= 记账 =================
def _report(total):
    cooling = sum(1 for v in _FP32_UNTIL.values() if _STEP[0] <= v)
    # 事件对要等 GPU 排空才算得出真实耗时
    if _SDPA_EVENTS:
        try:
            torch.cuda.synchronize()
            for ev0, ev1, n in _SDPA_EVENTS:
                dt = ev0.elapsed_time(ev1) / 1000.0
                _TIME["sdpa"] += dt
                rec = _SDPA_SHAPES.get(n)
                _SDPA_SHAPES[n] = (rec[0] + dt, rec[1] + 1) if rec else (dt, 1)
        except Exception:
            pass
        _SDPA_EVENTS.clear()
    # 入口钩子和 SDPA 出口钩子测的是同一件事，取大的那个，别把注意力算两遍
    attn_eff = max(_TIME["attn"], _TIME["sdpa"])
    other = total - (_TIME["tc"] + _TIME["norm"] + _TIME["fp32"] + _TIME["final"] + attn_eff)
    if other < 0.0:
        other = 0.0
    extra = ""
    if _MODE[0] == "fast":
        extra = " | fast重算=%d次 涉及=%d层" % (sum(_FAST_HITS.values()), len(_FAST_HITS))
        if _RES_KEY[0]:
            extra += " | 学习=%d层(本键)+%d层(全局)" % (
                len(_LEARNED.get(_RES_KEY[0], ())), len(_global_names()))
    print(
        "[H3FIX v49] step#%d total=%.1fs | tc=%.1fs attn=%.1fs(%.0f%%) norm=%.1fs fp32=%.1fs final=%.1fs "
        "| 其他(传输/adaln/调度)=%.1fs | fp32层=%d 冷却中=%d%s"
        % (_STEP[0], total, _TIME["tc"], attn_eff,
           100.0 * attn_eff / total if total else 0.0,
           _TIME["norm"], _TIME["fp32"],
           _TIME["final"], other, len(_FORCED_FP32) + cooling, cooling, extra)
    )
    if _SDPA_SHAPES:
        top = sorted(_SDPA_SHAPES.items(), key=lambda kv: -kv[1][0])[:3]
        print("[H3FIX v49]   sdpa 分布：" + "  ".join(
            "N=%d %.1fs/%d次" % (n, v[0], v[1]) for n, v in top))
        _SDPA_SHAPES.clear()


def _notice(name, why):
    if name in _WARNED:
        return
    _WARNED.add(name)
    print("[H3FIX v49] 降级为 FP32：%s  (%s)" % (name, why))


def _probe_record(name, inp, out):
    rec = _PROBE_HITS.setdefault(name, {"in": 0.0, "out": 0.0})
    rec["in"] = max(rec["in"], _absmax(inp))
    rec["out"] = max(rec["out"], _absmax(out))


def _flush_probe():
    bad = []
    for n, r in _PROBE_HITS.items():
        if r["in"] > _DANGER_IN or r["out"] > _DANGER_OUT or not math.isfinite(r["out"]):
            bad.append(n)
    try:
        with open(_PROBE_FILE, "w", encoding="utf-8") as f:
            f.write("# H3FIX v44 probe 产出：以下层在 FP16 下会越界，tc 模式自动强制 FP32\n")
            for n in sorted(bad):
                f.write(n + "\n")
    except Exception as e:
        print("[H3FIX v44] keep_fp32.txt 写入失败：%s" % e)


# ============ 学习名单：越界层直接钉死 FP32，重启不失效，且不再来回切 ============
_LEARN_ON = os.environ.get("H3FIX_LEARN", "1").strip() != "0"
_SEED_ON = os.environ.get("H3FIX_LEARN_SEED", "1").strip() != "0"
_PIN_BLOCK = os.environ.get("H3FIX_PIN_BLOCK", "0").strip() != "0"
_LEARN_DIR = os.environ.get("H3FIX_LEARN_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "learned_fp32")
_RES_KEY = [""]
_LEARNED = {}          # 分辨率键 -> set(层名)，本分辨率专属
_LEAVES = []           # _install 时收集的全部叶子名，用于「整块钉住」
_GLOBAL = [set(), False]   # [全分辨率累计名单, 是否已从盘里读过]


def _res_key(payload):
    """从 minimax_payload 的 layout 取「宽x高_帧数」，文字长度不计入。

    PackedLayout.signature = (text_len, latent_t, latent_h, latent_w, audio_t)，
    去掉 text_len 之后对同一个设置是稳定的，换提示词也不会变键。
    像素边长 = latent * 16，帧数 = latent_t * 4（H3 的时空压缩比）。
    """
    try:
        cond = getattr(payload, "cond", payload)
        layout = cond.get("layout") if isinstance(cond, dict) else None
        sig = getattr(layout, "signature", None)
        if not sig or len(sig) < 4:
            return ""
        lt, lh, lw = int(sig[1]), int(sig[2]), int(sig[3])
        return "%dx%d_%df" % (lw * 16, lh * 16, lt * 4)
    except Exception:
        return ""


def _learn_file(key):
    return os.path.join(_LEARN_DIR, "keep_fp32_%s.txt" % key)


def _global_file():
    return os.path.join(_LEARN_DIR, "keep_fp32_all.txt")


def _read_names(path):
    names = set()
    if _LEARN_ON and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.split("#")[0].strip()
                    if s:
                        names.add(s)
        except Exception as e:
            print("[H3FIX v49] 学习名单读取失败 %s：%s" % (path, e))
    return names


def _seed_from_probe():
    """第一次启动时，把老 probe 名单（keep_fp32.txt）导成全局名单。

    这样「之前查出来的坏层」从第一步就是 FP32，不用再跑一次发现流程，
    也就没有第一步试 fp16、第二步失败再重算的路径切换。
    norm 类本来就常驻 FP32，导进来只是噪音，剔掉。
    """
    if os.path.exists(_global_file()) or not _LEARN_ON or not _SEED_ON:
        return
    probe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keep_fp32.txt")
    if not os.path.exists(probe):
        return
    names = sorted(n for n in _read_names(probe) if ".norm" not in n and not n.endswith("norm"))
    if not names:
        return
    try:
        os.makedirs(_LEARN_DIR, exist_ok=True)
        with open(_global_file(), "w", encoding="utf-8") as f:
            f.write("# H3FIX 学习名单（全分辨率累计）：FP16 下越界过的层，之后一律 FP32\n")
            f.write("# 初次由 keep_fp32.txt 探针名单导入，插件此后自动追加\n")
            for n in names:
                f.write(n + "\n")
        print("[H3FIX v49] 已从探针名单导入 %d 层到全局名单" % len(names))
    except Exception as e:
        print("[H3FIX v49] 探针名单导入失败：%s" % e)


def _global_names():
    """跨分辨率累计的坏层名单：一个分辨率学到的，换个分辨率也直接沿用。

    溢出的根因是 adaln 调制强度，跟分辨率关系不大，所以这份名单的命中率很高。
    有了它，换分辨率不会再从「全部先试 fp16」开始，也就没有中途切换。
    """
    if not _GLOBAL[1]:
        _GLOBAL[1] = True
        _seed_from_probe()
        _GLOBAL[0] |= _read_names(_global_file())
    return _GLOBAL[0]


def _load_learned(key):
    if key in _LEARNED:
        return _LEARNED[key]
    names = _read_names(_learn_file(key)) if key else set()
    names |= _global_names()
    _LEARNED[key] = names
    return names


def _ensure_key(payload):
    """每次前向刷新分辨率键；换键时把该分辨率的名单读进来。"""
    key = _res_key(payload)
    if not key or key == _RES_KEY[0]:
        return
    _RES_KEY[0] = key
    names = _load_learned(key)
    print("[H3FIX v49] 分辨率 %s → 生效名单 %d 层（本分辨率 %d + 全局 %d）"
          % (key, len(names),
             len(_read_names(_learn_file(key))), len(_global_names())))


def _block_mates(name):
    """一个叶子越界时，连带它所在 transformer 块的全部叶子一起钉。

    只钉 fc2 不够：同一块里 fc1 / qkv_proj / out_proj 的数值分布几乎一样，
    往往晚一两步才越界。每发现一层就切一次路径，正是采样过程中「闪烁」的来源。
    """
    parts = name.split(".")
    if _PIN_BLOCK and len(parts) >= 2 and parts[0] == "blocks" and parts[1].isdigit():
        prefix = "blocks." + parts[1] + "."
        # norm 本来就是常驻 FP32，列进名单只是噪音，剔掉
        mates = [n for n in _LEAVES if n.startswith(prefix) and ".norm" not in n]
        if mates:
            return mates
    return [name]


def _learn(name):
    """一次越界就把整块钉进名单，立刻落盘（本分辨率 + 全局各一份）。

    写进 _LEARNED 之后 _is_forced() 下一次调用就返回 True —— 同一次采样的后续步
    已经是纯 FP32，不用等 H3FIX_FAST_HOT_N 攒够次数，也不再出现「这步 fp16、下步 fp32」。
    """
    if not _LEARN_ON or _MODE[0] != "fast":
        return
    key = _RES_KEY[0]
    targets = _block_mates(name)
    g = _global_names()
    todo = [n for n in targets if n not in g]
    if not todo:
        return
    for n in todo:
        g.add(n)
    if key:
        _LEARNED.setdefault(key, set()).update(todo)
    try:
        os.makedirs(_LEARN_DIR, exist_ok=True)
        for path, title in ((_global_file(), "全分辨率累计"),
                            (_learn_file(key) if key else None, "分辨率 %s" % key)):
            if not path:
                continue
            fresh = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as f:
                if fresh:
                    f.write("# H3FIX 学习名单（%s）：FP16 下越界过的层，之后一律 FP32\n" % title)
                    f.write("# 插件自动维护，删掉本文件即可重新测量\n")
                for n in todo:
                    f.write(n + "\n")
        print("[H3FIX v49] 钉住 FP32（%s，触发层 %s）：%s → 全局共 %d 层"
              % (key or "无分辨率键", name, ",".join(todo), len(g)))
    except Exception as e:
        print("[H3FIX v49] 学习名单写入失败：%s" % e)


# ================= 安装 =================
def _install(model, mode="safe"):
    _MODE[0] = mode
    _FORCED_FP32.clear()
    _FP32_UNTIL.clear()
    _PROB.clear()
    _PROBE_HITS.clear()
    _FAST_HITS.clear()
    _LEAVES.clear()

    # tc 全信名单；fast 默认不预加载（名单是 Turbo 时代探出来的，基底模型未必还越界）
    _preload = (mode == "tc") or (mode == "fast" and _FAST_PRELOAD)
    if _preload and os.path.exists(_PROBE_FILE):
        with open(_PROBE_FILE, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("#"):
                    _FORCED_FP32.add(s)

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    _hook_attention()

    n_tc = n_norm = n_fp32 = n_final = n_skip = n_fast = 0
    for name, module in model.named_modules():
        if getattr(module, _MARK, False):
            continue
        if name == "":
            if mode in ("tc", "fast"):
                _wrap_root_tc(module, name)
            else:
                _wrap_root_safe(module, name)
            continue
        if _is_final(name, module):
            _wrap_final(module, name)
            n_final += 1
            continue

        if mode in ("safe", "probe"):
            _wrap_safe(module, name)
            n_fp32 += 1
            continue

        # tc / fast：容器一律不包，避免动到整图的 dtype 契约
        if not _is_leaf(module):
            n_skip += 1
            continue
        _LEAVES.append(name)
        if name in _FORCED_FP32:
            _wrap_safe(module, name)
            n_fp32 += 1
        elif _is_norm(name, module):
            _wrap_norm(module, name)
            n_norm += 1
        elif mode == "fast":
            _wrap_fast(module, name)
            n_fast += 1
        else:
            _wrap_tc(module, name)
            n_tc += 1

    print("=" * 70)
    print("[H3-V100-Fix] v49 已生效（接缝去闪版）   模式 = %s" % mode)
    print("[H3-V100-Fix]   降级冷却            : %d 步（到期自动回 fp16 重测）" % max(1, _DEMOTE_STEPS))
    print("[H3-V100-Fix]   入口阈值 / 出口阈值   : %.0f / %.0f" % (_DANGER_IN, _DANGER_OUT))
    print("[H3-V100-Fix]   出口检查            : 每次调用（检出 Inf/NaN 即 FP32 重算）")
    if _PROFILE_ON:
        print("[H3-V100-Fix]   kernel 剖析          : 开（只剖析第 2 步，该步会明显变慢）")
    print("[H3-V100-Fix]   永久降级(旧行为)    : %s" % ("开" if _STICKY else "关"))
    if mode in ("tc", "fast"):
        if mode == "fast":
            print("[H3-V100-Fix]   叶子 fp16(TensorCore) : %d 个（默认全走 fp16，越界才当次重算）" % n_fast)
            print("[H3-V100-Fix]   热点自适应          : %s（连中 %d 次固定 FP32）"
                  % ("开" if _FAST_DEMOTE else "关", _FAST_HOT_N))
            print("[H3-V100-Fix]   沿用旧 probe 名单    : %s"
                  % ("开（%d 条）" % len(_FORCED_FP32) if _FORCED_FP32 else "关（现场重新判）"))
            print("[H3-V100-Fix]   学习名单            : %s"
                  % ("开 → %s（本分辨率 + 全局累计，重启沿用）" % _LEARN_DIR if _LEARN_ON else "关"))
            print("[H3-V100-Fix]   整块钉住            : %s"
                  % ("开（一层越界就把同块叶子一起 FP32，更稳但更慢）" if _PIN_BLOCK
                     else "关（只钉越界的那一层；H3FIX_PIN_BLOCK=1 可开）"))
            print("[H3-V100-Fix]   全局名单            : %d 层" % len(_global_names()))
        else:
            print("[H3-V100-Fix]   叶子 fp16(TensorCore) : %d 个" % n_tc)
        print("[H3-V100-Fix]   norm 强制 FP32        : %d 个" % n_norm)
        print("[H3-V100-Fix]   预降级 FP32           : %d 个" % n_fp32)
        print("[H3-V100-Fix]   容器跳过(不改 dtype)  : %d 个" % n_skip)
    else:
        print("[H3-V100-Fix]   FP32 安全路径         : %d 个" % n_fp32)
    print("[H3-V100-Fix]   FinalLayer 豁免       : %d 个" % n_final)
    print("[H3-V100-Fix]   出口还原输入 dtype     : 已开启")
    print("[H3-V100-Fix]   强制 FP32 累加         : 已开启")
    print("=" * 70)


class H3V100FP16Fix:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "mode": (["fast", "tc", "safe", "probe"], {"default": "fast"}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "fix_model"
    CATEGORY = "H3 Fix"

    def fix_model(self, model, mode="fast"):
        _install(model.model.diffusion_model, mode=mode)
        return (model,)


# ============ VAE 时间分块消除：整段一次性解码，去掉 17 帧周期的接缝频闪 ============
_VAE_FULL_ON = os.environ.get("H3FIX_VAE_FULL", "0").strip() != "0"
try:
    _VAE_FULL_MAX_T = int(os.environ.get("H3FIX_VAE_FULL_MAX_T", "48"))
except Exception:
    _VAE_FULL_MAX_T = 48
_VAE_DEBLEND_ON = os.environ.get("H3FIX_VAE_DEBLEND", "1").strip() != "0"
try:
    _VAE_DEBLEND_STR = float(os.environ.get("H3FIX_VAE_DEBLEND_STR", "1.0"))
except Exception:
    _VAE_DEBLEND_STR = 1.0
_VAE_PATCHED = [False]
_VAE_SEAM = 17          # 5 个 latent × 4 帧 - 块首裁掉 3 帧 = 17 帧一块

# 分块长度可调：clip_length 是「原始帧数」，token_drop 决定步进。
# tokens_chunk_size = ceil(clip/vae_ratio_t)，token_overlap = (-token_drop) % tokens_chunk_size，
# 步进 = tokens_chunk_size - token_overlap。
_VAE_CLIP_OVERRIDE = os.environ.get("H3VAE_CLIP_LEN")
_VAE_DROP_OVERRIDE = os.environ.get("H3VAE_TOKEN_DROP")


def _apply_chunk_override(self):
    clip = int(_VAE_CLIP_OVERRIDE)
    drop = int(_VAE_DROP_OVERRIDE) if _VAE_DROP_OVERRIDE not in (None, "") else 0
    rt = int(self.vae_ratio_t)
    self.clip_length = clip
    self.token_drop = drop
    self.frame_pre_padding = (-clip) % rt
    self.tokens_chunk_size = -(-clip // rt)
    self.token_overlap = (-drop) % self.tokens_chunk_size
    self.frame_overlap = max(self.token_overlap * rt - self.frame_pre_padding, 0)
    print("[H3FIX v49] VAE 分块调整：clip=%d 帧 → 每块 %d token，drop=%d，步进 %d token，帧重叠 %d"
          % (clip, self.tokens_chunk_size, drop,
             self.tokens_chunk_size - self.token_overlap, self.frame_overlap))


def _deblend_frames(buf, strength=0.5, period=_VAE_SEAM):
    """把每 period 帧一次的接缝做几帧时间融合。

    成因：VAE 的时间网格是「5 个 latent 出 17 帧」（块首那个 latent 只保留 1 帧），
    每 17 帧就硬生生跳过 3 帧的画面，于是亮度/相位每 0.7 秒抖一下。
    这里在接缝两侧各 2 帧做 5 抽头高斯融合，把那一跳摊平到 5 帧里。
    """
    t = buf.shape[2]
    seams = [i for i in range(1, t) if i % period == 0]
    if not seams:
        return buf
    w = (1.0, 4.0, 6.0, 4.0, 1.0)
    tot = sum(w)
    for s in seams:
        lo, hi = max(0, s - 2), min(t, s + 3)
        res = []
        for k in range(lo, hi):
            acc = None
            for j, wv in enumerate(w):
                idx = min(max(k - 2 + j, 0), t - 1)
                term = buf[:, :, idx] * (wv / tot)
                acc = term if acc is None else acc + term
            res.append(buf[:, :, k] * (1.0 - strength) + acc * strength)
            del acc
        # 相邻接缝相距 17 帧，窗口不重叠，所以逐缝写回是安全的
        for off, val in enumerate(res):
            buf[:, :, lo + off] = val
        del res
    return buf


def _patch_vae():
    """把 MiniMaxH3VideoVAE.decode_temporal 换成「整段一次解码」。

    原生解码每 5 个 latent token（正好 17 帧）切一刀，各自独立解码、各取各自那一段：
    每刀都重新起手，块首帧的亮度与相位跟上一块接不上，于是每 17 帧闪一下。
    整段喂给 decoder.iter_decode 时它本来是块流式的，块之间共享残差流和 global
    token，接缝自然不存在。
    """
    if _VAE_PATCHED[0]:
        return
    try:
        import comfy.ldm.minimax.vae as _vae_mod
        import comfy.model_management as _mm
    except Exception as e:
        print("[H3FIX v49] VAE 补丁跳过（导入失败）：%s" % e)
        return

    cls = getattr(_vae_mod, "MiniMaxH3VideoVAE", None)
    if cls is None:
        return
    if _VAE_CLIP_OVERRIDE:
        _orig_init = cls.__init__
        if not getattr(_orig_init, "_h3fix_chunk", False):
            def __init__(self, *args, **kwargs):
                _orig_init(self, *args, **kwargs)
                try:
                    _apply_chunk_override(self)
                except Exception as e:
                    print("[H3FIX v49] 分块调整失败（忽略）：%s" % e)
            __init__._h3fix_chunk = True
            cls.__init__ = __init__

    orig = cls.decode_temporal
    if getattr(orig, "_h3fix_full", False):
        _VAE_PATCHED[0] = True
        return

    def decode_temporal(self, z, output_buffer=None):
        if not _VAE_FULL_ON:
            return orig(self, z, output_buffer)
        t = int(z.shape[2])
        if t < 2 or t > _VAE_FULL_MAX_T:
            return orig(self, z, output_buffer)

        planned = int(self.decode_output_shape(z.shape)[2])
        # 整段一次解密：画布按「每个 latent 给 4 帧」开，解完再按参考口径裁块首
        raw_shape = (z.shape[0], self.decoder.out_channels, t * self.vae_ratio_t,
                     z.shape[3] * self.vae_ratio, z.shape[4] * self.vae_ratio)
        orig_shape_fn = self.decode_output_shape
        self.decode_output_shape = lambda shape: raw_shape
        try:
            part = self._adaptive_decode(z)
        except Exception as e:
            self.decode_output_shape = orig_shape_fn
            print("[H3FIX v49] 整段解码失败，回退分块：%s" % e)
            return orig(self, z, output_buffer)
        finally:
            self.decode_output_shape = orig_shape_fn

        # 每 5 个 latent（20 帧）为一块，块首 3 帧是「起手帧」，参考口径直接丢掉
        keep = []
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        pad = self.frame_pre_padding
        for f0 in range(0, part.shape[2], chunk_dec):
            keep.extend(range(f0 + pad, min(f0 + chunk_dec, part.shape[2])))
        keep = keep[:planned] if len(keep) >= planned else keep
        if len(keep) < planned:
            print("[H3FIX v49] 整段解码帧数对齐失败（%d/%d），回退分块" % (len(keep), planned))
            del part
            return orig(self, z, output_buffer)

        part = self._finalize_pixels(part)
        idx = torch.tensor(keep, device=part.device, dtype=torch.long)
        part = part.index_select(2, idx)

        buf = output_buffer
        if buf is None:
            buf = torch.empty(self.decode_output_shape(z.shape), dtype=torch.float32,
                              device=_mm.intermediate_device())
        n = min(part.shape[2], buf.shape[2])
        buf[:, :, :n] = part[:, :, :n].to(buf.device, buf.dtype)
        if n < buf.shape[2]:
            buf[:, :, n:] = buf[:, :, max(n - 1, 0):n]
        print("[H3FIX v49] VAE 整段解码：T=%d → %d 帧（不分块，无 17 帧接缝）" % (t, n))
        self._h3fix_full_used = True   # 告诉外层：这次没有接缝，别再去做去闪
        del part
        return buf

    decode_temporal._h3fix_full = True
    cls.decode_temporal = decode_temporal
    _VAE_PATCHED[0] = True
    if _VAE_FULL_ON:
        print("[H3FIX v49] VAE 整段解码开启（≤%d token），超长自动回退分块" % _VAE_FULL_MAX_T)

    if _VAE_DEBLEND_ON:
        orig_decode = cls.decode
        if not getattr(orig_decode, "_h3fix_deblend", False):
            def decode(self, z, output_buffer=None):
                out = orig_decode(self, z, output_buffer)
                if getattr(self, "_h3fix_full_used", False):
                    self._h3fix_full_used = False
                    return out
                period = max(1, int(self.tokens_chunk_size * self.vae_ratio_t - self.frame_pre_padding))
                if _VAE_DEBLEND_ON and out.shape[2] > period:
                    try:
                        _deblend_frames(out, _VAE_DEBLEND_STR, period)
                        print("[H3FIX v49] 接缝去闪：%d 帧，%d 处 × 5 帧融合（强度 %.2f，周期 %d 帧）"
                              % (out.shape[2], out.shape[2] // period, _VAE_DEBLEND_STR, period))
                    except Exception as e:
                        print("[H3FIX v49] 接缝去闪失败（忽略）：%s" % e)
                return out

            decode._h3fix_deblend = True
            cls.decode = decode
            print("[H3FIX v49] 接缝去闪已开启（每 %d 帧一处，强度 %.2f）"
                  % (_VAE_SEAM, _VAE_DEBLEND_STR))


_patch_vae()

NODE_CLASS_MAPPINGS = {"H3V100FP16Fix": H3V100FP16Fix}
NODE_DISPLAY_NAME_MAPPINGS = {"H3V100FP16Fix": "H3 V100 FP16 修复"}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
