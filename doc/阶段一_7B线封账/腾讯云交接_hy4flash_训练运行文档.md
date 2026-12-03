# 腾讯云服务器移交文档 —— 7B 模型训练运行（交接对象：hy4 flash）

> 移交日期：2026-11-25 ｜ 项目：homeostatic 情绪智能体（詹姆斯环路）｜ 底座：Qwen2.5-7B-Instruct-AWQ
> 交接人：Trae（本地开发端）｜ 本文档配套 `upload/` 开工包，源仓库：https://github.com/Huzhenghua/emotion_model.git （公开）
> **GPU 切换提示**：本机不上传 GitHub；所有可下载产物统一放在 `output/`。拿到 GPU 实例后请切换到 `output/emotion_model_code_20261125.zip` 作为开工包（方式 B），按第三节四步走，冒烟判读通过后生成 `baselines_7b.json`。本机权重已下载到 `emotion_model/Qwen2.5-7B-Instruct-AWQ`（不入 zip/output；云端可按第三节步骤③重下或自行拷贝）。

---

## 一、项目一句话 + 权威文档索引

homeostatic 情绪智能体：给 LLM 加一个内部状态层（arousal/valence 等）+ FiLM 调制器 + 提取门，在闭环协议中让情绪状态受事件驱动并影响生成。**1.5B 时代已封账（v0.11）**，当前推进 **7B 底座升级线**。

接手前必读（都在代码包内）：

| 文档 | 内容 | 优先级 |
|------|------|--------|
| `doc/plan.md` | 权威计划书：7B 三决策、六步路线、判据、成本 | ★★★ 每步开工前对照 |
| `doc/version.md` | 版本档案：v0.11 封箱全记录（control/readonly FAIL、相位错位实证） | ★★ 背景 |
| `doc/mistake.md` | 错误档案 #1–#17（**排障先查这里**，v1–v6 Kaggle 教训都在） | ★★★ 出错先查 |
| 各模块 docstring | 架构细节的唯一权威（项目无顶层 CLAUDE.md，勿找） | ★ 按需 |

---

## 二、当前坐标与六步路线

**坐标**：步骤①（云端加载复验）进行中——本地 AWQ 冒烟已过（Windows 1.8 tok/s），云端 GPU 冒烟未跑。Kaggle T4 排队 2.5h 未出，腾讯云是并行/替代路线。

**六步路线（顺序执行，每步有退出判据，不许跳步）**：

1. **① 加载冒烟**（已过本地，云端待跑）→ 产出 steady tok/s
2. **② 探针重标定**：在 7B 激活上重训线性探针；末4层取层逻辑不变，只改 hidden 维度 1536→**3584**；旧 1.5B 探针退役保留
3. **③ FiLM 调制器适配**：hidden 3584，**全新初始化，不从 1.5B 迁移**（决策②，无讨价还价空间）
4. **④ 裸基线 `baselines_7b.json`**：后续所有 7B 判据的参照系。**⚠️ 裸基线落地之前不碰任何训练**
5. **⑤ 闭环最小冒烟**：小 trial 5–10 探路；前置便宜检查：7B 裸模型状态层分布（arousal setpoint 0.5 与事件通路单侧性是 1.5B 事实，判据④箱体口径 <0.55/≥0.65 可能需按 7B 动态范围重定）
6. **⑥ ⑤b 行为层重验**：7B 能用系统提示回放答题 → 通过；仍不行 → "系统提示绑定弱"是跨规模现象，本身入档

**如实告知（哪些能直接跑、哪些脚本还没写）**：

| 内容 | 状态 |
|------|------|
| 冒烟脚本 `eval/smoke_7b_load.py` | ✅ 就绪（`--model` 参数化，默认 AWQ 目录；自动检测 quantization_config 分 AWQ/bf16 双路径；输出 kernel 判读——模块名含 exllama/marlin 与否；warmup+steady 双次计时） |
| 1.5B 评估脚本 `eval/run_eval.py`（trial 级断点续跑） | ✅ 就绪，但 **7B 适配是待办**（模型路径/维度参数） |
| 探针重标定脚本（步骤②） | ❌ **待写**，写时必须遵守断点续跑纪律（见第六节） |
| FiLM 训练脚本 7B 版（步骤③） | ❌ 待写（1.5B 版在 `rl/` 可参照结构） |

---

## 三、环境搭建（腾讯云，四步照抄）

### 0. 机型要求
- GPU 实例（T4 16GB 起步；AWQ 权重 6.5GB + FiLM/激活，16GB 充裕）
- 系统：Linux + NVIDIA 驱动。**驱动版本决定 torch 走哪条路（见下方 fallback）**
- Python ≥3.10（Kaggle 实测 3.13 全链路通过）

### 1. 拿代码（二选一）
```bash
# 方式 A：clone（仓库公开，快）
git clone --depth 1 https://github.com/Huzhenghua/emotion_model.git && cd emotion_model
# 方式 B：GitHub 不通时，用开工包 zip
unzip emotion_model_code_20261125.zip -d emotion_model && cd emotion_model
```

### 2. 装依赖（三个坑已排平，照抄勿改）
```bash
pip install "torch>=2.13,<2.16"            # 必须从 PyPI 装；cu128 官方 index 没有 2.13+
pip uninstall -y torchvision torchaudio     # 预装版与 torch 2.13+ ABI 冲突，炸 transformers 导入链
pip install -r requirements.txt             # transformers>=5.23 + gptqmodel>=7.12 + accelerate + modelscope
python -c "import transformers, gptqmodel; print(transformers.__version__, gptqmodel.__version__)"
```
✅ Kaggle 实测通过组合：torch 2.15.0+cu132 / transformers 5.24.0 / gptqmodel 7.12.2 / Python 3.13

**⚠️ 驱动 fallback**：torch 2.15.0+cu132 wheel 需要 NVIDIA 驱动 ≥580。若腾讯云镜像驱动较旧报 CUDA init 错误，退而装 `pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128`（驱动 ≥570 即可），此时 gptqmodel 安全检查会拒绝 torch<2.13，加环境变量绕过（先例：Windows 本地 torch 2.9.1 跑 AWQ 冒烟已过）：
```bash
export GPTQ_BYPASS_SAFETY_CHECKS=1
```

### 3. 下模型（ModelScope，国内腾讯云内网快）
```bash
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct-AWQ', cache_dir='./')"
```
权重不入 git（.gitignore 已挡 `Qwen2.5-*/`）；实例清盘后重下即可（~5GB）。

### 4. 冒烟（GPU 环境）
```bash
python eval/smoke_7b_load.py --model ./Qwen2.5-7B-Instruct-AWQ
```

---

## 四、冒烟判读标准（关键验收）

| steady tok/s | 结论 | 动作 |
|--------------|------|------|
| **5–15 且 kernel 判读输出"快 kernel 命中: exllama"** | exllama kernel 挂上（T4=sm75 不支持 marlin sm80+，exllama 应可用）| ✅ 回填 440 轮闭环成本，开工步骤② |
| **~2 或更低，或 kernel 判读输出"未检测到标记"** | 纯 torch kernel（gptqmodel 退回慢路径）| 换装载路径，回传完整输出 |
| OOM | 显存不足 | 脚本自动降级 device_map=auto；仍 OOM 回传 |

**注意**：速度与 kernel 判读输出须一起看——只看速度不够，判读行会直接打印 exllama/marlin 命中情况。同时核对冒烟输出：`hidden_size=3584`、`28 层`、`vocab 151665`（与 1.5B tokenizer 逐位一致，这是探针/协议零改动的前提）。

---

## 五、训练实际要跑什么（步骤②③④摘要）

- **探针（步骤②）**：从 7B 模型末 4 层取 hidden states（3584 维）训练线性探针。数据与协议沿用 1.5B 时代的注入协议（`eval/inject_events.py` 可参照），**激活采集跑在 GPU，探针训练本身很轻**（线性/MLP，CPU 都能训）。
- **FiLM（步骤③）**：调制器输入情绪状态向量、输出 per-layer (γ,β)，维度适配 3584。全新初始化。参照 `rl/` 下 1.5B 结构。
- **裸基线（步骤④）**：`baselines_7b.json`——7B 裸模型（无状态层）在闭环协议下的行为记录。**这是里程碑，落地之前不碰任何训练。** 生成命令（冒烟通过后）：`python eval/run_eval.py --model ./Qwen2.5-7B-Instruct-AWQ --out baselines_7b.json --trials 5 --label naked7b`（先小 trial 探路，断点续跑日志自动落盘）
- 440 轮闭环协议完整说明在 `doc/plan.md` 阶段记录 + `eval/run_eval.py` 顶部 docstring。

---

## 六、纪律（强制，违反会导致返工）

1. **断点续跑三件套**（一切超过几分钟的 GPU/CPU 脚本，无豁免）：
   - 逐最小工作单元 JSONL append+flush 落盘，不攒批
   - 种子绑定单元：`seed = base_seed + crc32(unit_id) % 100000`（**禁用 Python 内置 hash()**，PYTHONHASHSEED 会随机化）
   - 启动查盘跳过已完成单元
   - 参照实现：`eval/run_eval.py`（Progress 类）、`rl/train_rl.py`（按组 checkpoint）、`eval/inject_events.py`（真实崩溃中验证有效）
2. **出错必记**：任何错误（环境、代码、实验）写入 `doc/mistake.md`，带索引排序；解决后补方法。
3. **进度必更**：完成一步后更新 `doc/plan.md` 对应条目；版本迭代写 `doc/version.md`。
4. **git 卫生**：权重/产物不入库（.gitignore 已配置）；长跑中途产物 JSONL 已豁免入库。
5. **成本纪律**：先 CPU/小 trial 验证再上大协议；裸基线先行。

---

## 七、故障速查（血泪浓缩，先查 `doc/mistake.md` #16 前后）

| 症状 | 定因 | 解法 |
|------|------|------|
| `Could not find ... torch>=2.13 (from versions: ...+cu128)` | 用了 pytorch 官方 cu128 index | 改 PyPI：`pip install "torch>=2.13,<2.16"` |
| 装完 torch 变回 +cpu / CUDA 报 not compiled | 装 gptqmodel 等重依赖包时 pip 连带替换了 torch | `--no-deps` 安装或装完核验 `torch.cuda.is_available()`；按第三节 fallback 重装 |
| `ModuleNotFoundError: torchvision::nms` 连带 transformers 导入链炸 | 预装 torchvision 与新 torch ABI 冲突 | `pip uninstall -y torchvision torchaudio` |
| gptqmodel 拒绝加载（安全检查） | torch<2.13 | `GPTQ_BYPASS_SAFETY_CHECKS=1`（仅 fallback 路径需要） |
| AWQ 推理 ~2 tok/s | exllama kernel 未挂上 | 确认 Linux + CUDA 工具链；回传完整日志 |
| `modelscope: command not found` | 用了 CLI 而非 Python API | 用第三节 Python API 写法 |

---

## 八、回传约定

- 每步结果落盘到项目内 json/jsonl（断点续跑日志天然就是回传材料）
- 冒烟完成后回传：steady tok/s + `nvidia-smi` 显存占用 + kernel 挂载信息（smoke 脚本输出里有）
- 判据产物（探针指标、baselines_7b.json）回传给本地端做裁决——**7B 判据口径的裁决权在预注册记录里，不要自行放宽判据**

---

*本文件为移交快照，与 `doc/plan.md` 冲突时以 `doc/plan.md` 为准。*
