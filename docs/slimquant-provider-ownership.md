# SGLang SlimQuant provider 归属

SGLang 选择已安装的 `hcu_sglang:register` 插件入口时，adapter 跳过 legacy
SlimQuant 的完整激活步骤，包括权重加载 shim 和量化注册，由 plugin 提供格式支持。
无需额外设置 `HCU_SLIMQUANT=0`；已有配方中的显式 `0` 仍关闭 legacy 实现。

判断遵循 `SGLANG_PLUGINS` 白名单，以及 `SGLANG_PLATFORM` 对未选中平台发行包的
排除规则，只读取安装元数据，不导入 plugin 或提前执行其注册入口。
未安装或未选择该 plugin 时，保留 adapter 原有激活行为。变量默认值仍为 `1`。
plugin 入口加载失败不表示可安全回退到 legacy；两者的权重加载和 MoE 路径不同。

CPU 回归覆盖入口发现、白名单、平台排除及两条实际激活分支。
该接线不修改 SlimQuant 数学实现、底层 GEMM 或 DeepEP 双 ABI 桥；
CPU 回归不代表目标分支组合的模型精度、性能或 GPU 验收通过。

2026-11-27：基于 `7ea3a711` 的候选通过 provider 4 项与目标已有 DeepEP
dispatch 3 项 CPU 回归，L0 通过（31 项警告）；未改运行服务。

## 2026-11-30 review 修复

入口发现只用于决定启动时的 provider 候选，不等于已成功接管。
自动避让 legacy 时同步安装 ModelConfig 量化检查 guard：检查 SlimQuant 模型前后，
要求 plugin 完整注册已结束，且实际量化注册表中的 provider 属于 plugin。
plugin 导入失败、注册异常或缺少 provider 时明确报错，不静默恢复 legacy。
其他量化模型不受该检查限制；adapter-only 路径保持原激活步骤。

此协议需与带 `_slimquant_provider_ready` 就绪标志及旧格式转换支持的 plugin
修复配套使用。guard 安装失败直接抛出，避免仅记录警告后继续启动。
CPU 回归使用固定官方源码的插件加载入口复现导入失败和注册失败，验证
SlimQuant 检查停止、成功接管放行及其他模型回退；未启动或修改 GPU 服务。

就绪检查优先读取 SGLang ModelConfig 已规范化的 checkpoint 量化配置，
量化方法名按官方校验规则忽略大小写。原生 HIP 下由配套 plugin 在官方量化
校验中处理从 checkpoint 自动推断的 SlimQuant，无需额外指定量化参数。
