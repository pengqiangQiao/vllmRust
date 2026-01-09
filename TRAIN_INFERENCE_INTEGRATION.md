# 训推一体化功能

本文档说明 vllmRust 项目的训推一体化能力，包括 LoRA 增量训练和模型格式转换（Mcore-Bridge）。

## 📋 概览

| 模块 | 文件 | 主要功能 | 对标产品 |
|------|------|---------|---------|
| **LoRA 训练** | `lora_training.rs` | 参数高效微调 | Megatron-SWIFT |
| **格式转换** | `model_converter.rs` | 权重格式互转 | Mcore-Bridge |

## 🎯 LoRA 增量训练

### 核心原理
```
W = W₀ + ΔW = W₀ + BA
```
- `W₀`: 预训练权重（冻结）
- `B, A`: 低秩矩阵
- `rank`: LoRA 秩（4-64）

### 使用示例
```rust
use lora_training::*;

// 创建配置
let config = LoRAConfig {
    rank: 8,
    alpha: 16.0,
    target_modules: vec!["q_proj".to_string(), "v_proj".to_string()],
    learning_rate: 3e-4,
    epochs: 3,
    batch_size: 4,
    ..Default::default()
};

// 训练
let mut trainer = LoRATrainer::new(config);
trainer.initialize_lora_layers(model_config)?;
let metrics = trainer.train(1000)?;

// 保存
trainer.save_lora_weights("lora_weights.safetensors")?;
```

### 性能优势
| 指标 | 全量微调 | LoRA | 提升 |
|------|---------|------|------|
| 显存占用 | 100% | 30% | 3.3x |
| 训练时间 | 100% | 33% | 3x |
| 可训练参数 | 100% | <1% | 100x+ |

### 应用场景
1. 指令微调 (Instruction Tuning)
2. 领域适配 (Domain Adaptation)
3. 多任务学习
4. 个性化定制

## 🔄 模型格式转换

### 支持格式
- **GGUF**: llama.cpp 量化格式
- **Safetensors**: Hugging Face 标准
- **PyTorch**: 训练格式
- **ONNX**: 跨平台格式

### 使用示例
```rust
use model_converter::*;

// PyTorch -> Safetensors
let config = ConversionConfig {
    source_format: ModelFormat::PyTorch,
    target_format: ModelFormat::Safetensors,
    quantization: None,
    ..Default::default()
};

let converter = ModelConverter::new(config);
converter.convert("model.pt", "model.safetensors")?;

// Safetensors -> GGUF (Q4 量化)
let config = ConversionConfig {
    source_format: ModelFormat::Safetensors,
    target_format: ModelFormat::GGUF,
    quantization: Some(QuantizationType::GGUF_Q4_0),
    ..Default::default()
};

converter.convert("model.safetensors", "model-q4.gguf")?;
```

### 转换路径
```
PyTorch ──────> Safetensors ──────> GGUF
   │                 │                 │
   └────────> ONNX <─┴────────> TensorFlow
```

## 💡 训推一体化工作流

```
1. 训练阶段
   ├── 使用 Burn/PyTorch 训练基础模型
   └── 使用 LoRA 进行增量微调

2. 转换阶段
   ├── 转换为 Safetensors 标准格式
   └── 量化为 GGUF Q4 格式

3. 推理阶段
   ├── 使用 llama.cpp 高效推理
   ├── 部署到推理网关
   └── CUDA 加速或 WASM 浏览器端
```

## 📊 性能对比

### LoRA vs 全量微调
| 模型 | 全量权重 | LoRA 权重 | 压缩比 |
|------|---------|----------|--------|
| LLaMA-7B | 14GB | 8MB | 1750x |
| LLaMA-13B | 26GB | 16MB | 1625x |
| LLaMA-70B | 140GB | 84MB | 1667x |

### 格式转换效果
| 转换 | 原始大小 | 转换后 | 压缩比 |
|------|---------|--------|--------|
| FP32 -> FP16 | 14GB | 7GB | 2x |
| FP32 -> INT8 | 14GB | 3.5GB | 4x |
| FP32 -> Q4 | 14GB | 1.75GB | 8x |

## 🚀 快速开始

### 1. LoRA 训练
```bash
# 运行 LoRA 训练示例
cargo run
# 选择模块 16: LoRA 增量训练
```

### 2. 模型转换
```bash
# 运行模型转换示例
cargo run
# 选择模块 17: 模型格式转换
```

## 📚 参考资源
- [LoRA 论文](https://arxiv.org/abs/2106.09685)
- [Megatron-SWIFT](https://github.com/modelscope/swift)
- [llama.cpp](https://github.com/ggerganov/llama.cpp)
- [Safetensors](https://github.com/huggingface/safetensors)

## 🤝 贡献
欢迎提交 Issue 和 Pull Request！

## 📄 许可证
MIT License