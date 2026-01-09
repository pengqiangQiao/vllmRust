# AI/ML 框架集成说明

本文档详细说明了 vllmRust 项目中新增的 5 个 AI/ML 框架集成模块。

## 📋 概览

| 框架 | 模块文件 | 主要用途 | 特点 |
|------|---------|---------|------|
| **Burn** | `burn_integration.rs` | 深度学习训练和推理 | 类型安全、多后端支持 |
| **Candle** | `candle_integration.rs` | 高性能ML推理 | Hugging Face集成、轻量级 |
| **llama.cpp** | `llamacpp_integration.rs` | LLaMA模型推理 | 极致性能、量化支持 |
| **Ollama** | `ollama_integration.rs` | 本地模型运行 | 简单易用、自动管理 |
| **SGLang** | `sglang_integration.rs` | 结构化生成 | 约束生成、格式化输出 |

## 🔥 Burn 深度学习框架

### 简介
Burn 是一个用 Rust 编写的深度学习框架，提供类型安全的张量操作和自动微分。

### 主要功能
- ✅ 神经网络模型构建
- ✅ 训练和推理
- ✅ 自动微分
- ✅ 多后端支持 (CPU, CUDA, WebGPU)
- ✅ 张量操作

### 使用示例
```rust
use burn_integration::*;

// 创建训练配置
let config = BurnTrainingConfig {
    batch_size: 32,
    learning_rate: 0.001,
    epochs: 10,
    ..Default::default()
};

// 训练模型
let trainer = BurnTrainer::new(config);
let losses = trainer.train()?;

// 推理
let input = vec![0.0; 784];
let output = trainer.inference(input)?;
```

### 适用场景
- 从头训练深度学习模型
- 需要类型安全的张量操作
- 跨平台部署 (CPU/GPU)
- 研究和实验

## 🕯️ Candle ML 框架

### 简介
Candle 是 Hugging Face 开发的 Rust ML 框架，专注于高性能推理。

### 主要功能
- ✅ Hugging Face 模型加载
- ✅ Safetensors 格式支持
- ✅ CUDA 和 Metal 加速
- ✅ 轻量级推理引擎
- ✅ 模型转换工具

### 使用示例
```rust
use candle_integration::*;

// 创建推理引擎
let config = CandleInferenceConfig::default();
let engine = CandleInferenceEngine::new(config)?;

// 加载模型
engine.load_model("model.safetensors")?;

// 推理
let input = vec![0.1; 100];
let output = engine.predict(input)?;
```

### 适用场景
- 使用 Hugging Face 预训练模型
- 高性能推理需求
- 生产环境部署
- GPU 加速推理

## 🦙 llama.cpp 推理引擎

### 简介
llama.cpp 是一个高性能的 LLaMA 模型推理引擎，支持多种量化格式。

### 主要功能
- ✅ 极致的 CPU 性能优化
- ✅ 多种量化格式 (Q4_0, Q5_0, Q8_0 等)
- ✅ GGUF 模型格式
- ✅ GPU 加速 (CUDA, Metal, OpenCL)
- ✅ 低内存占用
- ✅ 流式生成

### 使用示例
```rust
use llamacpp_integration::*;

// 创建推理引擎
let config = LlamaCppConfig::default();
let mut engine = LlamaCppEngine::new(config);

// 加载模型
engine.load_model()?;

// 生成文本
let generated = engine.generate("你好，请介绍一下 Rust", 50)?;

// 获取嵌入向量
let embeddings = engine.get_embeddings("测试文本")?;
```

### 量化格式
- **Q2_K**: 2-bit, 最小模型
- **Q4_0/Q4_1**: 4-bit, 推荐用于大多数场景
- **Q5_0/Q5_1**: 5-bit, 更高质量
- **Q8_0**: 8-bit, 最高质量

### 适用场景
- 本地运行大语言模型
- 资源受限环境
- 需要量化模型
- CPU 推理优化

## 🦙 Ollama 本地模型运行

### 简介
Ollama 是一个本地运行大模型的工具，提供简单易用的 API。

### 主要功能
- ✅ 一键安装和运行
- ✅ 自动模型下载和管理
- ✅ RESTful API 接口
- ✅ 流式输出支持
- ✅ 多模型支持
- ✅ 聊天对话接口

### 使用示例
```rust
use ollama_integration::*;

// 创建客户端
let config = OllamaConfig::default();
let client = OllamaClient::new(config);

// 列出可用模型
let models = client.list_models().await?;

// 生成文本
let response = client.generate("llama2", "解释一下 Rust").await?;

// 聊天对话
let messages = vec![
    ChatMessage {
        role: "user".to_string(),
        content: "你好".to_string(),
    },
];
let chat_response = client.chat("llama2", messages).await?;
```

### 支持的模型
- LLaMA 2 (7B, 13B, 70B)
- Mistral (7B)
- Mixtral (8x7B)
- Qwen (多个版本)
- Code Llama
- Vicuna
- Orca

### 适用场景
- 快速原型开发
- 本地开发和测试
- 隐私敏感应用
- 离线环境部署
- 教育和学习

## 🔧 SGLang 结构化生成

### 简介
SGLang 是一个用于大模型结构化生成的框架，支持约束生成和格式化输出。

### 主要功能
- ✅ JSON/XML/YAML 格式化输出
- ✅ 约束生成和验证
- ✅ 模板编程接口
- ✅ RadixAttention 优化
- ✅ 复杂生成逻辑支持

### 使用示例
```rust
use sglang_integration::*;

// 创建运行时
let config = SGLangConfig::default();
let runtime = SGLangRuntime::new(config);

// JSON 生成
let mut program = SGLangProgram::new(
    "生成一个关于 {topic} 的 JSON 对象".to_string()
);
program.set_variable("topic".to_string(), "用户资料".to_string());

let constraint = GenerationConstraint {
    format: OutputFormat::Json,
    schema: None,
    required_fields: vec!["name".to_string(), "age".to_string()],
    max_length: Some(500),
};
program.set_constraint(constraint);

// 执行程序
let output = runtime.execute(&program).await?;
```

### 输出格式
- **JSON**: 结构化数据输出
- **XML**: 标记语言格式
- **YAML**: 配置文件格式
- **Custom**: 自定义格式

### 适用场景
- API 响应生成
- 数据提取和转换
- 代码生成
- 文档生成
- 工作流自动化

## 🚀 快速开始

### 1. 安装依赖
```bash
cargo build
```

### 2. 运行演示
```bash
cargo run
```

### 3. 运行测试
```bash
cargo test
```

## 📊 框架对比

| 特性 | Burn | Candle | llama.cpp | Ollama | SGLang |
|------|------|--------|-----------|--------|--------|
| **训练** | ✅ | ❌ | ❌ | ❌ | ❌ |
| **推理** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **量化** | ✅ | ✅ | ✅ | ✅ | ❌ |
| **GPU加速** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **易用性** | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **性能** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **生态** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |

## 💡 选择建议

### 选择 Burn 如果你需要：
- 从头训练深度学习模型
- 类型安全的张量操作
- 灵活的模型架构

### 选择 Candle 如果你需要：
- 使用 Hugging Face 预训练模型
- 高性能推理
- 生产环境部署

### 选择 llama.cpp 如果你需要：
- 运行量化的大语言模型
- 极致的 CPU 性能
- 低内存占用

### 选择 Ollama 如果你需要：
- 快速开始使用大模型
- 简单的 API 接口
- 自动模型管理

### 选择 SGLang 如果你需要：
- 结构化输出 (JSON/XML)
- 约束生成
- 复杂的生成逻辑

## 📚 参考资源

- [Burn 官方文档](https://burn.dev/)
- [Candle GitHub](https://github.com/huggingface/candle)
- [llama.cpp GitHub](https://github.com/ggerganov/llama.cpp)
- [Ollama 官网](https://ollama.ai/)
- [SGLang GitHub](https://github.com/sgl-project/sglang)

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License