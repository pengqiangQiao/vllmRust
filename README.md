# vllmRust - 大模型与多模态模型全生命周期管理

这是一个用Rust实现的大模型全生命周期管理项目，专门为Java程序员设计，帮助理解Rust在AI/ML领域的应用。

## 📚 项目简介

本项目涵盖了大模型与多模态模型的完整生命周期：

### 核心模块
- **🎓 基础语法教程** (basics_tutorial) - 15个章节系统学习Rust基础，每个概念都有Java对比
- **模型训练** (training) - 训练配置、训练循环、检查点保存
- **模型推理** (inference) - 单次推理、批量推理、流式生成
- **模型评测** (evaluation) - 准确率、精确率、召回率、F1、BLEU、ROUGE等指标
- **模型量化** (quantization) - INT8/INT4量化、混合精度量化
- **模型部署** (deployment) - 服务器部署、负载均衡、健康检查
- **数据处理** (data_processing) - 数据加载、预处理、增强、Tokenization
- **多模态处理** (multimodal) - 文本、图像、音频特征提取与融合

### 🆕 AI/ML 框架集成
- **🔥 Burn 框架** (burn_integration) - Rust原生深度学习框架，类型安全的张量操作
- **🕯️ Candle 框架** (candle_integration) - Hugging Face的Rust ML框架，高性能推理
- **🦙 llama.cpp** (llamacpp_integration) - 高性能LLaMA推理引擎，支持量化模型
- **🦙 Ollama** (ollama_integration) - 本地运行大模型，简单易用的API
- **🔧 SGLang** (sglang_integration) - 结构化生成语言，约束生成和格式化输出

##  为Java程序员设计

每个模块都包含详细的Java对比注释，帮助你快速理解Rust概念：

### Rust vs Java 核心概念对比

| Rust概念 | Java对应 | 说明 |
|---------|---------|------|
| `Result<T, E>` | `try-catch` | Rust的错误处理更安全，编译时强制处理 |
| `async/await` | `CompletableFuture` | 异步编程模型 |
| `Arc<RwLock<T>>` | `AtomicReference + synchronized` | 线程安全的共享状态 |
| `trait` | `interface` | 定义行为契约 |
| `enum` | `enum + sealed class` | 更强大的枚举类型 |
| `Option<T>` | `Optional<T>` | 处理可能为空的值 |
| `Vec<T>` | `ArrayList<T>` | 动态数组 |
| `HashMap<K, V>` | `HashMap<K, V>` | 哈希表 |

## 🚀 快速开始

### 前置要求

- Rust 1.70+ (安装: https://rustup.rs/)
- Cargo (Rust包管理器，随Rust一起安装)

### 安装依赖

```bash
cargo build
```

### 运行示例

```bash
# 运行完整功能演示（默认）
cargo run

# 运行基础语法教程
# 修改 src/main.rs 中的 run_mode 变量为 "tutorial"

# 运行测试
cargo test

# 查看文档
cargo doc --open
```

### 🎓 基础语法教程

本项目包含一个完整的Rust基础语法教程模块（[`basics_tutorial.rs`](src/basics_tutorial.rs)），专门为Java程序员设计！

**教程内容（15个章节）：**

1. **变量与可变性** - let、mut、const、shadowing
2. **数据类型** - 整数、浮点、布尔、字符、元组、数组
3. **所有权系统** - Rust最核心的概念，与Java GC的对比
4. **引用与借用** - 不可变引用、可变引用、借用规则
5. **结构体** - 类似Java的类，但没有继承
6. **枚举与模式匹配** - 比Java枚举强大得多
7. **错误处理** - Result<T, E> vs try-catch
8. **泛型** - 与Java泛型的异同
9. **Trait** - 类似Java的interface
10. **生命周期** - Rust特有的概念，Java没有
11. **闭包** - 类似Java的Lambda表达式
12. **集合类型** - Vec、HashMap等
13. **并发编程** - 线程安全由编译器保证
14. **智能指针** - Box、Rc、Arc等
15. **模块系统** - 代码组织方式

**如何运行教程：**

1. 打开 [`src/main.rs`](src/main.rs)
2. 找到 `let run_mode = "full";` 这一行
3. 修改为 `let run_mode = "tutorial";`
4. 运行 `cargo run`

每个章节都包含：
- ✅ 详细的Rust代码示例
- ✅ 对应的Java代码对比
- ✅ 清晰的中文注释说明
- ✅ 实际运行输出

## 📁 项目结构

```
vllmRust/
├── Cargo.toml                  # 项目配置 (类似pom.xml或build.gradle)
├── README.md                   # 项目说明
└── src/
    ├── main.rs                 # 主程序入口
    ├── basics_tutorial.rs      # 🎓 Rust基础语法教程（15个章节）
    ├── training.rs             # 模型训练模块
    ├── inference.rs            # 模型推理模块
    ├── evaluation.rs           # 模型评测模块
    ├── quantization.rs         # 模型量化模块
    ├── deployment.rs           # 模型部署模块
    ├── data_processing.rs      # 数据处理模块
    ├── multimodal.rs           # 多模态处理模块
    ├── burn_integration.rs     # 🔥 Burn 深度学习框架集成
    ├── candle_integration.rs   # 🕯️ Candle ML 框架集成
    ├── llamacpp_integration.rs # 🦙 llama.cpp 推理引擎集成
    ├── ollama_integration.rs   # 🦙 Ollama 本地模型运行集成
    ├── sglang_integration.rs   # 🔧 SGLang 结构化生成集成
    ├── cuda_optimization.rs    # ⚡ CUDA/cuDNN 推理优化
    ├── wasm_integration.rs     # 🌐 WebAssembly 集成
    └── inference_gateway.rs    # 🔥 高并发推理网关
```

## 💡 核心模块说明

### 1. 模型训练 (training.rs)

```rust
// Rust代码
let config = TrainingConfig {
    batch_size: 32,
    learning_rate: 0.001,
    epochs: 10,
    ..Default::default()
};

let trainer = Trainer::new(config);
trainer.initialize_model(100, 10).await?;
let metrics = trainer.train(50).await?;
```

**Java对比：**
```java
TrainingConfig config = new TrainingConfig();
config.setBatchSize(32);
config.setLearningRate(0.001);
config.setEpochs(10);

Trainer trainer = new Trainer(config);
trainer.initializeModel(100, 10);
List<TrainingMetrics> metrics = trainer.train(50);
```

### 2. 模型推理 (inference.rs)

```rust
// Rust代码
let engine = InferenceEngine::new(config);
engine.load_model("model.json").await?;

let input = InferenceInput::from_text("Hello");
let output = engine.predict(input).await?;
```

**Java对比：**
```java
InferenceEngine engine = new InferenceEngine(config);
engine.loadModel("model.json");

InferenceInput input = InferenceInput.fromText("Hello");
InferenceOutput output = engine.predict(input);
```

### 3. 模型评测 (evaluation.rs)

```rust
// Rust代码
let mut evaluator = Evaluator::new();
evaluator.add_prediction(0.8, 1.0);
evaluator.add_prediction(0.3, 0.0);

let metrics = evaluator.generate_report();
evaluator.print_report();
```

**Java对比：**
```java
Evaluator evaluator = new Evaluator();
evaluator.addPrediction(0.8, 1.0);
evaluator.addPrediction(0.3, 0.0);

EvaluationMetrics metrics = evaluator.generateReport();
evaluator.printReport();
```

### 4. 模型量化 (quantization.rs)

```rust
// Rust代码
let config = QuantizationConfig {
    quant_type: QuantizationType::Int8,
    ..Default::default()
};

let mut quantizer = Quantizer::new(config);
let quantized_model = quantizer.quantize_model(&model)?;
```

**Java对比：**
```java
QuantizationConfig config = new QuantizationConfig();
config.setQuantType(QuantizationType.INT8);

Quantizer quantizer = new Quantizer(config);
Map<String, int[]> quantizedModel = quantizer.quantizeModel(model);
```

### 5. 模型部署 (deployment.rs)

```rust
// Rust代码
let config = DeploymentConfig {
    host: "0.0.0.0".to_string(),
    port: 8080,
    ..Default::default()
};

let server = ModelServer::new(config);
server.start().await?;

let result = server.predict("input".to_string()).await?;
```

**Java对比：**
```java
@SpringBootApplication
public class ModelServer {
    public static void main(String[] args) {
        DeploymentConfig config = new DeploymentConfig();
        config.setHost("0.0.0.0");
        config.setPort(8080);
        
        ModelServer server = new ModelServer(config);
        server.start();
    }
}
```

### 6. 数据处理 (data_processing.rs)

```rust
// Rust代码
let mut dataset = Dataset::new();
dataset.add_sample(sample);

let (train, test) = dataset.split(0.8);
let normalized = DataPreprocessor::normalize(&train);
```

**Java对比：**
```java
Dataset dataset = new Dataset();
dataset.addSample(sample);

Pair<Dataset, Dataset> split = dataset.split(0.8);
Dataset normalized = DataPreprocessor.normalize(split.getLeft());
```

### 7. 多模态处理 (multimodal.rs)

```rust
// Rust代码
let mut data = MultimodalData::new("sample_1");
data.add_modality(ModalityType::Text, text_bytes);
data.add_modality(ModalityType::Image, image_bytes);

let processor = MultimodalProcessor::new(FusionStrategy::Early);
let features = processor.process(&data)?;
```

**Java对比：**
```java
MultimodalData data = new MultimodalData("sample_1");
data.addModality(ModalityType.TEXT, textBytes);
data.addModality(ModalityType.IMAGE, imageBytes);

MultimodalProcessor processor = new MultimodalProcessor(FusionStrategy.EARLY);
double[] features = processor.process(data);
```

### 8. Burn 深度学习框架 (burn_integration.rs)

```rust
// Rust代码
let config = BurnTrainingConfig {
    batch_size: 32,
    learning_rate: 0.001,
    epochs: 10,
    ..Default::default()
};

let trainer = BurnTrainer::new(config);
let losses = trainer.train()?;
```

**Java对比：**
```java
BurnTrainingConfig config = new BurnTrainingConfig();
config.setBatchSize(32);
config.setLearningRate(0.001);
config.setEpochs(10);

BurnTrainer trainer = new BurnTrainer(config);
List<Float> losses = trainer.train();
```

### 9. Candle ML 框架 (candle_integration.rs)

```rust
// Rust代码
let config = CandleInferenceConfig::default();
let engine = CandleInferenceEngine::new(config)?;

engine.load_model("model.safetensors")?;
let output = engine.predict(input)?;
```

**Java对比：**
```java
CandleInferenceConfig config = new CandleInferenceConfig();
CandleInferenceEngine engine = new CandleInferenceEngine(config);

engine.loadModel("model.safetensors");
float[] output = engine.predict(input);
```

### 10. llama.cpp 推理引擎 (llamacpp_integration.rs)

```rust
// Rust代码
let config = LlamaCppConfig::default();
let mut engine = LlamaCppEngine::new(config);

engine.load_model()?;
let generated = engine.generate("你好", 50)?;
```

**Java对比：**
```java
LlamaCppConfig config = new LlamaCppConfig();
LlamaCppEngine engine = new LlamaCppEngine(config);

engine.loadModel();
String generated = engine.generate("你好", 50);
```

### 11. Ollama 本地模型运行 (ollama_integration.rs)

```rust
// Rust代码
let config = OllamaConfig::default();
let client = OllamaClient::new(config);

let models = client.list_models().await?;
let response = client.generate("llama2", "Hello").await?;
```

**Java对比：**
```java
OllamaConfig config = new OllamaConfig();
OllamaClient client = new OllamaClient(config);

List<String> models = client.listModels();
String response = client.generate("llama2", "Hello");
```

### 12. SGLang 结构化生成 (sglang_integration.rs)

```rust
// Rust代码
let config = SGLangConfig::default();
let runtime = SGLangRuntime::new(config);

let program = SGLangExamples::json_generation_example();
let output = runtime.execute(&program).await?;
```

**Java对比：**
```java
SGLangConfig config = new SGLangConfig();
SGLangRuntime runtime = new SGLangRuntime(config);

SGLangProgram program = SGLangExamples.jsonGenerationExample();
String output = runtime.execute(program);
```

## 🔑 Rust关键特性

### 1. 所有权系统 (Ownership)

```rust
// Rust: 所有权转移
let s1 = String::from("hello");
let s2 = s1;  // s1的所有权转移给s2，s1不再可用
// println!("{}", s1);  // 编译错误！

// Java: 引用复制
String s1 = "hello";
String s2 = s1;  // 两个引用指向同一对象
System.out.println(s1);  // 正常工作
```

### 2. 借用 (Borrowing)

```rust
// Rust: 不可变借用
let s1 = String::from("hello");
let len = calculate_length(&s1);  // 借用，不转移所有权
println!("{}", s1);  // s1仍然可用

// Rust: 可变借用
let mut s = String::from("hello");
change(&mut s);  // 可变借用

fn change(s: &mut String) {
    s.push_str(", world");
}
```

### 3. 模式匹配 (Pattern Matching)

```rust
// Rust: 强大的模式匹配
match result {
    Ok(value) => println!("Success: {}", value),
    Err(e) => println!("Error: {}", e),
}

// Java: 需要if-else或switch
if (result.isSuccess()) {
    System.out.println("Success: " + result.getValue());
} else {
    System.out.println("Error: " + result.getError());
}
```

### 4. 错误处理

```rust
// Rust: Result类型
fn divide(a: f64, b: f64) -> Result<f64, String> {
    if b == 0.0 {
        Err("Division by zero".to_string())
    } else {
        Ok(a / b)
    }
}

// 使用?操作符传播错误
let result = divide(10.0, 2.0)?;

// Java: 异常处理
public double divide(double a, double b) throws ArithmeticException {
    if (b == 0.0) {
        throw new ArithmeticException("Division by zero");
    }
    return a / b;
}

// 使用try-catch
try {
    double result = divide(10.0, 2.0);
} catch (ArithmeticException e) {
    System.err.println(e.getMessage());
}
```

## 🆕 新增框架特性

### Burn 深度学习框架
- ✅ 类型安全的张量操作
- ✅ 自动微分支持
- ✅ 多后端支持 (CPU, CUDA, WebGPU)
- ✅ 模块化神经网络构建
- ✅ 训练和推理一体化

### Candle ML 框架
- ✅ Hugging Face 生态集成
- ✅ 高性能推理引擎
- ✅ Safetensors 格式支持
- ✅ CUDA 和 Metal 加速
- ✅ 轻量级部署

### llama.cpp 推理引擎
- ✅ 极致的 CPU 性能优化
- ✅ 多种量化格式 (Q4_0, Q5_0, Q8_0 等)
- ✅ GGUF 模型格式
- ✅ GPU 加速 (CUDA, Metal, OpenCL)
- ✅ 低内存占用

### Ollama 本地模型
- ✅ 一键安装和运行
- ✅ 自动模型管理
- ✅ RESTful API 接口
- ✅ 流式输出支持
- ✅ 多模型支持 (LLaMA, Mistral, Qwen 等)

### SGLang 结构化生成
- ✅ JSON/XML/YAML 格式化输出
- ✅ 约束生成和验证
- ✅ 模板编程接口
- ✅ RadixAttention 优化
- ✅ 复杂生成逻辑支持

## 📖 学习路径

### 🎯 推荐学习路径（零基础）

1. **第一步**: 运行基础语法教程 ([`basics_tutorial.rs`](src/basics_tutorial.rs))
   - 修改 [`main.rs`](src/main.rs) 中的 `run_mode` 为 `"tutorial"`
   - 运行 `cargo run`
   - 系统学习15个Rust基础概念

2. **第二步**: 阅读 [`src/main.rs`](src/main.rs)，了解整体结构
   - 理解模块组织方式
   - 查看各模块的使用示例

3. **第三步**: 从 [`training.rs`](src/training.rs) 开始，学习AI/ML应用
   - 对比Java实现
   - 理解Rust在AI领域的优势

4. **第四步**: 依次学习其他模块
    - [`inference.rs`](src/inference.rs) - 模型推理
    - [`evaluation.rs`](src/evaluation.rs) - 模型评测
    - [`quantization.rs`](src/quantization.rs) - 模型量化
    - [`deployment.rs`](src/deployment.rs) - 模型部署
    - [`data_processing.rs`](src/data_processing.rs) - 数据处理
    - [`multimodal.rs`](src/multimodal.rs) - 多模态处理

5. **第五步**: 探索 AI/ML 框架集成
    - [`burn_integration.rs`](src/burn_integration.rs) - Burn 深度学习框架
    - [`candle_integration.rs`](src/candle_integration.rs) - Candle ML 框架
    - [`llamacpp_integration.rs`](src/llamacpp_integration.rs) - llama.cpp 推理引擎
    - [`ollama_integration.rs`](src/ollama_integration.rs) - Ollama 本地模型
    - [`sglang_integration.rs`](src/sglang_integration.rs) - SGLang 结构化生成

6. **第六步**: 运行测试，理解实际应用
   - `cargo test`
   - 查看测试代码，学习最佳实践

7. **第七步**: 修改代码，实践所学知识
   - 尝试添加新功能
   - 优化现有实现

### 🚀 快速上手路径（有Rust基础）

1. 直接运行 `cargo run` 查看完整演示
2. 阅读各模块代码，理解AI/ML应用
3. 运行 `cargo test` 查看测试用例
4. 修改代码进行实践

## 🛠️ 常用命令

```bash
# 编译项目
cargo build

# 运行项目
cargo run

# 运行测试
cargo test

# 运行特定模块的测试
cargo test training

# 生成文档
cargo doc --open

# 检查代码（不编译）
cargo check

# 格式化代码
cargo fmt

# 代码检查（linter）
cargo clippy
```

## 📚 推荐资源

- [Rust官方文档](https://doc.rust-lang.org/book/)
- [Rust by Example](https://doc.rust-lang.org/rust-by-example/)
- [Tokio异步运行时](https://tokio.rs/)
- [Serde序列化框架](https://serde.rs/)

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📄 许可证

MIT License

## 💬 联系方式

如有问题，欢迎提Issue讨论。

---

**祝你学习愉快！从Java到Rust，开启新的编程之旅！** 🚀