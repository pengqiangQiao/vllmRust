//! 模型量化模块
//! 
//! Java对比：在Java中，模型量化通常通过TensorFlow Lite或ONNX Runtime完成
//! 量化可以减少模型大小和推理延迟，是模型部署的重要技术

use anyhow::{Result, Context};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// 量化类型
/// 
/// Java对比：
/// ```java
/// public enum QuantizationType {
///     INT8,      // 8位整数量化
///     INT4,      // 4位整数量化
///     FLOAT16,   // 16位浮点量化
///     DYNAMIC    // 动态量化
/// }
/// ```
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum QuantizationType {
    /// 8位整数量化
    Int8,
    /// 4位整数量化
    Int4,
    /// 16位浮点量化
    Float16,
    /// 动态量化
    Dynamic,
}

/// 量化配置
/// 
/// Java对比：
/// ```java
/// public class QuantizationConfig {
///     private QuantizationType type;
///     private boolean perChannel;
///     private boolean symmetric;
///     
///     public QuantizationConfig(QuantizationType type) {
///         this.type = type;
///         this.perChannel = false;
///         this.symmetric = true;
///     }
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationConfig {
    /// 量化类型
    pub quant_type: QuantizationType,
    /// 是否按通道量化
    pub per_channel: bool,
    /// 是否对称量化
    pub symmetric: bool,
    /// 校准数据集大小
    pub calibration_size: usize,
}

impl Default for QuantizationConfig {
    fn default() -> Self {
        Self {
            quant_type: QuantizationType::Int8,
            per_channel: false,
            symmetric: true,
            calibration_size: 100,
        }
    }
}

/// 量化参数
/// 
/// Java对比：
/// ```java
/// public class QuantizationParams {
///     private double scale;      // 缩放因子
///     private int zeroPoint;     // 零点
///     private int min;           // 最小值
///     private int max;           // 最大值
///     
///     public int quantize(double value) {
///         return Math.round(value / scale) + zeroPoint;
///     }
///     
///     public double dequantize(int quantizedValue) {
///         return (quantizedValue - zeroPoint) * scale;
///     }
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationParams {
    /// 缩放因子
    pub scale: f64,
    /// 零点
    pub zero_point: i32,
    /// 量化范围最小值
    pub qmin: i32,
    /// 量化范围最大值
    pub qmax: i32,
}

impl QuantizationParams {
    /// 创建INT8量化参数
    /// 
    /// Java对比：
    /// ```java
    /// public static QuantizationParams forInt8(double min, double max) {
    ///     return new QuantizationParams(min, max, -128, 127);
    /// }
    /// ```
    pub fn for_int8(min: f64, max: f64) -> Self {
        let qmin = -128i32;
        let qmax = 127i32;
        
        let scale = (max - min) / (qmax - qmin) as f64;
        let zero_point = qmin - (min / scale).round() as i32;
        
        Self {
            scale,
            zero_point,
            qmin,
            qmax,
        }
    }

    /// 创建INT4量化参数
    pub fn for_int4(min: f64, max: f64) -> Self {
        let qmin = -8i32;
        let qmax = 7i32;
        
        let scale = (max - min) / (qmax - qmin) as f64;
        let zero_point = qmin - (min / scale).round() as i32;
        
        Self {
            scale,
            zero_point,
            qmin,
            qmax,
        }
    }

    /// 量化单个值
    /// 
    /// Java对比：
    /// ```java
    /// public int quantize(double value) {
    ///     int quantized = Math.round(value / scale) + zeroPoint;
    ///     return Math.max(qmin, Math.min(qmax, quantized));
    /// }
    /// ```
    pub fn quantize(&self, value: f64) -> i32 {
        let quantized = (value / self.scale).round() as i32 + self.zero_point;
        quantized.clamp(self.qmin, self.qmax)
    }

    /// 反量化单个值
    /// 
    /// Java对比：
    /// ```java
    /// public double dequantize(int quantizedValue) {
    ///     return (quantizedValue - zeroPoint) * scale;
    /// }
    /// ```
    pub fn dequantize(&self, quantized_value: i32) -> f64 {
        (quantized_value - self.zero_point) as f64 * self.scale
    }

    /// 量化数组
    /// 
    /// Java对比：
    /// ```java
    /// public int[] quantizeArray(double[] values) {
    ///     int[] quantized = new int[values.length];
    ///     for (int i = 0; i < values.length; i++) {
    ///         quantized[i] = quantize(values[i]);
    ///     }
    ///     return quantized;
    /// }
    /// ```
    pub fn quantize_array(&self, values: &[f64]) -> Vec<i32> {
        values.iter()
            .map(|&v| self.quantize(v))
            .collect()
    }

    /// 反量化数组
    pub fn dequantize_array(&self, quantized_values: &[i32]) -> Vec<f64> {
        quantized_values.iter()
            .map(|&v| self.dequantize(v))
            .collect()
    }
}

/// 量化器
/// 
/// Java对比：
/// ```java
/// public class Quantizer {
///     private QuantizationConfig config;
///     private Map<String, QuantizationParams> layerParams;
///     
///     public Quantizer(QuantizationConfig config) {
///         this.config = config;
///         this.layerParams = new HashMap<>();
///     }
///     
///     public Map<String, int[]> quantizeModel(Map<String, double[]> model) {
///         // 量化逻辑
///     }
/// }
/// ```
pub struct Quantizer {
    /// 量化配置
    config: QuantizationConfig,
    /// 每层的量化参数
    /// Java对比：类似于 Map<String, QuantizationParams>
    layer_params: HashMap<String, QuantizationParams>,
}

impl Quantizer {
    /// 创建新的量化器
    /// 
    /// Java对比：
    /// ```java
    /// public Quantizer(QuantizationConfig config) {
    ///     this.config = config;
    ///     this.layerParams = new HashMap<>();
    /// }
    /// ```
    pub fn new(config: QuantizationConfig) -> Self {
        Self {
            config,
            layer_params: HashMap::new(),
        }
    }

    /// 校准量化参数
    /// 
    /// Java对比：
    /// ```java
    /// public void calibrate(String layerName, double[] weights) {
    ///     // 计算最小值和最大值
    ///     double min = Arrays.stream(weights).min().orElse(0.0);
    ///     double max = Arrays.stream(weights).max().orElse(0.0);
    ///     
    ///     // 创建量化参数
    ///     QuantizationParams params = QuantizationParams.forInt8(min, max);
    ///     layerParams.put(layerName, params);
    /// }
    /// ```
    pub fn calibrate(&mut self, layer_name: &str, weights: &[f64]) -> Result<()> {
        if weights.is_empty() {
            anyhow::bail!("权重数组为空");
        }
        
        // 计算最小值和最大值
        let min = weights.iter()
            .copied()
            .min_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        
        let max = weights.iter()
            .copied()
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        
        // 根据量化类型创建参数
        let params = match self.config.quant_type {
            QuantizationType::Int8 => QuantizationParams::for_int8(min, max),
            QuantizationType::Int4 => QuantizationParams::for_int4(min, max),
            QuantizationType::Float16 => {
                // Float16不需要量化参数，这里简化处理
                QuantizationParams::for_int8(min, max)
            }
            QuantizationType::Dynamic => QuantizationParams::for_int8(min, max),
        };
        
        self.layer_params.insert(layer_name.to_string(), params);
        
        log::debug!("层 {} 校准完成: min={:.4}, max={:.4}, scale={:.6}", 
                   layer_name, min, max, params.scale);
        
        Ok(())
    }

    /// 量化单层权重
    /// 
    /// Java对比：
    /// ```java
    /// public int[] quantizeLayer(String layerName, double[] weights) {
    ///     QuantizationParams params = layerParams.get(layerName);
    ///     if (params == null) {
    ///         throw new IllegalStateException("Layer not calibrated");
    ///     }
    ///     
    ///     return params.quantizeArray(weights);
    /// }
    /// ```
    pub fn quantize_layer(&self, layer_name: &str, weights: &[f64]) -> Result<Vec<i32>> {
        let params = self.layer_params.get(layer_name)
            .context(format!("层 {} 未校准", layer_name))?;
        
        Ok(params.quantize_array(weights))
    }

    /// 反量化单层权重
    /// 
    /// Java对比：
    /// ```java
    /// public double[] dequantizeLayer(String layerName, int[] quantizedWeights) {
    ///     QuantizationParams params = layerParams.get(layerName);
    ///     if (params == null) {
    ///         throw new IllegalStateException("Layer not calibrated");
    ///     }
    ///     
    ///     return params.dequantizeArray(quantizedWeights);
    /// }
    /// ```
    pub fn dequantize_layer(&self, layer_name: &str, quantized_weights: &[i32]) -> Result<Vec<f64>> {
        let params = self.layer_params.get(layer_name)
            .context(format!("层 {} 未校准", layer_name))?;
        
        Ok(params.dequantize_array(quantized_weights))
    }

    /// 量化整个模型
    /// 
    /// Java对比：
    /// ```java
    /// public Map<String, int[]> quantizeModel(Map<String, double[]> model) {
    ///     Map<String, int[]> quantizedModel = new HashMap<>();
    ///     
    ///     for (Map.Entry<String, double[]> entry : model.entrySet()) {
    ///         String layerName = entry.getKey();
    ///         double[] weights = entry.getValue();
    ///         
    ///         // 校准
    ///         calibrate(layerName, weights);
    ///         
    ///         // 量化
    ///         int[] quantized = quantizeLayer(layerName, weights);
    ///         quantizedModel.put(layerName, quantized);
    ///     }
    ///     
    ///     return quantizedModel;
    /// }
    /// ```
    pub fn quantize_model(&mut self, model: &HashMap<String, Vec<f64>>) 
        -> Result<HashMap<String, Vec<i32>>> {
        
        log::info!("开始量化模型: {} 层", model.len());
        
        let mut quantized_model = HashMap::new();
        
        for (layer_name, weights) in model.iter() {
            // 校准
            self.calibrate(layer_name, weights)?;
            
            // 量化
            let quantized = self.quantize_layer(layer_name, weights)?;
            quantized_model.insert(layer_name.clone(), quantized);
            
            log::debug!("层 {} 量化完成: {} -> {} 元素", 
                       layer_name, weights.len(), quantized.len());
        }
        
        log::info!("模型量化完成");
        Ok(quantized_model)
    }

    /// 计算量化误差
    /// 
    /// Java对比：
    /// ```java
    /// public double calculateQuantizationError(double[] original, int[] quantized) {
    ///     double[] dequantized = dequantizeArray(quantized);
    ///     
    ///     double sumSquaredError = 0.0;
    ///     for (int i = 0; i < original.length; i++) {
    ///         double error = original[i] - dequantized[i];
    ///         sumSquaredError += error * error;
    ///     }
    ///     
    ///     return Math.sqrt(sumSquaredError / original.length);
    /// }
    /// ```
    pub fn calculate_quantization_error(&self, layer_name: &str, 
                                       original: &[f64], 
                                       quantized: &[i32]) -> Result<f64> {
        let dequantized = self.dequantize_layer(layer_name, quantized)?;
        
        if original.len() != dequantized.len() {
            anyhow::bail!("原始数据和反量化数据长度不匹配");
        }
        
        let sum_squared_error: f64 = original.iter()
            .zip(dequantized.iter())
            .map(|(&orig, &deq)| {
                let error = orig - deq;
                error * error
            })
            .sum();
        
        let rmse = (sum_squared_error / original.len() as f64).sqrt();
        Ok(rmse)
    }

    /// 计算模型压缩率
    /// 
    /// Java对比：
    /// ```java
    /// public double calculateCompressionRatio(Map<String, double[]> original,
    ///                                         Map<String, int[]> quantized) {
    ///     long originalSize = 0;
    ///     long quantizedSize = 0;
    ///     
    ///     for (double[] weights : original.values()) {
    ///         originalSize += weights.length * 8; // 8 bytes per double
    ///     }
    ///     
    ///     for (int[] weights : quantized.values()) {
    ///         quantizedSize += weights.length * 1; // 1 byte per int8
    ///     }
    ///     
    ///     return (double) originalSize / quantizedSize;
    /// }
    /// ```
    pub fn calculate_compression_ratio(&self, 
                                      original: &HashMap<String, Vec<f64>>,
                                      quantized: &HashMap<String, Vec<i32>>) -> f64 {
        let original_size: usize = original.values()
            .map(|v| v.len() * 8) // 8 bytes per f64
            .sum();
        
        let quantized_size: usize = match self.config.quant_type {
            QuantizationType::Int8 => quantized.values().map(|v| v.len()).sum(),
            QuantizationType::Int4 => quantized.values().map(|v| v.len() / 2).sum(),
            QuantizationType::Float16 => quantized.values().map(|v| v.len() * 2).sum(),
            QuantizationType::Dynamic => quantized.values().map(|v| v.len()).sum(),
        };
        
        if quantized_size == 0 {
            return 0.0;
        }
        
        original_size as f64 / quantized_size as f64
    }

    /// 保存量化参数
    /// 
    /// Java对比：
    /// ```java
    /// public void saveQuantizationParams(String path) throws IOException {
    ///     ObjectOutputStream oos = new ObjectOutputStream(
    ///         new FileOutputStream(path)
    ///     );
    ///     oos.writeObject(layerParams);
    ///     oos.close();
    /// }
    /// ```
    pub async fn save_params(&self, path: &str) -> Result<()> {
        let json = serde_json::to_string_pretty(&self.layer_params)
            .context("序列化量化参数失败")?;
        
        tokio::fs::write(path, json).await
            .context("写入量化参数文件失败")?;
        
        log::info!("量化参数已保存到: {}", path);
        Ok(())
    }

    /// 加载量化参数
    /// 
    /// Java对比：
    /// ```java
    /// public void loadQuantizationParams(String path) throws IOException {
    ///     ObjectInputStream ois = new ObjectInputStream(
    ///         new FileInputStream(path)
    ///     );
    ///     layerParams = (Map<String, QuantizationParams>) ois.readObject();
    ///     ois.close();
    /// }
    /// ```
    pub async fn load_params(&mut self, path: &str) -> Result<()> {
        let json = tokio::fs::read_to_string(path).await
            .context("读取量化参数文件失败")?;
        
        self.layer_params = serde_json::from_str(&json)
            .context("反序列化量化参数失败")?;
        
        log::info!("量化参数已从 {} 加载", path);
        Ok(())
    }

    /// 打印量化统计信息
    /// 
    /// Java对比：
    /// ```java
    /// public void printStatistics() {
    ///     System.out.println("=== Quantization Statistics ===");
    ///     System.out.println("Quantization Type: " + config.getType());
    ///     System.out.println("Number of Layers: " + layerParams.size());
    ///     
    ///     for (Map.Entry<String, QuantizationParams> entry : layerParams.entrySet()) {
    ///         System.out.println("Layer: " + entry.getKey());
    ///         System.out.println("  Scale: " + entry.getValue().getScale());
    ///         System.out.println("  Zero Point: " + entry.getValue().getZeroPoint());
    ///     }
    /// }
    /// ```
    pub fn print_statistics(&self) {
        println!("=== 量化统计信息 ===");
        println!("量化类型: {:?}", self.config.quant_type);
        println!("层数: {}", self.layer_params.len());
        println!("按通道量化: {}", self.config.per_channel);
        println!("对称量化: {}", self.config.symmetric);
        println!("\n各层参数:");
        
        for (layer_name, params) in &self.layer_params {
            println!("  层: {}", layer_name);
            println!("    缩放因子: {:.6}", params.scale);
            println!("    零点: {}", params.zero_point);
            println!("    范围: [{}, {}]", params.qmin, params.qmax);
        }
    }
}

/// 混合精度量化器 (用于大模型)
/// 
/// Java对比：
/// ```java
/// public class MixedPrecisionQuantizer {
///     private Map<String, QuantizationType> layerPrecision;
///     
///     public MixedPrecisionQuantizer() {
///         this.layerPrecision = new HashMap<>();
///     }
///     
///     public void setLayerPrecision(String layerName, QuantizationType type) {
///         layerPrecision.put(layerName, type);
///     }
/// }
/// ```
pub struct MixedPrecisionQuantizer {
    /// 每层的精度配置
    layer_precision: HashMap<String, QuantizationType>,
    /// 量化器集合
    quantizers: HashMap<QuantizationType, Quantizer>,
}

impl MixedPrecisionQuantizer {
    /// 创建混合精度量化器
    pub fn new() -> Self {
        let mut quantizers = HashMap::new();
        
        // 为每种量化类型创建量化器
        for quant_type in [QuantizationType::Int8, QuantizationType::Int4, 
                          QuantizationType::Float16, QuantizationType::Dynamic] {
            let config = QuantizationConfig {
                quant_type,
                ..Default::default()
            };
            quantizers.insert(quant_type, Quantizer::new(config));
        }
        
        Self {
            layer_precision: HashMap::new(),
            quantizers,
        }
    }

    /// 设置层的量化精度
    /// 
    /// Java对比：
    /// ```java
    /// public void setLayerPrecision(String layerName, QuantizationType type) {
    ///     layerPrecision.put(layerName, type);
    /// }
    /// ```
    pub fn set_layer_precision(&mut self, layer_name: &str, quant_type: QuantizationType) {
        self.layer_precision.insert(layer_name.to_string(), quant_type);
    }

    /// 自动分配精度 (敏感层使用高精度，其他层使用低精度)
    /// 
    /// Java对比：
    /// ```java
    /// public void autoAssignPrecision(Map<String, double[]> model) {
    ///     for (String layerName : model.keySet()) {
    ///         if (layerName.contains("attention") || layerName.contains("output")) {
    ///             setLayerPrecision(layerName, QuantizationType.INT8);
    ///         } else {
    ///             setLayerPrecision(layerName, QuantizationType.INT4);
    ///         }
    ///     }
    /// }
    /// ```
    pub fn auto_assign_precision(&mut self, model: &HashMap<String, Vec<f64>>) {
        for layer_name in model.keys() {
            let quant_type = if layer_name.contains("attention") || 
                              layer_name.contains("output") {
                QuantizationType::Int8  // 敏感层使用INT8
            } else {
                QuantizationType::Int4  // 其他层使用INT4
            };
            
            self.set_layer_precision(layer_name, quant_type);
        }
        
        log::info!("自动分配精度完成");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 测试量化参数
    /// 
    /// Java对比：
    /// ```java
    /// @Test
    /// public void testQuantizationParams() {
    ///     QuantizationParams params = QuantizationParams.forInt8(-1.0, 1.0);
    ///     
    ///     int quantized = params.quantize(0.5);
    ///     double dequantized = params.dequantize(quantized);
    ///     
    ///     assertEquals(0.5, dequantized, 0.01);
    /// }
    /// ```
    #[test]
    fn test_quantization_params() {
        let params = QuantizationParams::for_int8(-1.0, 1.0);
        
        let quantized = params.quantize(0.5);
        let dequantized = params.dequantize(quantized);
        
        assert!((dequantized - 0.5).abs() < 0.01);
    }

    /// 测试量化器
    #[test]
    fn test_quantizer() {
        let config = QuantizationConfig::default();
        let mut quantizer = Quantizer::new(config);
        
        let weights = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        quantizer.calibrate("test_layer", &weights).unwrap();
        
        let quantized = quantizer.quantize_layer("test_layer", &weights).unwrap();
        assert_eq!(quantized.len(), weights.len());
    }

    /// 测试量化误差
    #[test]
    fn test_quantization_error() {
        let config = QuantizationConfig::default();
        let mut quantizer = Quantizer::new(config);
        
        let weights = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        quantizer.calibrate("test_layer", &weights).unwrap();
        
        let quantized = quantizer.quantize_layer("test_layer", &weights).unwrap();
        let error = quantizer.calculate_quantization_error("test_layer", &weights, &quantized).unwrap();
        
        assert!(error < 0.1);
    }
}