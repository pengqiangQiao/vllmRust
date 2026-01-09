
//! 多模态处理模块
//! 
//! Java对比：在Java中处理多模态数据通常需要使用多个库，如OpenCV (图像)、
//! Apache Tika (文档)、FFmpeg (音视频) 等
//! 这个模块展示了如何在Rust中处理文本、图像、音频等多模态数据

use anyhow::{Result, Context};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// 模态类型
/// 
/// Java对比：
/// ```java
/// public enum ModalityType {
///     TEXT,
///     IMAGE,
///     AUDIO,
///     VIDEO
/// }
/// ```
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum ModalityType {
    /// 文本
    Text,
    /// 图像
    Image,
    /// 音频
    Audio,
    /// 视频
    Video,
}

/// 多模态数据
/// 
/// Java对比：
/// ```java
/// public class MultimodalData {
///     private String id;
///     private Map<ModalityType, byte[]> data;
///     private Map<String, Object> metadata;
///     
///     public MultimodalData(String id) {
///         this.id = id;
///         this.data = new HashMap<>();
///         this.metadata = new HashMap<>();
///     }
///     
///     public void addModality(ModalityType type, byte[] content) {
///         data.put(type, content);
///     }
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultimodalData {
    /// 数据ID
    pub id: String,
    /// 各模态的数据
    pub data: HashMap<ModalityType, Vec<u8>>,
    /// 元数据
    pub metadata: HashMap<String, String>,
}

impl MultimodalData {
    /// 创建新的多模态数据
    /// 
    /// Java对比：
    /// ```java
    /// public MultimodalData(String id) {
    ///     this.id = id;
    ///     this.data = new HashMap<>();
    ///     this.metadata = new HashMap<>();
    /// }
    /// ```
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            data: HashMap::new(),
            metadata: HashMap::new(),
        }
    }

    /// 添加模态数据
    /// 
    /// Java对比：
    /// ```java
    /// public void addModality(ModalityType type, byte[] content) {
    ///     data.put(type, content);
    /// }
    /// ```
    pub fn add_modality(&mut self, modality_type: ModalityType, content: Vec<u8>) {
        self.data.insert(modality_type, content);
    }

    /// 获取模态数据
    /// 
    /// Java对比：
    /// ```java
    /// public byte[] getModality(ModalityType type) {
    ///     return data.get(type);
    /// }
    /// ```
    pub fn get_modality(&self, modality_type: ModalityType) -> Option<&Vec<u8>> {
        self.data.get(&modality_type)
    }

    /// 检查是否包含某个模态
    pub fn has_modality(&self, modality_type: ModalityType) -> bool {
        self.data.contains_key(&modality_type)
    }

    /// 获取所有模态类型
    pub fn modality_types(&self) -> Vec<ModalityType> {
        self.data.keys().copied().collect()
    }
}

/// 文本特征提取器
/// 
/// Java对比：
/// ```java
/// public class TextFeatureExtractor {
///     private Tokenizer tokenizer;
///     private EmbeddingModel embeddingModel;
///     
///     public double[] extractFeatures(String text) {
///         int[] tokens = tokenizer.tokenize(text);
///         return embeddingModel.embed(tokens);
///     }
/// }
/// ```
pub struct TextFeatureExtractor {
    /// 嵌入维度
    embedding_dim: usize,
}

impl TextFeatureExtractor {
    /// 创建文本特征提取器
    pub fn new(embedding_dim: usize) -> Self {
        Self { embedding_dim }
    }

    /// 提取文本特征
    /// 
    /// Java对比：
    /// ```java
    /// public double[] extractFeatures(String text) {
    ///     // Tokenization
    ///     String[] tokens = text.toLowerCase().split("\\s+");
    ///     
    ///     // 简单的词袋模型或使用预训练的embedding
    ///     double[] features = new double[embeddingDim];
    ///     
    ///     // 这里简化处理，实际应该使用真实的embedding
    ///     for (int i = 0; i < Math.min(tokens.length, embeddingDim); i++) {
    ///         features[i] = tokens[i].hashCode() % 100 / 100.0;
    ///     }
    ///     
    ///     return features;
    /// }
    /// ```
    pub fn extract_features(&self, text: &str) -> Vec<f64> {
        let tokens: Vec<&str> = text.to_lowercase().split_whitespace().collect();
        
        // 简化的特征提取 (实际应该使用真实的embedding模型)
        let mut features = vec![0.0; self.embedding_dim];
        
        for (i, token) in tokens.iter().take(self.embedding_dim).enumerate() {
            // 简单的哈希特征
            let hash = token.bytes().fold(0u32, |acc, b| acc.wrapping_add(b as u32));
            features[i] = (hash % 100) as f64 / 100.0;
        }
        
        features
    }

    /// 批量提取特征
    pub fn batch_extract(&self, texts: &[String]) -> Vec<Vec<f64>> {
        texts.iter()
            .map(|text| self.extract_features(text))
            .collect()
    }
}

/// 图像特征提取器
/// 
/// Java对比：
/// ```java
/// public class ImageFeatureExtractor {
///     private CNNModel model;
///     
///     public ImageFeatureExtractor() {
///         // 加载预训练的CNN模型 (如ResNet, VGG等)
///         this.model = CNNModel.loadPretrained("resnet50");
///     }
///     
///     public double[] extractFeatures(BufferedImage image) {
///         // 预处理图像
///         double[][][] preprocessed = preprocessImage(image);
///         
///         // 通过CNN提取特征
///         return model.forward(preprocessed);
///     }
/// }
/// ```
pub struct ImageFeatureExtractor {
    /// 特征维度
    feature_dim: usize,
}

impl ImageFeatureExtractor {
    /// 创建图像特征提取器
    pub fn new(feature_dim: usize) -> Self {
        Self { feature_dim }
    }

    /// 提取图像特征
    /// 
    /// Java对比：
    /// ```java
    /// public double[] extractFeatures(byte[] imageData) {
    ///     try {
    ///         BufferedImage image = ImageIO.read(new ByteArrayInputStream(imageData));
    ///         
    ///         // 调整大小
    ///         BufferedImage resized = resize(image, 224, 224);
    ///         
    ///         // 归一化
    ///         double[][][] normalized = normalize(resized);
    ///         
    ///         // 通过CNN提取特征
    ///         return cnnModel.forward(normalized);
    ///     } catch (IOException e) {
    ///         throw new RuntimeException("Failed to process image", e);
    ///     }
    /// }
    /// ```
    pub fn extract_features(&self, image_data: &[u8]) -> Result<Vec<f64>> {
        // 简化的图像特征提取 (实际应该使用CNN模型)
        // 这里模拟从图像数据中提取特征
        
        let mut features = vec![0.0; self.feature_dim];
        
        // 简单的统计特征
        for (i, chunk) in image_data.chunks(image_data.len() / self.feature_dim + 1)
            .take(self.feature_dim)
            .enumerate() 
        {
            let avg: f64 = chunk.iter().map(|&b| b as f64).sum::<f64>() / chunk.len() as f64;
            features[i] = avg / 255.0; // 归一化到[0, 1]
        }
        
        Ok(features)
    }

    /// 批量提取特征
    pub fn batch_extract(&self, images: &[Vec<u8>]) -> Result<Vec<Vec<f64>>> {
        images.iter()
            .map(|img| self.extract_features(img))
            .collect()
    }
}

/// 音频特征提取器
/// 
/// Java对比：
/// ```java
/// public class AudioFeatureExtractor {
///     public double[] extractMFCC(byte[] audioData) {
///         // 使用音频处理库提取MFCC特征
///         AudioInputStream audioStream = AudioSystem.getAudioInputStream(
///             new ByteArrayInputStream(audioData)
///         );
///         
///         // 提取MFCC (梅尔频率倒谱系数)
///         return mfccExtractor.extract(audioStream);
///     }
/// }
/// ```
pub struct AudioFeatureExtractor {
    /// 特征维度
    feature_dim: usize,
}

impl AudioFeatureExtractor {
    /// 创建音频特征提取器
    pub fn new(feature_dim: usize) -> Self {
        Self { feature_dim }
    }

    /// 提取音频特征 (MFCC等)
    /// 
    /// Java对比：
    /// ```java
    /// public double[] extractFeatures(byte[] audioData) {
    ///     // 解码音频
    ///     short[] samples = decodeAudio(audioData);
    ///     
    ///     // 提取MFCC特征
    ///     double[][] mfcc = extractMFCC(samples);
    ///     
    ///     // 聚合时间维度
    ///     return aggregateTemporalFeatures(mfcc);
    /// }
    /// ```
    pub fn extract_features(&self, audio_data: &[u8]) -> Result<Vec<f64>> {
        // 简化的音频特征提取 (实际应该使用MFCC、梅尔频谱等)
        
        let mut features = vec![0.0; self.feature_dim];
        
        // 简单的统计特征
        for (i, chunk) in audio_data.chunks(audio_data.len() / self.feature_dim + 1)
            .take(self.feature_dim)
            .enumerate()
        {
            let avg: f64 = chunk.iter().map(|&b| b as f64).sum::<f64>() / chunk.len() as f64;
            features[i] = avg / 255.0;
        }
        
        Ok(features)
    }
}

/// 多模态融合器
/// 
/// Java对比：
/// ```java
/// public class MultimodalFusion {
///     public enum FusionStrategy {
///         EARLY,      // 早期融合：特征级融合
///         LATE,       // 晚期融合：决策级融合
///         HYBRID      // 混合融合
///     }
///     
///     private FusionStrategy strategy;
///     
///     public double[] fuse(Map<ModalityType, double[]> features) {
///         switch (strategy) {
///             case EARLY:
///                 return earlyFusion(features);
///             case LATE:
///                 return lateFusion(features);
///             case HYBRID:
///                 return hybridFusion(features);
///             default:
///                 throw new IllegalArgumentException("Unknown strategy");
///         }
///     }
/// }
/// ```
pub struct MultimodalFusion {
    /// 融合策略
    strategy: FusionStrategy,
}

/// 融合策略
/// 
/// Java对比：
/// ```java
/// public enum FusionStrategy {
///     EARLY,   // 早期融合
///     LATE,    // 晚期融合
///     HYBRID   // 混合融合
/// }
/// ```
#[derive(Debug, Clone, Copy)]
pub enum FusionStrategy {
    /// 早期融合 (特征级)
    Early,
    /// 晚期融合 (决策级)
    Late,
    /// 混合融合
    Hybrid,
}

impl MultimodalFusion {
    /// 创建多模态融合器
    pub fn new(strategy: FusionStrategy) -> Self {
        Self { strategy }
    }

    /// 融合多模态特征
    /// 
    /// Java对比：
    /// ```java
    /// public double[] fuse(Map<ModalityType, double[]> features) {
    ///     switch (strategy) {
    ///         case EARLY:
    ///             return earlyFusion(features);
    ///         case LATE:
    ///             return lateFusion(features);
    ///         case HYBRID:
    ///             return hybridFusion(features);
    ///     }
    /// }
    /// ```
    pub fn fuse(&self, features: &HashMap<ModalityType, Vec<f64>>) -> Vec<f64> {
        match self.strategy {
            FusionStrategy::Early => self.early_fusion(features),
            FusionStrategy::Late => self.late_fusion(features),
            FusionStrategy::Hybrid => self.hybrid_fusion(features),
        }
    }

    /// 早期融合 (拼接所有特征)
    /// 
    /// Java对比：
    /// ```java
    /// private double[] earlyFusion(Map<ModalityType, double[]> features) {
    ///     // 计算总长度
    ///     int totalLength = features.values().stream()
    ///         .mapToInt(arr -> arr.length)
    ///         .sum();
    ///     
    ///     // 拼接特征
    ///     double[] fused = new double[totalLength];
    ///     int offset = 0;
    ///     
    ///     for (double[] feature : features.values()) {
    ///         System.arraycopy(feature, 0, fused, offset, feature.length);
    ///         offset += feature.length;
    ///     }
    ///     
    ///     return fused;
    /// }
    /// ```
    fn early_fusion(&self, features: &HashMap<ModalityType, Vec<f64>>) -> Vec<f64> {
        // 拼接所有特征向量
        let mut fused = Vec::new();
        
        for feature in features.values() {
            fused.extend_from_slice(feature);
        }
        
        fused
    }

    /// 晚期融合 (加权平均)
    /// 
    /// Java对比：
    /// ```java
    /// private double[] lateFusion(Map<ModalityType, double[]> features) {
    ///     // 假设所有特征维度相同
    ///     int dim = features.values().iterator().next().length;
    ///     double[] fused = new double[dim];
    ///     
    ///     // 加权平均
    ///     double weight = 1.0 / features.size();
    ///     for (double[] feature : features.values()) {
    ///         for (int i = 0; i < dim; i++) {
    ///             fused[i] += feature[i] * weight;
    ///         }
    ///     }
    ///     
    ///     return fused;
    /// }
    /// ```
    fn late_fusion(&self, features: &HashMap<ModalityType, Vec<f64>>) -> Vec<f64> {
        if features.is_empty() {
            return Vec::new();
        }
        
        // 假设所有特征维度相同，取第一个的维度
        let dim = features.values().next().unwrap().len();
        let mut fused = vec![0.0; dim];
        
        // 加权平均
        let weight = 1.0 / features.len() as f64;
        
        for feature in features.values() {
            for (i, &val) in feature.iter().take(dim).enumerate() {
                fused[i] += val * weight;
            }
        }
        
        fused
    }

    /// 混合融合 (结合早期和晚期)
    fn hybrid_fusion(&self, features: &HashMap<ModalityType, Vec<f64>>) -> Vec<f64> {
        // 简化实现：先做早期融合，再做降维
        let early = self.early_fusion(features);
        
        // 这里简化处理，实际应该使用注意力机制或其他高级融合方法
        early
    }
}

/// 多模态处理器
///
/// Java对比：
/// ```java
/// public class MultimodalProcessor {
///     private TextFeatureExtractor textExtractor;
///     private ImageFeatureExtractor imageExtractor;
///     private AudioFeatureExtractor audioExtractor;
///     private MultimodalFusion fusion;
///
///     public double[] process(MultimodalData data) {
///         Map<ModalityType, double[]> features = new HashMap<>();
///
///         if (data.hasModality(ModalityType.TEXT)) {
///             features.put(ModalityType.TEXT,
///                 textExtractor.extractFeatures(data.getText()));
///         }
///
///         if (data.hasModality(ModalityType.IMAGE)) {
///             features.put(ModalityType.IMAGE,
///                 imageExtractor.extractFeatures(data.getImage()));
///         }
///
///         return fusion.fuse(features);
///     }
/// }
/// ```
pub struct MultimodalProcessor {
    /// 文本特征提取器
    text_extractor: TextFeatureExtractor,
    /// 图像特征提取器
    image_extractor: ImageFeatureExtractor,
    /// 音频特征提取器
    audio_extractor: AudioFeatureExtractor,
    /// 多模态融合器
    fusion: MultimodalFusion,
}

impl MultimodalProcessor {
    /// 创建多模态处理器
    pub fn new(fusion_strategy: FusionStrategy) -> Self {
        Self {
            text_extractor: TextFeatureExtractor::new(512),
            image_extractor: ImageFeatureExtractor::new(2048),
            audio_extractor: AudioFeatureExtractor::new(128),
            fusion: MultimodalFusion::new(fusion_strategy),
        }
    }

    /// 处理多模态数据
    pub fn process(&self, data: &MultimodalData) -> Result<Vec<f64>> {
        let mut features = HashMap::new();
        
        // 提取文本特征
        if data.has_modality(ModalityType::Text) {
            if let Some(text_data) = data.get_modality(ModalityType::Text) {
                let text = String::from_utf8_lossy(text_data);
                let text_features = self.text_extractor.extract_features(&text);
                features.insert(ModalityType::Text, text_features);
            }
        }
        
        // 提取图像特征
        if data.has_modality(ModalityType::Image) {
            if let Some(image_data) = data.get_modality(ModalityType::Image) {
                let image_features = self.image_extractor.extract_features(image_data)?;
                features.insert(ModalityType::Image, image_features);
            }
        }
        
        // 提取音频特征
        if data.has_modality(ModalityType::Audio) {
            if let Some(audio_data) = data.get_modality(ModalityType::Audio) {
                let audio_features = self.audio_extractor.extract_features(audio_data)?;
                features.insert(ModalityType::Audio, audio_features);
            }
        }
        
        // 融合特征
        let fused = self.fusion.fuse(&features);
        
        log::info!("多模态处理完成: {} 个模态 -> {} 维特征",
                   features.len(), fused.len());
        
        Ok(fused)
    }

    /// 批量处理
    pub fn batch_process(&self, data_list: &[MultimodalData]) -> Result<Vec<Vec<f64>>> {
        data_list.iter()
            .map(|data| self.process(data))
            .collect()
    }
}

/// 跨模态检索器
pub struct CrossModalRetrieval {
    /// 多模态处理器
    processor: MultimodalProcessor,
    /// 数据库
    database: Vec<(MultimodalData, Vec<f64>)>,
}

impl CrossModalRetrieval {
    /// 创建跨模态检索器
    pub fn new(fusion_strategy: FusionStrategy) -> Self {
        Self {
            processor: MultimodalProcessor::new(fusion_strategy),
            database: Vec::new(),
        }
    }

    /// 添加数据到数据库
    pub fn add_to_database(&mut self, data: MultimodalData) -> Result<()> {
        let features = self.processor.process(&data)?;
        self.database.push((data, features));
        Ok(())
    }

    /// 搜索相似项
    pub fn search(&self, query: &MultimodalData, top_k: usize) -> Result<Vec<String>> {
        let query_features = self.processor.process(query)?;
        
        // 计算相似度
        let mut similarities: Vec<(String, f64)> = self.database.iter()
            .map(|(data, features)| {
                let similarity = Self::cosine_similarity(&query_features, features);
                (data.id.clone(), similarity)
            })
            .collect();
        
        // 按相似度降序排序
        similarities.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        
        // 返回Top-K结果
        Ok(similarities.iter()
            .take(top_k)
            .map(|(id, _)| id.clone())
            .collect())
    }

    /// 计算余弦相似度
    fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
        let dot_product: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let norm_b: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        
        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }
        
        dot_product / (norm_a * norm_b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multimodal_data_creation() {
        let mut data = MultimodalData::new("test_1");
        data.add_modality(ModalityType::Text, b"hello".to_vec());
        
        assert!(data.has_modality(ModalityType::Text));
        assert!(!data.has_modality(ModalityType::Image));
    }

    #[test]
    fn test_text_feature_extraction() {
        let extractor = TextFeatureExtractor::new(128);
        let features = extractor.extract_features("hello world");
        
        assert_eq!(features.len(), 128);
    }

    #[test]
    fn test_early_fusion() {
        let fusion = MultimodalFusion::new(FusionStrategy::Early);
        
        let mut features = HashMap::new();
        features.insert(ModalityType::Text, vec![0.1, 0.2, 0.3]);
        features.insert(ModalityType::Image, vec![0.4, 0.5]);
        
        let fused = fusion.fuse(&features);
        assert_eq!(fused.len(), 5);
    }

    #[test]
    fn test_late_fusion() {
        let fusion = MultimodalFusion::new(FusionStrategy::Late);
        
        let mut features = HashMap::new();
        features.insert(ModalityType::Text, vec![0.2, 0.4]);
        features.insert(ModalityType::Image, vec![0.6, 0.8]);
        
        let fused = fusion.fuse(&features);
        assert_eq!(fused.len(), 2);
        
        assert!((fused[0] - 0.4).abs() < 0.01);
        assert!((fused[1] - 0.6).abs() < 0.01);
    }

    #[test]
    fn test_multimodal_processor() {
        let processor = MultimodalProcessor::new(FusionStrategy::Early);
        
        let mut data = MultimodalData::new("test");
        data.add_modality(ModalityType::Text, b"hello world".to_vec());
        
        let result = processor.process(&data);
        assert!(result.is_ok());
    }
}