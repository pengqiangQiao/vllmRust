//! 数据处理模块
//! 
//! Java对比：类似于使用Apache Commons、Guava或自定义数据处理工具类
//! 在Java中，你可能会创建DataProcessor、DataLoader等类来处理数据

use anyhow::{Result, Context};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// 数据集
/// 
/// Java对比：
/// ```java
/// public class Dataset {
///     private List<DataSample> samples;
///     private Map<String, Object> metadata;
///     
///     public Dataset() {
///         this.samples = new ArrayList<>();
///         this.metadata = new HashMap<>();
///     }
///     
///     public void addSample(DataSample sample) {
///         samples.add(sample);
///     }
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dataset {
    /// 数据样本
    pub samples: Vec<DataSample>,
    /// 元数据
    pub metadata: HashMap<String, String>,
}

/// 数据样本
/// 
/// Java对比：
/// ```java
/// public class DataSample {
///     private String id;
///     private double[] features;
///     private double label;
///     
///     public DataSample(String id, double[] features, double label) {
///         this.id = id;
///         this.features = features;
///         this.label = label;
///     }
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataSample {
    /// 样本ID
    pub id: String,
    /// 特征向量
    pub features: Vec<f64>,
    /// 标签
    pub label: f64,
    /// 文本数据 (可选)
    pub text: Option<String>,
}

impl Dataset {
    /// 创建新的数据集
    /// 
    /// Java对比：
    /// ```java
    /// public Dataset() {
    ///     this.samples = new ArrayList<>();
    ///     this.metadata = new HashMap<>();
    /// }
    /// ```
    pub fn new() -> Self {
        Self {
            samples: Vec::new(),
            metadata: HashMap::new(),
        }
    }

    /// 添加样本
    /// 
    /// Java对比：
    /// ```java
    /// public void addSample(DataSample sample) {
    ///     samples.add(sample);
    /// }
    /// ```
    pub fn add_sample(&mut self, sample: DataSample) {
        self.samples.push(sample);
    }

    /// 获取样本数量
    /// 
    /// Java对比：
    /// ```java
    /// public int size() {
    ///     return samples.size();
    /// }
    /// ```
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// 检查是否为空
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// 划分训练集和测试集
    /// 
    /// Java对比：
    /// ```java
    /// public Pair<Dataset, Dataset> split(double trainRatio) {
    ///     int trainSize = (int) (samples.size() * trainRatio);
    ///     
    ///     Dataset trainSet = new Dataset();
    ///     Dataset testSet = new Dataset();
    ///     
    ///     for (int i = 0; i < samples.size(); i++) {
    ///         if (i < trainSize) {
    ///             trainSet.addSample(samples.get(i));
    ///         } else {
    ///             testSet.addSample(samples.get(i));
    ///         }
    ///     }
    ///     
    ///     return Pair.of(trainSet, testSet);
    /// }
    /// ```
    pub fn split(&self, train_ratio: f64) -> (Dataset, Dataset) {
        let train_size = (self.samples.len() as f64 * train_ratio) as usize;
        
        let mut train_set = Dataset::new();
        let mut test_set = Dataset::new();
        
        for (i, sample) in self.samples.iter().enumerate() {
            if i < train_size {
                train_set.add_sample(sample.clone());
            } else {
                test_set.add_sample(sample.clone());
            }
        }
        
        (train_set, test_set)
    }

    /// 打乱数据集
    /// 
    /// Java对比：
    /// ```java
    /// public void shuffle() {
    ///     Collections.shuffle(samples);
    /// }
    /// ```
    pub fn shuffle(&mut self) {
        use rand::seq::SliceRandom;
        let mut rng = rand::thread_rng();
        self.samples.shuffle(&mut rng);
    }

    /// 批量迭代
    /// 
    /// Java对比：
    /// ```java
    /// public List<List<DataSample>> batches(int batchSize) {
    ///     List<List<DataSample>> batches = new ArrayList<>();
    ///     
    ///     for (int i = 0; i < samples.size(); i += batchSize) {
    ///         int end = Math.min(i + batchSize, samples.size());
    ///         batches.add(samples.subList(i, end));
    ///     }
    ///     
    ///     return batches;
    /// }
    /// ```
    pub fn batches(&self, batch_size: usize) -> Vec<Vec<DataSample>> {
        self.samples
            .chunks(batch_size)
            .map(|chunk| chunk.to_vec())
            .collect()
    }
}

/// 数据加载器
/// 
/// Java对比：
/// ```java
/// public class DataLoader {
///     private String dataPath;
///     
///     public DataLoader(String dataPath) {
///         this.dataPath = dataPath;
///     }
///     
///     public Dataset loadFromCSV() throws IOException {
///         // 从CSV加载数据
///     }
/// }
/// ```
pub struct DataLoader {
    /// 数据路径
    data_path: String,
}

impl DataLoader {
    /// 创建数据加载器
    /// 
    /// Java对比：
    /// ```java
    /// public DataLoader(String dataPath) {
    ///     this.dataPath = dataPath;
    /// }
    /// ```
    pub fn new(data_path: impl Into<String>) -> Self {
        Self {
            data_path: data_path.into(),
        }
    }

    /// 从JSON文件加载数据
    /// 
    /// Java对比：
    /// ```java
    /// public Dataset loadFromJSON() throws IOException {
    ///     ObjectMapper mapper = new ObjectMapper();
    ///     String json = Files.readString(Paths.get(dataPath));
    ///     return mapper.readValue(json, Dataset.class);
    /// }
    /// ```
    pub async fn load_from_json(&self) -> Result<Dataset> {
        let json = tokio::fs::read_to_string(&self.data_path).await
            .context("读取JSON文件失败")?;
        
        let dataset: Dataset = serde_json::from_str(&json)
            .context("解析JSON失败")?;
        
        log::info!("从 {} 加载了 {} 个样本", self.data_path, dataset.len());
        Ok(dataset)
    }

    /// 保存数据到JSON文件
    /// 
    /// Java对比：
    /// ```java
    /// public void saveToJSON(Dataset dataset) throws IOException {
    ///     ObjectMapper mapper = new ObjectMapper();
    ///     String json = mapper.writeValueAsString(dataset);
    ///     Files.writeString(Paths.get(dataPath), json);
    /// }
    /// ```
    pub async fn save_to_json(&self, dataset: &Dataset) -> Result<()> {
        let json = serde_json::to_string_pretty(dataset)
            .context("序列化数据集失败")?;
        
        tokio::fs::write(&self.data_path, json).await
            .context("写入JSON文件失败")?;
        
        log::info!("保存了 {} 个样本到 {}", dataset.len(), self.data_path);
        Ok(())
    }

    /// 从CSV文件加载数据 (简化版)
    /// 
    /// Java对比：
    /// ```java
    /// public Dataset loadFromCSV() throws IOException {
    ///     Dataset dataset = new Dataset();
    ///     
    ///     try (BufferedReader reader = new BufferedReader(new FileReader(dataPath))) {
    ///         String line;
    ///         boolean firstLine = true;
    ///         
    ///         while ((line = reader.readLine()) != null) {
    ///             if (firstLine) {
    ///                 firstLine = false;
    ///                 continue; // 跳过表头
    ///             }
    ///             
    ///             String[] parts = line.split(",");
    ///             String id = parts[0];
    ///             double[] features = parseFeatures(parts, 1, parts.length - 1);
    ///             double label = Double.parseDouble(parts[parts.length - 1]);
    ///             
    ///             dataset.addSample(new DataSample(id, features, label));
    ///         }
    ///     }
    ///     
    ///     return dataset;
    /// }
    /// ```
    pub async fn load_from_csv(&self) -> Result<Dataset> {
        let content = tokio::fs::read_to_string(&self.data_path).await
            .context("读取CSV文件失败")?;
        
        let mut dataset = Dataset::new();
        let mut lines = content.lines();
        
        // 跳过表头
        lines.next();
        
        for (idx, line) in lines.enumerate() {
            let parts: Vec<&str> = line.split(',').collect();
            
            if parts.len() < 2 {
                continue;
            }
            
            let id = format!("sample_{}", idx);
            let features: Vec<f64> = parts[..parts.len() - 1]
                .iter()
                .filter_map(|s| s.parse().ok())
                .collect();
            
            let label = parts.last()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            
            dataset.add_sample(DataSample {
                id,
                features,
                label,
                text: None,
            });
        }
        
        log::info!("从CSV加载了 {} 个样本", dataset.len());
        Ok(dataset)
    }
}

/// 数据预处理器
/// 
/// Java对比：
/// ```java
/// public class DataPreprocessor {
///     public Dataset normalize(Dataset dataset) {
///         // 归一化处理
///     }
///     
///     public Dataset standardize(Dataset dataset) {
///         // 标准化处理
///     }
/// }
/// ```
pub struct DataPreprocessor;

impl DataPreprocessor {
    /// 归一化 (Min-Max Scaling)
    /// 
    /// Java对比：
    /// ```java
    /// public Dataset normalize(Dataset dataset) {
    ///     // 找到最小值和最大值
    ///     double min = Double.MAX_VALUE;
    ///     double max = Double.MIN_VALUE;
    ///     
    ///     for (DataSample sample : dataset.getSamples()) {
    ///         for (double feature : sample.getFeatures()) {
    ///             min = Math.min(min, feature);
    ///             max = Math.max(max, feature);
    ///         }
    ///     }
    ///     
    ///     // 归一化
    ///     Dataset normalized = new Dataset();
    ///     for (DataSample sample : dataset.getSamples()) {
    ///         double[] normalizedFeatures = new double[sample.getFeatures().length];
    ///         for (int i = 0; i < sample.getFeatures().length; i++) {
    ///             normalizedFeatures[i] = (sample.getFeatures()[i] - min) / (max - min);
    ///         }
    ///         normalized.addSample(new DataSample(sample.getId(), normalizedFeatures, sample.getLabel()));
    ///     }
    ///     
    ///     return normalized;
    /// }
    /// ```
    pub fn normalize(dataset: &Dataset) -> Dataset {
        if dataset.is_empty() {
            return dataset.clone();
        }
        
        // 找到每个特征的最小值和最大值
        let feature_count = dataset.samples[0].features.len();
        let mut min_vals = vec![f64::MAX; feature_count];
        let mut max_vals = vec![f64::MIN; feature_count];
        
        for sample in &dataset.samples {
            for (i, &feature) in sample.features.iter().enumerate() {
                min_vals[i] = min_vals[i].min(feature);
                max_vals[i] = max_vals[i].max(feature);
            }
        }
        
        // 归一化
        let mut normalized = Dataset::new();
        normalized.metadata = dataset.metadata.clone();
        
        for sample in &dataset.samples {
            let normalized_features: Vec<f64> = sample.features.iter()
                .enumerate()
                .map(|(i, &feature)| {
                    let range = max_vals[i] - min_vals[i];
                    if range == 0.0 {
                        0.0
                    } else {
                        (feature - min_vals[i]) / range
                    }
                })
                .collect();
            
            normalized.add_sample(DataSample {
                id: sample.id.clone(),
                features: normalized_features,
                label: sample.label,
                text: sample.text.clone(),
            });
        }
        
        log::info!("数据归一化完成");
        normalized
    }

    /// 标准化 (Z-score Normalization)
    /// 
    /// Java对比：
    /// ```java
    /// public Dataset standardize(Dataset dataset) {
    ///     // 计算均值和标准差
    ///     double[] means = calculateMeans(dataset);
    ///     double[] stds = calculateStds(dataset, means);
    ///     
    ///     // 标准化
    ///     Dataset standardized = new Dataset();
    ///     for (DataSample sample : dataset.getSamples()) {
    ///         double[] standardizedFeatures = new double[sample.getFeatures().length];
    ///         for (int i = 0; i < sample.getFeatures().length; i++) {
    ///             standardizedFeatures[i] = (sample.getFeatures()[i] - means[i]) / stds[i];
    ///         }
    ///         standardized.addSample(new DataSample(sample.getId(), standardizedFeatures, sample.getLabel()));
    ///     }
    ///     
    ///     return standardized;
    /// }
    /// ```
    pub fn standardize(dataset: &Dataset) -> Dataset {
        if dataset.is_empty() {
            return dataset.clone();
        }
        
        let feature_count = dataset.samples[0].features.len();
        
        // 计算均值
        let mut means = vec![0.0; feature_count];
        for sample in &dataset.samples {
            for (i, &feature) in sample.features.iter().enumerate() {
                means[i] += feature;
            }
        }
        for mean in &mut means {
            *mean /= dataset.samples.len() as f64;
        }
        
        // 计算标准差
        let mut stds = vec![0.0; feature_count];
        for sample in &dataset.samples {
            for (i, &feature) in sample.features.iter().enumerate() {
                let diff = feature - means[i];
                stds[i] += diff * diff;
            }
        }
        for std in &mut stds {
            *std = (*std / dataset.samples.len() as f64).sqrt();
        }
        
        // 标准化
        let mut standardized = Dataset::new();
        standardized.metadata = dataset.metadata.clone();
        
        for sample in &dataset.samples {
            let standardized_features: Vec<f64> = sample.features.iter()
                .enumerate()
                .map(|(i, &feature)| {
                    if stds[i] == 0.0 {
                        0.0
                    } else {
                        (feature - means[i]) / stds[i]
                    }
                })
                .collect();
            
            standardized.add_sample(DataSample {
                id: sample.id.clone(),
                features: standardized_features,
                label: sample.label,
                text: sample.text.clone(),
            });
        }
        
        log::info!("数据标准化完成");
        standardized
    }

    /// 数据增强 (简单示例)
    /// 
    /// Java对比：
    /// ```java
    /// public Dataset augment(Dataset dataset, int factor) {
    ///     Dataset augmented = new Dataset();
    ///     Random random = new Random();
    ///     
    ///     for (DataSample sample : dataset.getSamples()) {
    ///         // 添加原始样本
    ///         augmented.addSample(sample);
    ///         
    ///         // 生成增强样本
    ///         for (int i = 0; i < factor; i++) {
    ///             double[] noisyFeatures = new double[sample.getFeatures().length];
    ///             for (int j = 0; j < sample.getFeatures().length; j++) {
    ///                 double noise = random.nextGaussian() * 0.1;
    ///                 noisyFeatures[j] = sample.getFeatures()[j] + noise;
    ///             }
    ///             augmented.addSample(new DataSample(
    ///                 sample.getId() + "_aug_" + i, 
    ///                 noisyFeatures, 
    ///                 sample.getLabel()
    ///             ));
    ///         }
    ///     }
    ///     
    ///     return augmented;
    /// }
    /// ```
    pub fn augment(dataset: &Dataset, factor: usize) -> Dataset {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        
        let mut augmented = Dataset::new();
        augmented.metadata = dataset.metadata.clone();
        
        for sample in &dataset.samples {
            // 添加原始样本
            augmented.add_sample(sample.clone());
            
            // 生成增强样本
            for i in 0..factor {
                let noisy_features: Vec<f64> = sample.features.iter()
                    .map(|&feature| {
                        let noise = rng.gen_range(-0.1..0.1);
                        feature + noise
                    })
                    .collect();
                
                augmented.add_sample(DataSample {
                    id: format!("{}_aug_{}", sample.id, i),
                    features: noisy_features,
                    label: sample.label,
                    text: sample.text.clone(),
                });
            }
        }
        
        log::info!("数据增强完成: {} -> {} 样本", dataset.len(), augmented.len());
        augmented
    }
}

/// Tokenizer (用于文本处理)
/// 
/// Java对比：
/// ```java
/// public class Tokenizer {
///     private Map<String, Integer> vocab;
///     private int maxLength;
///     
///     public Tokenizer(int maxLength) {
///         this.vocab = new HashMap<>();
///         this.maxLength = maxLength;
///     }
///     
///     public int[] tokenize(String text) {
///         String[] words = text.toLowerCase().split("\\s+");
///         int[] tokens = new int[Math.min(words.length, maxLength)];
///         
///         for (int i = 0; i < tokens.length; i++) {
///             tokens[i] = vocab.getOrDefault(words[i], 0); // 0 for unknown
///         }
///         
///         return tokens;
///     }
/// }
/// ```
pub struct Tokenizer {
    /// 词汇表
    vocab: HashMap<String, usize>,
    /// 最大长度
    max_length: usize,
}

impl Tokenizer {
    /// 创建Tokenizer
    pub fn new(max_length: usize) -> Self {
        Self {
            vocab: HashMap::new(),
            max_length,
        }
    }

    /// 构建词汇表
    /// 
    /// Java对比：
    /// ```java
    /// public void buildVocab(List<String> texts) {
    ///     int index = 1; // 0 reserved for unknown
    ///     
    ///     for (String text : texts) {
    ///         String[] words = text.toLowerCase().split("\\s+");
    ///         for (String word : words) {
    ///             if (!vocab.containsKey(word)) {
    ///                 vocab.put(word, index++);
    ///             }
    ///         }
    ///     }
    /// }
    /// ```
    pub fn build_vocab(&mut self, texts: &[String]) {
        let mut index = 1; // 0保留给未知词
        
        for text in texts {
            let words: Vec<&str> = text.to_lowercase().split_whitespace().collect();
            for word in words {
                if !self.vocab.contains_key(word) {
                    self.vocab.insert(word.to_string(), index);
                    index += 1;
                }
            }
        }
        
        log::info!("词汇表构建完成: {} 个词", self.vocab.len());
    }

    /// Tokenize文本
    /// 
    /// Java对比：
    /// ```java
    /// public int[] tokenize(String text) {
    ///     String[] words = text.toLowerCase().split("\\s+");
    ///     int[] tokens = new int[Math.min(words.length, maxLength)];
    ///     
    ///     for (int i = 0; i < tokens.length; i++) {
    ///         tokens[i] = vocab.getOrDefault(words[i], 0);
    ///     }
    ///     
    ///     return tokens;
    /// }
    /// ```
    pub fn tokenize(&self, text: &str) -> Vec<usize> {
        let words: Vec<&str> = text.to_lowercase().split_whitespace().collect();
        
        words.iter()
            .take(self.max_length)
            .map(|word| *self.vocab.get(*word).unwrap_or(&0))
            .collect()
    }

    /// 批量tokenize
    pub fn batch_tokenize(&self, texts: &[String]) -> Vec<Vec<usize>> {
        texts.iter()
            .map(|text| self.tokenize(text))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 测试数据集创建
    /// 
    /// Java对比：
    /// ```java
    /// @Test
    /// public void testDatasetCreation() {
    ///     Dataset dataset = new Dataset();
    ///     assertEquals(0, dataset.size());
    /// }
    /// ```
    #[test]
    fn test_dataset_creation() {
        let dataset = Dataset::new();
        assert_eq!(dataset.len(), 0);
        assert!(dataset.is_empty());
    }

    /// 测试数据集划分
    #[test]
    fn test_dataset_split() {
        let mut dataset = Dataset::new();
        
        for i in 0..100 {
            dataset.add_sample(DataSample {
                id: format!("sample_{}", i),
                features: vec![i as f64],
                label: (i % 2) as f64,
                text: None,
            });
        }
        
        let (train, test) = dataset.split(0.8);
        assert_eq!(train.len(), 80);
        assert_eq!(test.len(), 20);
    }

    /// 测试归一化
    #[test]
    fn test_normalization() {
        let mut dataset = Dataset::new();
        
        dataset.add_sample(DataSample {
            id: "1".to_string(),
            features: vec![0.0, 10.0],
            label: 0.0,
            text: None,
        });
        
        dataset.add_sample(DataSample {
            id: "2".to_string(),
            features: vec![5.0, 20.0],
            label: 1.0,
            text: None,
        });
        
        let normalized = DataPreprocessor::normalize(&dataset);
        
        // 检查归一化后的值在[0, 1]范围内
        for sample in &normalized.samples {
            for &feature in &sample.features {
                assert!(feature >= 0.0 && feature <= 1.0);
            }
        }
    }

    /// 测试Tokenizer
    #[test]
    fn test_tokenizer() {
        let mut tokenizer = Tokenizer::new(10);
        
        let texts = vec![
            "hello world".to_string(),
            "hello rust".to_string(),
        ];
        
        tokenizer.build_vocab(&texts);
        
        let tokens = tokenizer.tokenize("hello world");
        assert!(!tokens.is_empty());
    }
}