//! 模型评测模块
//! 
//! Java对比：类似于使用JUnit进行单元测试，或创建专门的ModelEvaluator类
//! 在Java中，你可能会创建一个EvaluationService来计算各种指标

use anyhow::{Result, Context};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// 评测指标
/// 
/// Java对比：
/// ```java
/// public class EvaluationMetrics {
///     private double accuracy;
///     private double precision;
///     private double recall;
///     private double f1Score;
///     
///     // getters and setters
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationMetrics {
    /// 准确率
    pub accuracy: f64,
    /// 精确率
    pub precision: f64,
    /// 召回率
    pub recall: f64,
    /// F1分数
    pub f1_score: f64,
    /// 困惑度 (用于语言模型)
    pub perplexity: Option<f64>,
    /// BLEU分数 (用于机器翻译)
    pub bleu_score: Option<f64>,
    /// ROUGE分数 (用于文本摘要)
    pub rouge_score: Option<HashMap<String, f64>>,
}

/// 混淆矩阵
/// 
/// Java对比：
/// ```java
/// public class ConfusionMatrix {
///     private int truePositive;
///     private int trueNegative;
///     private int falsePositive;
///     private int falseNegative;
///     
///     public double getAccuracy() {
///         return (double)(truePositive + trueNegative) / 
///                (truePositive + trueNegative + falsePositive + falseNegative);
///     }
/// }
/// ```
#[derive(Debug, Clone, Default)]
pub struct ConfusionMatrix {
    /// 真阳性
    pub true_positive: usize,
    /// 真阴性
    pub true_negative: usize,
    /// 假阳性
    pub false_positive: usize,
    /// 假阴性
    pub false_negative: usize,
}

impl ConfusionMatrix {
    /// 创建新的混淆矩阵
    pub fn new() -> Self {
        Self::default()
    }

    /// 更新混淆矩阵
    /// 
    /// Java对比：
    /// ```java
    /// public void update(boolean predicted, boolean actual) {
    ///     if (predicted && actual) {
    ///         truePositive++;
    ///     } else if (!predicted && !actual) {
    ///         trueNegative++;
    ///     } else if (predicted && !actual) {
    ///         falsePositive++;
    ///     } else {
    ///         falseNegative++;
    ///     }
    /// }
    /// ```
    pub fn update(&mut self, predicted: bool, actual: bool) {
        match (predicted, actual) {
            (true, true) => self.true_positive += 1,
            (false, false) => self.true_negative += 1,
            (true, false) => self.false_positive += 1,
            (false, true) => self.false_negative += 1,
        }
    }

    /// 计算准确率
    /// 
    /// Java对比：
    /// ```java
    /// public double calculateAccuracy() {
    ///     int total = truePositive + trueNegative + falsePositive + falseNegative;
    ///     if (total == 0) return 0.0;
    ///     return (double)(truePositive + trueNegative) / total;
    /// }
    /// ```
    pub fn accuracy(&self) -> f64 {
        let total = self.true_positive + self.true_negative + 
                    self.false_positive + self.false_negative;
        if total == 0 {
            return 0.0;
        }
        (self.true_positive + self.true_negative) as f64 / total as f64
    }

    /// 计算精确率
    pub fn precision(&self) -> f64 {
        let denominator = self.true_positive + self.false_positive;
        if denominator == 0 {
            return 0.0;
        }
        self.true_positive as f64 / denominator as f64
    }

    /// 计算召回率
    pub fn recall(&self) -> f64 {
        let denominator = self.true_positive + self.false_negative;
        if denominator == 0 {
            return 0.0;
        }
        self.true_positive as f64 / denominator as f64
    }

    /// 计算F1分数
    /// 
    /// Java对比：
    /// ```java
    /// public double calculateF1Score() {
    ///     double precision = calculatePrecision();
    ///     double recall = calculateRecall();
    ///     
    ///     if (precision + recall == 0) return 0.0;
    ///     
    ///     return 2 * (precision * recall) / (precision + recall);
    /// }
    /// ```
    pub fn f1_score(&self) -> f64 {
        let precision = self.precision();
        let recall = self.recall();
        
        if precision + recall == 0.0 {
            return 0.0;
        }
        
        2.0 * (precision * recall) / (precision + recall)
    }
}

/// 评测器
/// 
/// Java对比：
/// ```java
/// public class Evaluator {
///     private Model model;
///     private Dataset testDataset;
///     
///     public Evaluator(Model model, Dataset testDataset) {
///         this.model = model;
///         this.testDataset = testDataset;
///     }
///     
///     public EvaluationMetrics evaluate() {
///         // 评测逻辑
///     }
/// }
/// ```
pub struct Evaluator {
    /// 混淆矩阵
    confusion_matrix: ConfusionMatrix,
    /// 预测结果
    predictions: Vec<f64>,
    /// 真实标签
    ground_truth: Vec<f64>,
}

impl Evaluator {
    /// 创建新的评测器
    /// 
    /// Java对比：
    /// ```java
    /// public Evaluator() {
    ///     this.confusionMatrix = new ConfusionMatrix();
    ///     this.predictions = new ArrayList<>();
    ///     this.groundTruth = new ArrayList<>();
    /// }
    /// ```
    pub fn new() -> Self {
        Self {
            confusion_matrix: ConfusionMatrix::new(),
            predictions: Vec::new(),
            ground_truth: Vec::new(),
        }
    }

    /// 添加预测结果
    /// 
    /// Java对比：
    /// ```java
    /// public void addPrediction(double predicted, double actual) {
    ///     predictions.add(predicted);
    ///     groundTruth.add(actual);
    ///     
    ///     // 更新混淆矩阵 (对于二分类)
    ///     boolean predBool = predicted > 0.5;
    ///     boolean actualBool = actual > 0.5;
    ///     confusionMatrix.update(predBool, actualBool);
    /// }
    /// ```
    pub fn add_prediction(&mut self, predicted: f64, actual: f64) {
        self.predictions.push(predicted);
        self.ground_truth.push(actual);
        
        // 对于二分类任务，更新混淆矩阵
        let pred_bool = predicted > 0.5;
        let actual_bool = actual > 0.5;
        self.confusion_matrix.update(pred_bool, actual_bool);
    }

    /// 批量添加预测结果
    /// 
    /// Java对比：
    /// ```java
    /// public void addPredictions(List<Double> predictions, List<Double> groundTruth) {
    ///     if (predictions.size() != groundTruth.size()) {
    ///         throw new IllegalArgumentException("Size mismatch");
    ///     }
    ///     
    ///     for (int i = 0; i < predictions.size(); i++) {
    ///         addPrediction(predictions.get(i), groundTruth.get(i));
    ///     }
    /// }
    /// ```
    pub fn add_batch(&mut self, predictions: Vec<f64>, ground_truth: Vec<f64>) -> Result<()> {
        if predictions.len() != ground_truth.len() {
            anyhow::bail!("预测结果和真实标签数量不匹配");
        }
        
        for (pred, actual) in predictions.iter().zip(ground_truth.iter()) {
            self.add_prediction(*pred, *actual);
        }
        
        Ok(())
    }

    /// 计算均方误差 (MSE)
    /// 
    /// Java对比：
    /// ```java
    /// public double calculateMSE() {
    ///     if (predictions.isEmpty()) return 0.0;
    ///     
    ///     double sum = 0.0;
    ///     for (int i = 0; i < predictions.size(); i++) {
    ///         double diff = predictions.get(i) - groundTruth.get(i);
    ///         sum += diff * diff;
    ///     }
    ///     
    ///     return sum / predictions.size();
    /// }
    /// ```
    pub fn calculate_mse(&self) -> f64 {
        if self.predictions.is_empty() {
            return 0.0;
        }
        
        let sum: f64 = self.predictions.iter()
            .zip(self.ground_truth.iter())
            .map(|(pred, actual)| {
                let diff = pred - actual;
                diff * diff
            })
            .sum();
        
        sum / self.predictions.len() as f64
    }

    /// 计算均方根误差 (RMSE)
    pub fn calculate_rmse(&self) -> f64 {
        self.calculate_mse().sqrt()
    }

    /// 计算平均绝对误差 (MAE)
    /// 
    /// Java对比：
    /// ```java
    /// public double calculateMAE() {
    ///     if (predictions.isEmpty()) return 0.0;
    ///     
    ///     double sum = 0.0;
    ///     for (int i = 0; i < predictions.size(); i++) {
    ///         sum += Math.abs(predictions.get(i) - groundTruth.get(i));
    ///     }
    ///     
    ///     return sum / predictions.size();
    /// }
    /// ```
    pub fn calculate_mae(&self) -> f64 {
        if self.predictions.is_empty() {
            return 0.0;
        }
        
        let sum: f64 = self.predictions.iter()
            .zip(self.ground_truth.iter())
            .map(|(pred, actual)| (pred - actual).abs())
            .sum();
        
        sum / self.predictions.len() as f64
    }

    /// 计算R²分数 (决定系数)
    /// 
    /// Java对比：
    /// ```java
    /// public double calculateR2Score() {
    ///     double mean = groundTruth.stream()
    ///         .mapToDouble(Double::doubleValue)
    ///         .average()
    ///         .orElse(0.0);
    ///     
    ///     double ssTotal = 0.0;
    ///     double ssRes = 0.0;
    ///     
    ///     for (int i = 0; i < predictions.size(); i++) {
    ///         double actual = groundTruth.get(i);
    ///         double pred = predictions.get(i);
    ///         
    ///         ssTotal += Math.pow(actual - mean, 2);
    ///         ssRes += Math.pow(actual - pred, 2);
    ///     }
    ///     
    ///     return 1.0 - (ssRes / ssTotal);
    /// }
    /// ```
    pub fn calculate_r2_score(&self) -> f64 {
        if self.ground_truth.is_empty() {
            return 0.0;
        }
        
        let mean: f64 = self.ground_truth.iter().sum::<f64>() / self.ground_truth.len() as f64;
        
        let ss_total: f64 = self.ground_truth.iter()
            .map(|&actual| (actual - mean).powi(2))
            .sum();
        
        let ss_res: f64 = self.predictions.iter()
            .zip(self.ground_truth.iter())
            .map(|(&pred, &actual)| (actual - pred).powi(2))
            .sum();
        
        if ss_total == 0.0 {
            return 0.0;
        }
        
        1.0 - (ss_res / ss_total)
    }

    /// 计算困惑度 (Perplexity) - 用于语言模型
    /// 
    /// Java对比：
    /// ```java
    /// public double calculatePerplexity(List<Double> logProbs) {
    ///     double sum = 0.0;
    ///     for (double logProb : logProbs) {
    ///         sum += logProb;
    ///     }
    ///     double avgLogProb = sum / logProbs.size();
    ///     return Math.exp(-avgLogProb);
    /// }
    /// ```
    pub fn calculate_perplexity(&self, log_probs: &[f64]) -> f64 {
        if log_probs.is_empty() {
            return f64::INFINITY;
        }
        
        let sum: f64 = log_probs.iter().sum();
        let avg_log_prob = sum / log_probs.len() as f64;
        
        (-avg_log_prob).exp()
    }

    /// 计算BLEU分数 (用于机器翻译评测)
    /// 
    /// Java对比：
    /// ```java
    /// public double calculateBLEU(String candidate, String reference) {
    ///     // 计算n-gram精确率
    ///     String[] candTokens = candidate.split(" ");
    ///     String[] refTokens = reference.split(" ");
    ///     
    ///     // 简化的BLEU计算
    ///     int matches = 0;
    ///     for (String token : candTokens) {
    ///         if (Arrays.asList(refTokens).contains(token)) {
    ///             matches++;
    ///         }
    ///     }
    ///     
    ///     return (double) matches / candTokens.length;
    /// }
    /// ```
    pub fn calculate_bleu(&self, candidate: &str, reference: &str) -> f64 {
        let cand_tokens: Vec<&str> = candidate.split_whitespace().collect();
        let ref_tokens: Vec<&str> = reference.split_whitespace().collect();
        
        if cand_tokens.is_empty() {
            return 0.0;
        }
        
        // 简化的BLEU计算 (实际BLEU需要计算多个n-gram)
        let matches = cand_tokens.iter()
            .filter(|token| ref_tokens.contains(token))
            .count();
        
        matches as f64 / cand_tokens.len() as f64
    }

    /// 计算ROUGE分数 (用于文本摘要评测)
    /// 
    /// Java对比：
    /// ```java
    /// public Map<String, Double> calculateROUGE(String candidate, String reference) {
    ///     Map<String, Double> scores = new HashMap<>();
    ///     
    ///     // ROUGE-1: unigram overlap
    ///     double rouge1 = calculateUnigramOverlap(candidate, reference);
    ///     scores.put("rouge-1", rouge1);
    ///     
    ///     // ROUGE-2: bigram overlap
    ///     double rouge2 = calculateBigramOverlap(candidate, reference);
    ///     scores.put("rouge-2", rouge2);
    ///     
    ///     return scores;
    /// }
    /// ```
    pub fn calculate_rouge(&self, candidate: &str, reference: &str) -> HashMap<String, f64> {
        let mut scores = HashMap::new();
        
        // ROUGE-1: unigram重叠
        let rouge1 = self.calculate_unigram_overlap(candidate, reference);
        scores.insert("rouge-1".to_string(), rouge1);
        
        // ROUGE-2: bigram重叠
        let rouge2 = self.calculate_bigram_overlap(candidate, reference);
        scores.insert("rouge-2".to_string(), rouge2);
        
        // ROUGE-L: 最长公共子序列
        let rouge_l = self.calculate_lcs_score(candidate, reference);
        scores.insert("rouge-l".to_string(), rouge_l);
        
        scores
    }

    /// 计算unigram重叠
    fn calculate_unigram_overlap(&self, candidate: &str, reference: &str) -> f64 {
        let cand_tokens: Vec<&str> = candidate.split_whitespace().collect();
        let ref_tokens: Vec<&str> = reference.split_whitespace().collect();
        
        if ref_tokens.is_empty() {
            return 0.0;
        }
        
        let matches = cand_tokens.iter()
            .filter(|token| ref_tokens.contains(token))
            .count();
        
        matches as f64 / ref_tokens.len() as f64
    }

    /// 计算bigram重叠
    fn calculate_bigram_overlap(&self, candidate: &str, reference: &str) -> f64 {
        let cand_tokens: Vec<&str> = candidate.split_whitespace().collect();
        let ref_tokens: Vec<&str> = reference.split_whitespace().collect();
        
        if ref_tokens.len() < 2 {
            return 0.0;
        }
        
        let cand_bigrams: Vec<String> = cand_tokens.windows(2)
            .map(|w| format!("{} {}", w[0], w[1]))
            .collect();
        
        let ref_bigrams: Vec<String> = ref_tokens.windows(2)
            .map(|w| format!("{} {}", w[0], w[1]))
            .collect();
        
        let matches = cand_bigrams.iter()
            .filter(|bigram| ref_bigrams.contains(bigram))
            .count();
        
        matches as f64 / ref_bigrams.len() as f64
    }

    /// 计算最长公共子序列分数
    fn calculate_lcs_score(&self, candidate: &str, reference: &str) -> f64 {
        let cand_tokens: Vec<&str> = candidate.split_whitespace().collect();
        let ref_tokens: Vec<&str> = reference.split_whitespace().collect();
        
        if ref_tokens.is_empty() {
            return 0.0;
        }
        
        let lcs_length = self.lcs_length(&cand_tokens, &ref_tokens);
        lcs_length as f64 / ref_tokens.len() as f64
    }

    /// 计算最长公共子序列长度 (动态规划)
    /// 
    /// Java对比：
    /// ```java
    /// private int lcsLength(String[] seq1, String[] seq2) {
    ///     int[][] dp = new int[seq1.length + 1][seq2.length + 1];
    ///     
    ///     for (int i = 1; i <= seq1.length; i++) {
    ///         for (int j = 1; j <= seq2.length; j++) {
    ///             if (seq1[i-1].equals(seq2[j-1])) {
    ///                 dp[i][j] = dp[i-1][j-1] + 1;
    ///             } else {
    ///                 dp[i][j] = Math.max(dp[i-1][j], dp[i][j-1]);
    ///             }
    ///         }
    ///     }
    ///     
    ///     return dp[seq1.length][seq2.length];
    /// }
    /// ```
    fn lcs_length(&self, seq1: &[&str], seq2: &[&str]) -> usize {
        let m = seq1.len();
        let n = seq2.len();
        
        let mut dp = vec![vec![0; n + 1]; m + 1];
        
        for i in 1..=m {
            for j in 1..=n {
                if seq1[i - 1] == seq2[j - 1] {
                    dp[i][j] = dp[i - 1][j - 1] + 1;
                } else {
                    dp[i][j] = dp[i - 1][j].max(dp[i][j - 1]);
                }
            }
        }
        
        dp[m][n]
    }

    /// 生成完整的评测报告
    /// 
    /// Java对比：
    /// ```java
    /// public EvaluationMetrics generateReport() {
    ///     EvaluationMetrics metrics = new EvaluationMetrics();
    ///     metrics.setAccuracy(confusionMatrix.calculateAccuracy());
    ///     metrics.setPrecision(confusionMatrix.calculatePrecision());
    ///     metrics.setRecall(confusionMatrix.calculateRecall());
    ///     metrics.setF1Score(confusionMatrix.calculateF1Score());
    ///     return metrics;
    /// }
    /// ```
    pub fn generate_report(&self) -> EvaluationMetrics {
        EvaluationMetrics {
            accuracy: self.confusion_matrix.accuracy(),
            precision: self.confusion_matrix.precision(),
            recall: self.confusion_matrix.recall(),
            f1_score: self.confusion_matrix.f1_score(),
            perplexity: None,
            bleu_score: None,
            rouge_score: None,
        }
    }

    /// 打印评测报告
    /// 
    /// Java对比：
    /// ```java
    /// public void printReport() {
    ///     System.out.println("=== Evaluation Report ===");
    ///     System.out.println("Accuracy: " + confusionMatrix.calculateAccuracy());
    ///     System.out.println("Precision: " + confusionMatrix.calculatePrecision());
    ///     System.out.println("Recall: " + confusionMatrix.calculateRecall());
    ///     System.out.println("F1 Score: " + confusionMatrix.calculateF1Score());
    /// }
    /// ```
    pub fn print_report(&self) {
        println!("=== 评测报告 ===");
        println!("准确率 (Accuracy): {:.4}", self.confusion_matrix.accuracy());
        println!("精确率 (Precision): {:.4}", self.confusion_matrix.precision());
        println!("召回率 (Recall): {:.4}", self.confusion_matrix.recall());
        println!("F1分数: {:.4}", self.confusion_matrix.f1_score());
        println!("均方误差 (MSE): {:.4}", self.calculate_mse());
        println!("均方根误差 (RMSE): {:.4}", self.calculate_rmse());
        println!("平均绝对误差 (MAE): {:.4}", self.calculate_mae());
        println!("R²分数: {:.4}", self.calculate_r2_score());
        println!("\n混淆矩阵:");
        println!("  TP: {}, TN: {}", self.confusion_matrix.true_positive, self.confusion_matrix.true_negative);
        println!("  FP: {}, FN: {}", self.confusion_matrix.false_positive, self.confusion_matrix.false_negative);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 测试混淆矩阵
    /// 
    /// Java对比：
    /// ```java
    /// @Test
    /// public void testConfusionMatrix() {
    ///     ConfusionMatrix cm = new ConfusionMatrix();
    ///     cm.update(true, true);
    ///     cm.update(false, false);
    ///     
    ///     assertEquals(1, cm.getTruePositive());
    ///     assertEquals(1, cm.getTrueNegative());
    /// }
    /// ```
    #[test]
    fn test_confusion_matrix() {
        let mut cm = ConfusionMatrix::new();
        cm.update(true, true);
        cm.update(false, false);
        cm.update(true, false);
        cm.update(false, true);
        
        assert_eq!(cm.true_positive, 1);
        assert_eq!(cm.true_negative, 1);
        assert_eq!(cm.false_positive, 1);
        assert_eq!(cm.false_negative, 1);
        
        assert_eq!(cm.accuracy(), 0.5);
    }

    /// 测试评测器
    #[test]
    fn test_evaluator() {
        let mut evaluator = Evaluator::new();
        
        evaluator.add_prediction(0.8, 1.0);
        evaluator.add_prediction(0.3, 0.0);
        evaluator.add_prediction(0.9, 1.0);
        
        let mse = evaluator.calculate_mse();
        assert!(mse < 0.1);
    }

    /// 测试BLEU分数
    #[test]
    fn test_bleu_score() {
        let evaluator = Evaluator::new();
        
        let candidate = "the cat is on the mat";
        let reference = "the cat is on the mat";
        
        let bleu = evaluator.calculate_bleu(candidate, reference);
        assert_eq!(bleu, 1.0);
    }
}