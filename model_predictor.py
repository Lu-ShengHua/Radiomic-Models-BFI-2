import joblib
import pandas as pd
import numpy as np
import os

class RadiomicsModelPredictor:
    """影像组学模型预测器"""
    
    def __init__(self, model_dir="trained_models"):
        """初始化并加载所有模型和预处理器"""
        self.model_dir = model_dir
        self.models = {}
        self.load_models()
    
    def load_models(self):
        """加载所有训练好的模型和相关组件"""
        try:
            # 加载标准化器
            self.scaler = joblib.load(os.path.join(self.model_dir, "standard_scaler.joblib"))
            # 加载特征信息
            self.feature_info = joblib.load(os.path.join(self.model_dir, "feature_info.joblib"))
            # 加载pipeline信息
            self.pipeline_info = joblib.load(os.path.join(self.model_dir, "pipeline_info.joblib"))
            
            # 加载所有模型
            model_files = [f for f in os.listdir(self.model_dir) if f.endswith('_model.joblib')]
            for model_file in model_files:
                model_name = model_file.replace('_model.joblib', '')
                model_path = os.path.join(self.model_dir, model_file)
                self.models[model_name] = joblib.load(model_path)
            
            print("模型加载成功！")
            print(f"可用模型: {list(self.models.keys())}")
        
        except Exception as e:
            print(f"模型加载失败: {e}")
    
    def predict(self, new_data, model_name=None):
        """使用指定模型进行预测"""
        if model_name and model_name not in self.models:
            raise ValueError(f"模型 {model_name} 不存在。可用模型: {list(self.models.keys())}")
        
        # 确保特征顺序正确
        missing_features = set(self.feature_info['selected_features']) - set(new_data.columns)
        if missing_features:
            raise ValueError(f"缺少特征: {missing_features}")
        
        new_data = new_data[self.feature_info['selected_features']]
        
        # 标准化
        new_data_scaled = self.scaler.transform(new_data)
        
        results = {}
        if model_name:
            # 使用单个模型预测
            model = self.models[model_name]
            predictions = model.predict(new_data_scaled)
            probabilities = model.predict_proba(new_data_scaled)
            
            results[model_name] = {
                'predictions': predictions,
                'probabilities': probabilities,
                'class_0_prob': probabilities[:, 0],
                'class_1_prob': probabilities[:, 1]
            }
        else:
            # 使用所有模型预测
            for name, model in self.models.items():
                predictions = model.predict(new_data_scaled)
                probabilities = model.predict_proba(new_data_scaled)
                
                results[name] = {
                    'predictions': predictions,
                    'probabilities': probabilities,
                    'class_0_prob': probabilities[:, 0],
                    'class_1_prob': probabilities[:, 1]
                }
        
        return results
    
    def get_model_info(self):
        """获取模型信息"""
        return self.pipeline_info

# 使用示例
if __name__ == "__main__":
    # 初始化预测器
    predictor = RadiomicsModelPredictor()
    
    # 获取模型信息
    info = predictor.get_model_info()
    print("模型信息:")
    print(f"训练的模型: {info['models_trained']}")
    print(f"随机种子: {info['random_seed']}")
    
    # 示例：如何使用新数据进行预测
    print("使用示例:")
    print("# 准备新数据（DataFrame格式）")
    print("# new_data = pd.read_csv('new_patient_features.csv')")
    print("# 使用单个模型预测:")
    print("# results = predictor.predict(new_data, model_name='RF')")
    print("# 使用所有模型预测:") 
    print("# results = predictor.predict(new_data)")
    print("# 保存结果:")
    print("# pd.DataFrame(results['RF']).to_csv('predictions.csv', index=False)")
