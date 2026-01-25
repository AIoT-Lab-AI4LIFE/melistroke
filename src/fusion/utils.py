import os
import yaml

class ExperimentManager:
    def __init__(self, config):
        self.root_dir = config['paths']['root_output_dir']
        self.exp_name = config['run_experiment']
        
        # Cấu trúc: results_fusion / exp_name / [logs, models, evaluation]
        self.exp_dir = os.path.join(self.root_dir, self.exp_name)
        self.log_dir = os.path.join(self.exp_dir, "logs")
        self.model_dir = os.path.join(self.exp_dir, "models")
        self.eval_dir = os.path.join(self.exp_dir, "evaluation")
        
    def setup(self):
        """Tạo cây thư mục"""
        for d in [self.log_dir, self.model_dir, self.eval_dir]:
            os.makedirs(d, exist_ok=True)
            
    def save_config(self, config_dict):
        """Lưu snapshot config"""
        save_path = os.path.join(self.exp_dir, "config_snapshot.yaml")
        with open(save_path, 'w') as f:
            yaml.dump(config_dict, f)

    def get_checkpoint_path(self, filename):
        return os.path.join(self.model_dir, filename)