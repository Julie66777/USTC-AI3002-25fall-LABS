import numpy as np
import pandas as pd
from basemodel import LinearModel
from basetrainer import Trainer
from sklearn.preprocessing import StandardScaler



def create_interaction_features(df,target_col):
    """创建特征交互项"""
    
    df_interaction = df.copy()
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df) # 确保df是DataFrame
        
    numeric_cols = df_interaction.select_dtypes(include=[np.number]).columns
    if target_col and target_col in numeric_cols:
        numeric_cols = numeric_cols.drop(target_col)
    # 选择前5个创建交互项（避免组合爆炸）
    important_features = important_features = numeric_cols[:5]  # 取前5个特征
 
    # 创建两两交互项
    from itertools import combinations
    for col1, col2 in combinations(important_features, 2):
        df_interaction[f'{col1}_x_{col2}'] = df_interaction[col1] * df_interaction[col2]
        df_interaction[f'{col1}_div_{col2}'] = df_interaction[col1] / (df_interaction[col2] + 1e-8)  # 避免除零
        
    # 创建多项式特征
    from sklearn.preprocessing import PolynomialFeatures
    poly = PolynomialFeatures(degree=3, include_bias=False, interaction_only=True)
    poly_features = poly.fit_transform(df_interaction[important_features])
    poly_columns = [f'poly_{i}' for i in range(poly_features.shape[1])]
    
    poly_df = pd.DataFrame(poly_features, columns=poly_columns, index=df_interaction.index)
    df_interaction = pd.concat([df_interaction, poly_df], axis=1)
    
    return df_interaction



def transform_numeric_features(df):
    """数值型特征的各种变换"""
    df_trans=df.copy()
    numeric_cols = df_trans.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        # 1. 对数变换（处理右偏分布）
        if df_trans[col].min() > 0:  # 确保正值
            df_trans[f'{col}_log'] = np.log1p(df_trans[col])
        
        # 2. 平方根变换
        if df_trans[col].min() >= 0:  # 确保非负
            df_trans[f'{col}_sqrt'] = np.sqrt(df_trans[col])
        
        # 3. 平方和立方
        df_trans[f'{col}_squared'] = df_trans[col] ** 2
        df_trans[f'{col}_cubed'] = df_trans[col] ** 3
        
        # 4. 分箱离散化
        df_trans[f'{col}_binned'] = pd.cut(df_trans[col], bins=5, labels=False)
   
    return df_trans


def load_and_preprocess_data(data_file: str = "data/train.csv",scaler: StandardScaler = None):
    dataset = pd.read_csv(data_file)
    """
    Divide the dataset into features and target

    You can do all possible modifications to features, but DO NOT change the targets

    return:
        features (np.ndarray): Input features, shape [num_samples, in_features]
        targets (np.ndarray): Target values, shape [num_samples]
    """
    dataset = pd.read_csv(data_file)
    dataset=dataset.dropna()
    features = dataset.drop(columns=['Run_time'])
    targets = dataset['Run_time'].values
    
    features = transform_numeric_features(features)
    features=create_interaction_features(features,'Run_time')
    

    if scaler is None:
        scaler = StandardScaler()
        features=scaler.fit_transform(features)
        
    else:
        features=scaler.transform(features)
    
    print(f"Data size: {features.shape[0]}. Features num: {features.shape[1]}")
    return features, targets,scaler


 

class LinearRegressionModel(LinearModel):
    def __init__(self, in_features: int, out_features: int,l2_lambda: float = 0.0001):
        """
        Linear regression model, inherits from LinearModel.

        Args:
            in_features (int): Number of input features.
            out_features (int): Number of output features (usually 1).
        """
        self.weight = np.random.randn(in_features, out_features) * 0.1
        self.bias = np.zeros((1, out_features))
        self.l2_lambda = l2_lambda  # L2正则化系数

    def forward(self, features: np.ndarray) -> np.ndarray:
        """
        Predict the output given input.

        Args:
            features (np.ndarray): Input features, shape [batch_size, in_features].
        """
        if(features.ndim==1):#考虑到如果输入是一组数据而不是一个batch，先把这组数据转换成一个1行n维的矩阵
            features=features.reshape(1,-1)
        
        y_pred=features @ self.weight+self.bias#前向传播
        return y_pred

    def gradient(self, features: np.ndarray, targets: np.ndarray, predictions: np.ndarray) -> tuple:
        """
        Compute gradients for MSE loss.

        Args:
            features (np.ndarray): Input features, shape [batch_size, in_features].
            targets (np.ndarray): True values, shape [batch_size, out_features].
            predictions (np.ndarray): Predicted values, shape [batch_size, out_features].

        Returns:
            tuple: (dw, db), gradients for weights and bias.
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if targets.ndim==1:
            targets=targets.reshape(-1,1)
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        N=features.shape[0]
        error = predictions - targets  
        dw = (2.0 / N) * features.T.dot(error) + 2 * self.l2_lambda * self.weight
        db=(2.0/N) * (np.sum(error, axis=0, keepdims=True))

        return dw, db

    def backpropagation(self, features: np.ndarray, targets: np.ndarray, predictions: np.ndarray, learning_rate: float = 0.01) -> float:
        """
        Perform backpropagation, compute MSE loss and update parameters.

        Args:
            features (np.ndarray): Input features, shape [batch_size, in_features].
            targets (np.ndarray): True values, shape [batch_size, out_features].
            predictions (np.ndarray): True values, shape [batch_size, out_features].
            learning_rate (float): Learning rate, default 0.01.
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        dw,db=self.gradient(features,targets,predictions)
        self.weight -=learning_rate*dw
        self.bias -=learning_rate*db

        error=predictions-targets
        loss=np.mean(error**2)
        l2_penalty = self.l2_lambda * np.sum(self.weight ** 2)  # L2正则化项
        final_loss = loss + l2_penalty
        
        return final_loss
    
    def set_l2_lambda(self, l2_lambda: float):
        """动态设置L2正则化强度"""
        self.l2_lambda = l2_lambda

class LinearRegressionTrainer(Trainer):
    def __init__(self, model, train_dataloader, eval_dataloader=None, 
                 save_dir=None, learning_rate=0.01, eval_strategy="epoch", 
                 eval_steps=100, num_epochs=10, eval_metric="mae", l2_lambda=0.01):
        super().__init__(model, train_dataloader, eval_dataloader, save_dir, 
                         learning_rate, eval_strategy, eval_steps, num_epochs, eval_metric)
        self.l2_lambda = l2_lambda

    def compute_loss(self, batch_pred, batch_grd):
        """
        Compute loss based on model type with detailed checks for linear regression.

        Args:
            batch_pred: Predicted values, shape [batch_size, out_features].
            batch_grd: True values/labels, shape [batch_size, out_features].

        Returns:
            float: Mean loss for the batch.
        """
        if batch_grd.ndim == 1:
            batch_grd = batch_grd.reshape(-1, 1)
        error=batch_pred-batch_grd
        loss=np.mean(error**2)

        # 添加L2正则化项
        l2_penalty = self.l2_lambda * np.sum(self.model.weight ** 2)
        final_loss = loss + l2_penalty
        return final_loss

def linear_regression_analytic(X, y,l2_lambda: float = 0.01):
    """
    Calculate the analytical linear regression results.#求解析解用来与梯度下降结果对比

    Args:
        X (np.ndarray): Input features, shape [num_samples, in_features]
        y (np.ndarray): True values, shape [num_samples, out_features]
        l2_lambda (float): L2 regularization strength
    Return:
        weight (np.ndarray): Model weight
        bias (np.ndarray | float): Model bias
    """
    X_ext=np.hstack([X,np.ones((X.shape[0],1))])
    n_features = X_ext.shape[1]
    
    # 岭回归解析解: θ = (XᵀX + λI)⁻¹ Xᵀy
    identity_matrix = np.eye(n_features)
    # 不对偏置项进行正则化（最后一个对角线元素设为0）

    identity_matrix[-1, -1] = 0
    theta = np.linalg.pinv(X_ext.T @ X_ext + l2_lambda * identity_matrix) @ X_ext.T @ y
    weight=theta[ :-1]
    bias=theta[-1]
    return weight, bias

class LogisticRegressionModel(LinearModel):
    def __init__(self, in_features: int, out_features: int):
        """
        Logistic regression model, inherits from LinearModel.

        Args:
            in_features (int): Number of input features.
            out_features (int): Number of output features (usually 1 for binary classification).
        """
        self.weight=np.zeros((in_features,out_features))
        self.bias=np.zeros((1,out_features))



    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        """
        Compute sigmoid function.

        Args:
            x (np.ndarray): Input values.

        Returns:
            np.ndarray: Sigmoid output.
        """
        x = np.clip(x, -250, 250)  
        return 1 / (1 + np.exp(-x))

    def forward(self, features: np.ndarray) -> np.ndarray:
        """
        Predict the output given input.

        Args:
            features (np.ndarray): Input features, shape [batch_size, in_features].
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
            
        # 线性变换 + sigmoid激活
        linear_output = np.dot(features, self.weight) + self.bias
        y_pred = self._sigmoid(linear_output)
        return y_pred

    def gradient(self, features: np.ndarray, targets: np.ndarray, predictions: np.ndarray) -> tuple:
        """
        Compute gradients for binary cross-entropy loss.

        Args:
            features (np.ndarray): Input features, shape [batch_size, in_features].
            targets (np.ndarray): True labels (0 or 1), shape [batch_size, out_features].
            predictions (np.ndarray): Predicted probabilities, shape [batch_size, out_features].

        Returns:
            tuple: (dw, db), gradients for weights and bias.
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)
            
        N = features.shape[0]
      
        error = predictions - targets 

        dw = (1.0 / N) * np.dot(features.T, error)
        db = (1.0 / N) * np.sum(error, axis=0, keepdims=True)
        return dw, db
    
    def backpropagation(self, features: np.ndarray, targets: np.ndarray, predictions: np.ndarray, learning_rate: float = 0.01) -> float:
        """
        Perform backpropagation, compute binary cross-entropy loss and update parameters.

        Args:
            features (np.ndarray): Input features, shape [batch_size, in_features].
            targets (np.ndarray): True labels (0 or 1), shape [batch_size, out_features].
            learning_rate (float): Learning rate, default 0.01.

        Returns:
            float: Binary cross-entropy loss for the batch.
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)
        
        # 计算梯度
        dw, db = self.gradient(features, targets, predictions)
        
        # 更新参数
        self.weight -= learning_rate * dw
        self.bias -= learning_rate * db
        
        # 直接计算损失，不需要创建Trainer实例
        epsilon = 1e-15
        predictions_clipped = np.clip(predictions, epsilon, 1 - epsilon)
        loss = -np.mean(targets * np.log(predictions_clipped) + (1 - targets) * np.log(1 - predictions_clipped))

        return loss

class LogisticRegressionTrainer(Trainer):
    def __init__(self, model, train_dataloader, eval_dataloader=None, 
                 save_dir=None, learning_rate=0.01, eval_strategy="epoch", 
                 eval_steps=100, num_epochs=10, eval_metric="f1"):
        super().__init__(model, train_dataloader, eval_dataloader, save_dir, 
                         learning_rate, eval_strategy, eval_steps, num_epochs, eval_metric)
        
    def compute_loss(self, batch_pred, batch_grd):
        epsilon=1e-15
        batch_pred=np.clip(batch_pred,epsilon,1-epsilon)
        return -np.mean(batch_grd*np.log(batch_pred)+(1-batch_grd)*np.log(1-batch_pred))
