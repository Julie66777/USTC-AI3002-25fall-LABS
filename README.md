助教好！


我的`submission.py`中关于`load_and_preprocess_data`函数的接口做了一些小改动。
```
def load_and_preprocess_data(data_file: str = "data/train.csv",scaler: StandardScaler = None):
```

因此在`train.py`中调用该函数时需要传入新参数`scaler`。

```
train_features, train_targets, trained_scaler = load_and_preprocess_data(args.train_data_path)
    eval_features, eval_targets,_ = load_and_preprocess_data(args.eval_data_path,scaler=trained_scaler)

```
目的是使验证集数据处理时标准化使用的参数来自于训练集而不是验证集本身，以避免数据泄漏。