# YAIB Demo Code Reading Notes

## 1. Demo run command
- **Command** :
    > uv run icu-benchmarks train -h \

    解读："uv run":在当前项目环境里运行某个命令 \
        "icu-benchmarks":YAIB项目安装出来的一个命令行入口 （pyproject.toml中63h定义）\
       "-h": 查看帮助
- **XGB Demo运行命令** ：
    >uv run icu-benchmarks train \
    >-d demo_data/mortality24/mimic_demo \
    >-n mimic_demo \
    >-t BinaryClassification \
    >-tn Mortality24 \
    >-m XGBClassifier \
    >--seed 2222 \
    >-l ../../logs/yaib_logs/ \
    >2>&1 | tee ../../logs/yaib_logs/mimic_demo_xgb_notune_$(date +%Y%m%d_%H%M%S).log
- **CLI入口** :icu_benchmarks.run:main \
    = 调用icu_benchmarks/run.py 执行main()

## 2. Project structure
- Main folders: \
    　　data  \
    　　imputation \
    　　models \
    　　tuning  \
    　　__pycache__  \
    　　__init__.py  \
    　　constants.py  \
    　　cross_validation.py \
    　　run.py  \
    　　run_utils.py  \
    　　wandb_utils.py

## 3. Entry file

- File:　run.py
- What it does:　解析命令 → 选任务/模型 → 选配置 → 设置实验环境 → 调用 cross-validation → 输出结果
- Part 1:参数解析入口 （run.py h39）\
    > args, _ = build_parser().parse_known_args(my_args)
- Part 2：加载gin配置 \
    gin=实验配置总开关，控制用什么模型，用什么数据处理方式，loss，network等等。
    >gin.parse_config_file()
- Part 3：训练入口 （run.py h179）
    >核心函数execute_repeated_cv() #对每个repetition和fold执行一次数据预处理+模型训练 \
    -> cross_validation.py #交叉验证函数 \
    - 上层函数：run.py中的main()
    - 下层函数：preprocess_data() , train_commom()
    >agg_loss += train_common() #把data交给train_common() # 最后返回平均loss

## 4. Config file
- File:
- Important parameters:

## 5. Dataset loading
- File:preprocessor.py
- Input data path:
- Output sample format:

## 6. Model
- File:
- Model name:
- Input:
- Output:

## 7. Training
- File: models/train.py
- 主要函数： train_common()

### 1） loader.py 阅读记录

- 文件：icu_benchmarks/data/loader.py
- 作用：把 preprocess_data() 输出的表格数据包装成 PyTorch Dataset。
- 当前 prediction 任务主要看：
  - CommonPolarsDataset
  - PredictionPolarsDataset

#### CommonPolarsDataset 的作用
- 从 data[split] 中取出 features 和 outcome。
- 根据 vars["GROUP"] 按 ICU stay / patient stay 分组。
- 如果存在 vars["SEQUENCE"]，说明是时间序列数据，会按 GROUP + SEQUENCE 排序。
- 计算：
  - num_stays：当前 split 有多少个 stay
  - maxlen：最长 stay 的时间序列长度

#### PredictionPolarsDataset 的作用
- 用于 classification / regression 预测任务。
- 提前按 GROUP 把 features 和 labels 分区，提高 __getitem__ 速度。
- 一个 dataset index 对应一个 ICU stay，而不是一行数据。

#### 一个样本的返回值
```text
dataset[i] = (data, labels, pad_mask) 
其中：
data = 当前 stay 的特征时间序列，shape 约为 [maxlen, feature_dim]
labels = 当前 stay 的标签序列，shape 约为 [maxlen]
pad_mask = 哪些时间步有效，shape 约为 [maxlen]
```

### 2） 训练过程
    train.py: trainer.fit()函数 train.test()函数，被包装在pytorch Lightning的Trainer调用wrappers.py中的step函数完成。
- BaseModule 定义了 Lightning 的标准接口。
training_step / validation_step / test_step 都只是包装函数，真正计算逻辑交给 step_fn。
不同阶段通过 step_prefix 区分：
- train
- val
- test



## 8. Evaluation metrics
- File:
- Metrics:
- Log output:

## 9. My current understanding
### Q1: preprocess_data 和 Dataset 包装的区别

我之前疑惑：在 train_common() 之前，数据已经被 preprocess_data() 处理过，为什么还要用 PredictionPolarsDataset 包装？

现在理解：

- preprocess_data() 负责“数据内容处理”：
  - 读取原始数据
  - 划分 train / val / test
  - 处理缺失值、特征、标签
  - 返回一个 data 对象

- PredictionPolarsDataset 负责“训练读取接口”：
  - 从 data 中选择某个 split，例如 train
  - 定义 len(dataset)
  - 定义 dataset[i] 返回什么
  - 把表格数据转换成 tensor
  - 让 DataLoader 可以组成 batch

所以：
preprocess_data() 产出的是处理后的数据；
Dataset 包装产出的是模型训练可以迭代读取的数据对象。

### Q2: stay / stay_id / window 理解
- 一个样本 = 一次ICU入住记录
- stay：一次 ICU 入住记录，也就是一个病人在 ICU 中的一段连续治疗过程。
- stay_id：这次 ICU 入住记录的唯一编号。
- idx：Dataset 里的样本序号，不等于 stay_id。
- window：某个 stay_id 对应的所有时间步特征组成的矩阵，shape 约为 [时间步数, 特征数]。
- 一个训练样本不是一行数据，而是一个 stay 的完整时间窗口。
- pad_mask：标记哪些时间步是真实有效的，哪些是 padding 或无标签位置。
