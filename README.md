# **基于多流卷积神经网络(CNN)的图像伪造检测系统**

本项目是一个基于PyTorch实现的先进图像伪造（Photoshop）检测系统。它采用了一种多流（Multi-Stream）CNN架构，能够并行分析图像的多个特征维度，从而精准地定位和识别被篡改的区域。

## **项目核心特性**

* **多流特征融合**: 模型不只依赖于原始RGB像素，而是同时从错误级别分析（ELA）、噪声分布、高通滤波、DCT系数和纹理模式（LBP）等多个维度提取特征，显著提升了对微弱篡改痕迹的感知能力。  
* **基于Patch的分析**: 将图片切分为多个小块（Patches），模型对每个小块进行独立预测，能够精确定位到图像中的伪造区域。  
* **智能聚合策略**: 提供了多种先进的聚合策略，将所有Patch的预测结果智能地融合成一个最终的全图判断，并通过超参数搜索找到最佳融合方案。  
* **端到端工作流**: 提供了从数据预处理、模型训练、超参数优化到最终评估和预测的完整工作流脚本。  
* **GPU加速**: 核心的特征提取和模型训练流程利用PyTorch在GPU上高效运行。

## **文件结构**

cnn\_ps\_detector/  
│  
├── data/                 \# 数据目录  
├── ps\_detector/          \# 核心源代码  
│   ├── config.py         \# 统一配置文件  
│   ├── features/         \# 特征提取模块  
│   ├── model/            \# 模型定义与数据加载  
│   ├── aggregation/      \# Patch聚合策略  
│   ├── evaluation/       \# 评估工具  
│   ├── pipelines/        \# 核心工作流  
│   └── main.py           \# 主入口  
├── output/               \# 输出目录 (模型, 报告, 标记图片)  
├── requirements.txt      \# 依赖库  
└── README.md             \# 本文档

## **环境准备**

1. 安装依赖:  
   建议使用 conda 创建独立的Python环境。  
   conda create \-n ps\_detector python=3.9  
   conda activate ps\_detector

   \# 安装PyTorch (请根据您的CUDA版本从官网选择合适的命令)  
   \# 例如: pip install torch torchvision torchaudio

   pip install \-r requirements.txt  
   \`\`\`requirements.txt\` 应包含 \`pandas\`, \`scikit-image\`, \`opencv-python\`, \`tqdm\`, \`Pillow\` 等。

2. **数据准备**:  
   * 将所有图片文件放入 data/raw/images/ 目录下。  
   * 创建一个CSV文件 data/raw/training\_data.csv，其中必须包含两列：一列是图片的相对路径（相对于项目根目录），另一列是标签（1 代表伪造, 0 代表真实）。  
3. **配置项目**:  
   * 打开 ps\_detector/config.py 文件。  
   * 修改 PROJECT\_ROOT 变量以确保它指向您的项目根目录。  
   * 检查并更新 INPUT\_CSV\_FOR\_CNN\_PROCESSING 路径以及CSV中的列名 COL\_IMAGE\_PATH\_FOR\_CNN 和 COL\_IS\_PS\_GROUND\_TRUTH\_CNN。

## **如何运行**

项目的主要工作流由 ps\_detector/pipelines/main\_workflow.py 驱动，可以通过 main.py 启动。

### **1\. 训练CNN模型 & 优化聚合策略**

这是最核心的步骤，它会自动完成模型训练和聚合策略的超参数搜索。

* **首次运行**:  
  * 确保 config.py 中的 CNN\_MODEL\_LOAD\_IF\_EXISTS 设置为 False。  
  * 确保 RUN\_HYPERPARAM\_SEARCH\_IN\_WORKFLOW 设置为 True。  
* **执行命令**:  
  python ps\_detector/main.py

此命令将：

1. 加载数据，训练（或加载已有的）多流CNN模型，并将其保存到 output/models/。  
2. 使用训练好的模型，在验证集上运行超参数搜索，为聚合策略找到最佳参数，并保存到 output/models/。  
3. 使用最佳参数对测试样本进行最终预测和评估，生成详细的CSV报告和标记图片到 output/ 目录。

### **2\. 对新图片进行预测 (未来扩展)**

可以扩展 main.py 来添加一个 \--mode predict 参数，加载已保存的模型和最佳参数，对一个指定的图片文件夹进行批量预测。

## **核心模块解析**

* features/extraction.py: 包含了所有底层图像处理函数，用于生成如ELA、噪声图等多种特征输入。  
* model/architecture.py: 定义了 PSDetectorCNNPyTorch 神经网络结构。  
* aggregation/strategies.py: 本项目的关键创新之一。定义了如何从几十个Patch的概率中得出一个可靠的全图结论。  
* pipelines/main\_workflow.py: 串联所有步骤的“总指挥”，是理解项目流程的最佳入口。