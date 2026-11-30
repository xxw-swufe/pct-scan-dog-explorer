# YOLOv8n 橙色箱子目标检测模型归档

## 1. 模型基本信息
- **模型文件**: `orange_box_yolov8n.onnx`
- **框架结构**: Ultralytics YOLOv8n (Nano, 锚框自适应)
- **文件体积**: 12.7 MB (12,746,120 bytes)
- **输入规范**:
  - 张量名称: `images`
  - 数据类型: `float32`
  - 维度: `[1, 3, 640, 640]` (RGB顺序，归一化到 `[0.0, 1.0]`)
- **输出规范**:
  - 张量名称: `output0`
  - 维度: `[1, 5, 8400]` (格式为 `[cx, cy, w, h, class_score]`)
  - 类别: 单类别 `orange_box` (class_id=0)

## 2. 训练配置与指标
- **基线权重**: `yolov8n.pt` (COCO预训练权重迁移)
- **训练数据集**:
  - 采集环境: Gazebo Harmonic 室内仿真环境 (`indoor_m1.sdf`)
  - 样本规模: 86 帧标注图像 (68 训练集, 18 验证集)
  - 涵盖视角: 0.8m ~ 4.5m 距离，多角度朝向与光影条件
- **训练超参**:
  - Epochs: 20
  - Batch size: 8
  - Optimizer: AdamW, lr=0.002
  - Augmentations: 尺度缩放、色调微调、轻度透视
- **验证指标**:
  - Precision: **0.986**
  - Recall: **0.800**
  - mAP@0.50: **0.795**
  - mAP@0.50:0.95: **0.582**

## 3. 重要局限性说明 (真实部署前须知)
> [!WARNING]
> 1. **合成图像偏差**: 本模型全部训练样本采集自 Gazebo 仿真环境，纹理和光照为简化的物理材质。直接移植至真实机器狗上的真实 RGB/RGB-D 相机时，可能受环境自然光、反光、杂乱背景干扰。
> 2. **真实落地要求**: 上真机前必须使用机器狗搭载的实际相机采集 100~200 张真实环境橙色箱子照片，进行至少 10~20 轮微调更新。

## 4. RK3588 NPU 转换指南 (RKNN-Toolkit2)
当部署到 RK3588S (OrangePi 5 / Firefly) 时，转换步骤如下：
```python
from rknn.api import RKNN

rknn = RKNN(verbose=False)
rknn.config(
    mean_values=[[0, 0, 0]],
    std_values=[[255, 255, 255]],
    target_platform='rk3588'
)
rknn.load_onnx(model='orange_box_yolov8n.onnx')
rknn.build(do_quantization=False)  # 首次可导出 FP16 验证正确性，后续用量化数据集转 INT8
rknn.export_rknn('orange_box_yolov8n.rknn')
```
*注意：必须核对真机系统当前的 librknnrt.so 版本与转换所用 rknn-toolkit2 版本的一致性。*
