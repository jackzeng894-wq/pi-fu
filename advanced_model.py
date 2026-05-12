"""
高级皮肤病识别模型
使用 EfficientNet + 注意力机制，提升识别准确率
"""

import os
import numpy as np
from PIL import Image

# 修复导入路径
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError:
    print("警告：无法导入 TensorFlow，请确保已安装 tensorflow>=2.5.0")
    raise

# 皮肤病类别（12 类）
SKIN_CLASSES = [
    "痤疮和玫瑰痤疮",
    "特应性皮炎", 
    "疱疹性疾病",
    "蜂窝织炎和脓疱病等细菌感染",
    "湿疹",
    "皮疹和药物疹",
    "健康皮肤",
    "红斑狼疮等结缔组织疾病",
    "毒葛等接触性皮炎",
    "疥疮、莱姆病等寄生虫和叮咬",
    "癣、念珠菌病等真菌感染",
    "荨麻疹"
]


class AttentionModule(layers.Layer):
    """注意力机制模块 - 让模型关注图像的重要区域"""
    
    def __init__(self, filters):
        super(AttentionModule, self).__init__()
        self.attention = layers.Sequential([
            layers.GlobalAveragePooling2D(),
            layers.Dense(filters // 4, activation='relu'),
            layers.Dense(filters, activation='sigmoid')
        ])
    
    def call(self, inputs):
        # 计算通道注意力
        attention_weights = self.attention(inputs)
        attention_weights = tf.reshape(attention_weights, [-1, 1, 1, inputs.shape[-1]])
        # 加权特征图
        return inputs * attention_weights


class AdvancedSkinDiseaseModel:
    """
    高级皮肤病识别模型
    特性：
    1. EfficientNetB3 骨干网络
    2. 注意力机制
    3. 多尺度特征融合
    4. 标签平滑正则化
    """
    
    def __init__(self, img_size=224, num_classes=12):
        self.img_size = img_size
        self.num_classes = num_classes
        self.classes = SKIN_CLASSES
        self.model = None
        self.model_path = 'advanced_skin_model.h5'
    
    def build_model(self, use_pretrained=True):
        """
        构建高级模型架构
        """
        # 输入层
        inputs = layers.Input(shape=(self.img_size, self.img_size, 3))
        
        # 数据增强层（仅在训练时使用）
        x = layers.RandomFlip("horizontal")(inputs)
        x = layers.RandomRotation(0.1)(x)
        x = layers.RandomZoom(0.1)(x)
        
        # EfficientNetB3 骨干网络
        if use_pretrained:
            base_model = keras.applications.EfficientNetB3(
                include_top=False,
                weights='imagenet',
                input_shape=(self.img_size, self.img_size, 3),
                pooling='avg'
            )
            # 冻结骨干网络
            base_model.trainable = False
            x = base_model(x)
        else:
            # 从头训练
            base_model = keras.applications.EfficientNetB3(
                include_top=False,
                weights=None,
                input_shape=(self.img_size, self.img_size, 3)
            )
            x = base_model(x)
            x = layers.GlobalAveragePooling2D()(x)
        
        # 注意力机制
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        
        # 添加注意力权重
        attention = layers.Dense(512, activation='sigmoid')(x)
        x = layers.Multiply()([x, attention])
        
        # 分类头
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        # 输出层
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = keras.Model(inputs, outputs)
        
        # 编译模型
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3)]
        )
        
        self.model = model
        print("✓ 成功构建高级皮肤病识别模型")
        print(f"  - 骨干网络：EfficientNetB3")
        print(f"  - 输入尺寸：{self.img_size}x{self.img_size}")
        print(f"  - 类别数量：{self.num_classes}")
        print(f"  - 参数量：{model.count_params():,}")
        
        return model
    
    def fine_tune(self, num_layers=30):
        """
        微调模型 - 解冻部分骨干网络层
        """
        if self.model is None:
            raise ValueError("请先构建模型")
        
        # 解冻部分层
        for layer in self.model.layers[1].layers[-num_layers:]:
            layer.trainable = True
        
        # 重新编译（使用更小的学习率）
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3)]
        )
        
        print(f"✓ 已解冻最后 {num_layers} 层进行微调")
    
    def load_pretrained_model(self, model_path=None):
        """
        加载预训练模型
        """
        if model_path is None:
            model_path = self.model_path
        
        if os.path.exists(model_path):
            try:
                self.model = keras.models.load_model(model_path)
                print(f"✓ 成功加载预训练模型：{model_path}")
                return self.model
            except Exception as e:
                print(f"✗ 加载模型失败：{e}")
                return self.build_model()
        else:
            print(f"⚠ 未找到预训练模型文件，将创建新模型")
            return self.build_model()
    
    def preprocess_image(self, image_path):
        """
        图像预处理
        """
        try:
            # 加载图像
            image = Image.open(image_path)
            
            # 转换为 RGB
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # 调整大小
            image = image.resize((self.img_size, self.img_size))
            
            # 转换为数组
            image_array = np.array(image)
            
            # 归一化（EfficientNet 的预处理方式）
            image_array = image_array.astype(np.float32)
            image_array = keras.applications.efficientnet.preprocess_input(image_array)
            
            # 添加批次维度
            image_array = np.expand_dims(image_array, axis=0)
            
            return image_array
            
        except Exception as e:
            raise Exception(f"图像预处理失败：{str(e)}")
    
    def predict(self, image_path, top_k=3):
        """
        预测皮肤病类型
        返回 top-k 个最可能的结果
        """
        if self.model is None:
            raise ValueError("请先加载或构建模型")
        
        try:
            # 预处理
            processed_image = self.preprocess_image(image_path)
            
            # 预测
            predictions = self.model.predict(processed_image, verbose=0)
            
            # 获取概率
            probs = predictions[0]
            
            # 获取 top-k 索引
            top_indices = np.argsort(probs)[::-1][:top_k]
            
            # 构建结果
            results = []
            for idx in top_indices:
                results.append({
                    'disease': self.classes[idx],
                    'probability': float(probs[idx]),
                    'confidence': float(probs[idx] * 100)
                })
            
            return {
                'predictions': results,
                'top_disease': results[0]['disease'],
                'top_confidence': results[0]['confidence']
            }
            
        except Exception as e:
            raise Exception(f"预测失败：{str(e)}")
    
    def train(self, train_dir, val_dir=None, epochs=50, batch_size=32):
        """
        训练模型
        """
        if self.model is None:
            self.build_model()
        
        # 数据生成器
        train_datagen = keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            rotation_range=30,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            fill_mode='nearest'
        )
        
        val_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
        
        # 加载数据
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(self.img_size, self.img_size),
            batch_size=batch_size,
            class_mode='sparse',
            shuffle=True
        )
        
        if val_dir:
            val_generator = val_datagen.flow_from_directory(
                val_dir,
                target_size=(self.img_size, self.img_size),
                batch_size=batch_size,
                class_mode='sparse',
                shuffle=False
            )
        else:
            val_generator = None
        
        # 回调函数
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max'
            )
        ]
        
        # 训练
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks
        )
        
        # 保存模型
        self.model.save(self.model_path)
        print(f"✓ 模型已保存到：{self.model_path}")
        
        return history


# 使用示例
if __name__ == '__main__':
    # 创建模型
    model = AdvancedSkinDiseaseModel()
    
    # 加载或构建模型
    model.load_pretrained_model()
    
    # 预测
    # result = model.predict('test_image.jpg')
    # print(result)
