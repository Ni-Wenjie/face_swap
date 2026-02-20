import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import os
from typing import Dict, Optional

# 修复中文字体（Windows系统）
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams['axes.unicode_minus'] = False


class UltraPrecisionImageFaceExtractor:
    def __init__(self):
        """初始化高精度图片人脸特征提取器"""
        # 模型路径（保持你的原有路径）
        model_dir = r"C:\Users\29981\.insightface\models\antelopev2"

        # 检查模型文件
        required_files = ["scrfd_10g_bnkps.onnx", "glintr100.onnx", "2d106det.onnx"]
        missing_files = [f for f in required_files if not os.path.exists(os.path.join(model_dir, f))]
        if missing_files:
            raise FileNotFoundError(f"缺少模型文件：{missing_files}，请检查解压是否完整")

        # 初始化高精度人脸分析器
        self.app = FaceAnalysis(
            name='antelopev2',
            root=r"C:\Users\29981\.insightface",
            providers=['CPUExecutionProvider']
        )
        # 高精度检测配置（适配单图片）
        self.app.prepare(
            ctx_id=0,
            det_size=(1024, 1024),  # 最大检测尺寸，提升小人脸精度
            det_thresh=0.8  # 高置信度阈值，仅保留清晰人脸
        )

        # 存储最终结果
        self.final_feature: np.ndarray = None  # 最终512维核心特征
        self.face_quality: float = 0.0  # 人脸质量分（0-1）
        self.landmarks: np.ndarray = None  # 106个特征点

    def preprocess_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        图片高精度预处理（超分+锐化+降噪）
        :param image_path: 图片路径
        :return: 增强后的RGB图片
        """
        # 读取图片（支持各种格式）
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图片：{image_path}")

        # 1. 超分辨率放大（提升分辨率，解决人脸小/模糊）
        scale = 2  # 放大2倍，精度拉满
        img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # 2. 自适应锐化（增强人脸细节）
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        img = cv2.filter2D(img, -1, kernel)

        # 3. 亮度/对比度增强（解决过暗/过曝）
        alpha = 1.1  # 对比度
        beta = 10  # 亮度
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        # 4. 降噪（减少压缩噪点）
        img = cv2.fastNlMeansDenoisingColored(img, None, 8, 8, 7, 21)

        # 转换为RGB（insightface要求）
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img_rgb

    def calculate_face_quality(self, face) -> float:
        """计算人脸质量分（综合置信度+姿态+清晰度）"""
        # 1. 检测置信度（权重0.7）
        det_score = min(face.det_score, 1.0)
        # 2. 姿态分：偏航角/俯仰角越小越正（权重0.2）
        pitch, yaw, roll = face.pose if hasattr(face, 'pose') else (0, 0, 0)
        pose_score = 1 - (abs(pitch) + abs(yaw) + abs(roll)) / 180
        pose_score = max(0, pose_score)
        # 3. 清晰度分：特征点方差越大越清晰（权重0.1）
        landmarks = face.landmark_2d_106
        clarity_score = np.var(landmarks) / 1000
        clarity_score = np.clip(clarity_score, 0, 1)

        # 加权质量分
        quality_score = 0.7 * det_score + 0.2 * pose_score + 0.1 * clarity_score
        return quality_score

    def extract_face_feature(self, image_path: str, quality_threshold: float = 0.7) -> Dict:
        """
        高精度提取单图片人脸特征
        :param image_path: 图片路径
        :param quality_threshold: 人脸质量阈值
        :return: 提取结果字典
        """
        # 1. 图片预处理
        img_rgb = self.preprocess_image(image_path)

        # 2. 多尺度检测（确保检测到最高质量人脸）
        det_sizes = [(640, 640), (800, 800), (1024, 1024)]
        best_face = None
        best_quality = 0.0

        for det_size in det_sizes:
            self.app.det_size = det_size
            faces = self.app.get(img_rgb)
            if faces:
                # 遍历所有人脸，选质量最高的
                for face in faces:
                    quality = self.calculate_face_quality(face)
                    if quality > best_quality:
                        best_quality = quality
                        best_face = face

        # 检查是否检测到高质量人脸
        if best_face is None or best_quality < quality_threshold:
            raise ValueError(
                f"未检测到高质量人脸！\n"
                f"检测到的最高质量分：{best_quality:.3f}（阈值：{quality_threshold}）\n"
                f"建议：降低quality_threshold或检查图片中是否有清晰正脸"
            )

        # 3. 提取核心特征（512维归一化特征）
        face_feature = best_face.normed_embedding  # 512维核心特征
        face_landmarks = best_face.landmark_2d_106  # 106个特征点

        # 4. 特征后处理（标准化，提升稳定性）
        scaler = StandardScaler()
        feature_scaled = scaler.fit_transform(face_feature.reshape(1, -1)).flatten()

        # 保存结果
        self.final_feature = feature_scaled
        self.face_quality = best_quality
        self.landmarks = face_landmarks

        # 构建返回结果
        result = {
            "512d_feature": feature_scaled,  # 最终512维高精度特征
            "face_quality_score": best_quality,  # 人脸质量分
            "landmarks_106": face_landmarks,  # 106个特征点
            "det_confidence": best_face.det_score,  # 检测置信度
            "pose": best_face.pose if hasattr(best_face, 'pose') else (0, 0, 0)  # 姿态角
        }

        print(f"=== 单图片人脸特征提取完成 ===")
        print(f"人脸质量分：{best_quality:.3f}")
        print(f"检测置信度：{best_face.det_score:.3f}")
        print(f"姿态角（俯仰/偏航/翻滚）：{result['pose']}")
        print(f"512维特征前10维：{feature_scaled[:10]}")
        return result

    def visualize_landmarks(self, image_path: str, save_path: str = "face_landmarks.jpg"):
        """
        可视化106个人脸特征点
        :param image_path: 原始图片路径
        :param save_path: 保存路径
        """
        if self.landmarks is None:
            raise ValueError("请先执行extract_face_feature提取特征")

        # 读取原始图片
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 绘制106个特征点
        plt.figure(figsize=(12, 9))
        plt.imshow(img)

        # 特征点分组
        contour_idx = list(range(0, 68))  # 面部轮廓
        eye_idx = list(range(68, 86))  # 眼睛
        nose_idx = list(range(86, 96))  # 鼻子
        mouth_idx = list(range(96, 106))  # 嘴巴

        # 绘制不同部位（区分颜色）
        plt.scatter(self.landmarks[contour_idx, 0], self.landmarks[contour_idx, 1], c='#1f77b4', s=8, label='面部轮廓')
        plt.scatter(self.landmarks[eye_idx, 0], self.landmarks[eye_idx, 1], c='#d62728', s=12, label='眼睛')
        plt.scatter(self.landmarks[nose_idx, 0], self.landmarks[nose_idx, 1], c='#2ca02c', s=12, label='鼻子')
        plt.scatter(self.landmarks[mouth_idx, 0], self.landmarks[mouth_idx, 1], c='#ff7f0e', s=12, label='嘴巴')

        plt.axis('off')
        plt.title(f'高精度人脸106特征点可视化（质量分：{self.face_quality:.3f}）', fontsize=14)
        plt.legend(loc='upper right', fontsize=10)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"特征点可视化图已保存：{save_path}")

    def save_feature(self, save_path: str = "ultra_precision_face_feature.npy"):
        """
        保存512维高精度特征
        :param save_path: 保存路径（.npy格式）
        """
        if self.final_feature is None:
            raise ValueError("请先执行extract_face_feature提取特征")

        np.save(save_path, self.final_feature)
        print(f"512维高精度特征已保存：{save_path}")

        # 可选：保存特征为txt（方便查看）
        txt_path = save_path.replace('.npy', '.txt')
        np.savetxt(txt_path, self.final_feature, fmt='%.6f')
        print(f"特征文本文件已保存：{txt_path}")


# ------------------- 示例使用（仅需修改图片路径） -------------------
if __name__ == "__main__":
    # 初始化提取器
    try:
        extractor = UltraPrecisionImageFaceExtractor()
    except FileNotFoundError as e:
        print(f"初始化失败：{e}")
        print("请确认antelopev2模型文件完整且路径正确")
        exit(1)

    # 配置参数（仅需修改图片路径）
    IMAGE_PATH = r"C:\Users\29981\Desktop\ASD\zb1.png"  # 你的图片路径
    QUALITY_THRESHOLD = 0.7  # 质量阈值（低质量图片可降为0.5）

    # 1. 高精度提取人脸特征
    try:
        extract_result = extractor.extract_face_feature(
            image_path=IMAGE_PATH,
            quality_threshold=QUALITY_THRESHOLD
        )
    except Exception as e:
        print(f"特征提取失败：{e}")
        exit(1)

    # 2. 可视化106个特征点
    extractor.visualize_landmarks(IMAGE_PATH)

    # 3. 保存512维高精度特征（核心输出）
    extractor.save_feature()

    print("\n=== 所有任务完成 ===")
    print(f"核心文件：ultra_precision_face_feature.npy（512维特征）")
    print(f"可视化文件：face_landmarks.jpg")