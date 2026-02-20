import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
import matplotlib.pyplot as plt
import os

# 中文字体配置
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams['axes.unicode_minus'] = False


class UltraCompatibleHighPrecisionExtractor:
    def __init__(self):
        """初始化：最高精度+极致兼容（适配所有低质量图片）"""
        # 模型路径验证
        model_dir = r"C:\Users\29981\.insightface\models\antelopev2"
        required_files = ["scrfd_10g_bnkps.onnx", "glintr100.onnx", "2d106det.onnx"]
        missing_files = [f for f in required_files if not os.path.exists(os.path.join(model_dir, f))]
        if missing_files:
            raise FileNotFoundError(f"缺少模型文件：{missing_files}")

        # 初始化FaceAnalysis：最高精度模型+最低检测阈值
        self.app = FaceAnalysis(
            name="antelopev2",
            root=r"C:\Users\29981\.insightface",
            providers=["CPUExecutionProvider"]
        )
        # 极致兼容配置：低阈值+中等检测尺寸（平衡精度和兼容性）
        self.app.prepare(
            ctx_id=0,
            det_size=(640, 640),  # 降低检测尺寸，提升低质量图片兼容性
            det_thresh=0.1  # 最低检测阈值，确保能检测到所有人脸
        )

    def ultra_enhance_low_quality_image(self, img_path):
        """
        低质量图片专项增强（解决模糊/暗/小/噪点问题）
        """
        # 读取图片（兼容所有格式）
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"无法读取图片：{img_path}")

        # 1. 安全通道转换（解决灰度/4通道问题）
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif len(img.shape) == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

        # 2. 超分放大（解决人脸小问题）
        scale = 3  # 放大3倍，最大化提升人脸占比
        img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # 3. 重度锐化（解决模糊问题）
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        img = cv2.filter2D(img, -1, kernel)

        # 4. 自适应亮度增强（解决过暗/过曝）
        # 直方图均衡化（对亮度做全局优化）
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        img = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

        # 5. 重度降噪（解决压缩噪点）
        img = cv2.fastNlMeansDenoisingColored(img, None, 15, 15, 8, 25)

        # 转换为RGB（insightface要求）
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def calculate_face_quality_compatible(self, face):
        """
        兼容型人脸质量分计算（适配低质量人脸）
        """
        # 基础检测分（已放宽到0.1）
        det_score = max(face.det_score, 0.1)
        # 姿态分（对侧脸更宽容）
        pitch, yaw, roll = face.pose if hasattr(face, 'pose') else (0, 0, 0)
        pose_score = 1 - (abs(pitch) + abs(yaw) + abs(roll)) / 270  # 放宽到270度
        pose_score = max(0, pose_score)
        # 综合质量分（适配低质量）
        quality = 0.8 * det_score + 0.2 * pose_score
        return quality

    def extract_high_precision_feature(self, img_path, quality_threshold=0.1):
        """
        最高精度特征提取（极致兼容模式）
        :param img_path: 图片路径
        :param quality_threshold: 质量阈值（0.1为最低）
        """
        # 1. 低质量图片专项增强
        img_rgb = self.ultra_enhance_low_quality_image(img_path)

        # 2. 多尺度检测（确保找到最优人脸）
        det_sizes = [(480, 480), (640, 640), (800, 800)]
        best_face = None
        best_quality = 0.0

        for det_size in det_sizes:
            self.app.det_size = det_size
            faces = self.app.get(img_rgb)
            if faces:
                for face in faces:
                    quality = self.calculate_face_quality_compatible(face)
                    if quality > best_quality:
                        best_quality = quality
                        best_face = face

        # 最终检查（极致兼容）
        if best_face is None:
            raise ValueError("未检测到任何人脸！请检查图片是否包含人脸")
        if best_quality < quality_threshold:
            print(f"⚠️ 警告：人脸质量极低（{best_quality:.3f} < {quality_threshold}），特征精度可能受影响")

        # 3. 提取最高精度512维特征（antelopev2核心特征）
        # normed_embedding是官方标注的最高精度特征
        high_precision_feature = best_face.normed_embedding
        landmarks_106 = best_face.landmark_2d_106  # 106个关键点（最高精度）

        # 4. 特征后处理（提升低质量特征稳定性）
        # 标准化+归一化，确保特征符合工业级使用标准
        feature_scaled = (high_precision_feature - np.mean(high_precision_feature)) / np.std(high_precision_feature)
        feature_normalized = feature_scaled / np.linalg.norm(feature_scaled)

        # 返回结果
        result = {
            "512d_high_precision_feature": feature_normalized,  # 最终最高精度特征
            "face_quality_score": best_quality,  # 质量分
            "det_confidence": best_face.det_score,  # 检测置信度
            "landmarks_106": landmarks_106,  # 106个关键点
            "pose": face.pose if hasattr(face, 'pose') else (0, 0, 0)  # 姿态角
        }

        # 打印提取信息
        print("=== 低质量图片最高精度特征提取完成 ===")
        print(f"人脸质量分：{best_quality:.3f}")
        print(f"检测置信度：{best_face.det_score:.3f}")
        print(f"512维特征前10维：{feature_normalized[:10]}")
        return result

    def visualize_landmarks_compatible(self, img_path, landmarks, save_path="low_quality_landmarks.jpg"):
        """
        可视化低质量人脸的106个关键点
        """
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # 放大图片方便查看
        img = cv2.resize(img, (0, 0), fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        plt.figure(figsize=(12, 9))
        plt.imshow(img)
        # 关键点分组绘制（更清晰）
        contour = landmarks[:68]
        eyes = landmarks[68:86]
        nose = landmarks[86:96]
        mouth = landmarks[96:106]

        plt.scatter(contour[:, 0] / 3, contour[:, 1] / 3, c='#1f77b4', s=4, label='轮廓')  # 除以放大倍数
        plt.scatter(eyes[:, 0] / 3, eyes[:, 1] / 3, c='#d62728', s=6, label='眼睛')
        plt.scatter(nose[:, 0] / 3, nose[:, 1] / 3, c='#2ca02c', s=6, label='鼻子')
        plt.scatter(mouth[:, 0] / 3, mouth[:, 1] / 3, c='#ff7f0e', s=6, label='嘴巴')

        plt.axis('off')
        plt.title(f"低质量人脸106关键点可视化（质量分：{self.calculate_face_quality_compatible}）", fontsize=12)
        plt.legend(loc='upper right', fontsize=8)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ 关键点可视化图已保存：{save_path}")

    def save_feature(self, feature, save_path="ultra_precision_feature_low_quality.npy"):
        """
        保存最高精度512维特征
        """
        np.save(save_path, feature)
        # 同时保存txt格式（方便查看）
        np.savetxt(save_path.replace('.npy', '.txt'), feature, fmt='%.6f')
        print(f"✅ 最高精度512维特征已保存：")
        print(f"   - NPY文件：{save_path}")
        print(f"   - TXT文件：{save_path.replace('.npy', '.txt')}")


# ====================== 主函数（直接运行） ======================
if __name__ == "__main__":
    # 初始化提取器
    try:
        extractor = UltraCompatibleHighPrecisionExtractor()
    except Exception as e:
        print(f"初始化失败：{e}")
        exit(1)

    # 配置参数（仅需修改图片路径）
    IMAGE_PATH = r"C:\Users\29981\Desktop\ASD\zb1.png"  # 你的图片路径
    QUALITY_THRESHOLD = 0.1  # 最低阈值（确保提取成功）

    # 提取特征
    try:
        result = extractor.extract_high_precision_feature(
            img_path=IMAGE_PATH,
            quality_threshold=QUALITY_THRESHOLD
        )
    except Exception as e:
        print(f"特征提取失败：{e}")
        exit(1)

    # 可视化关键点
    extractor.visualize_landmarks_compatible(IMAGE_PATH, result["landmarks_106"])

    # 保存最高精度特征
    extractor.save_feature(result["512d_high_precision_feature"])

    print("\n=== 所有操作完成 ===")
    print("核心文件：ultra_precision_feature_low_quality.npy（512维最高精度特征）")