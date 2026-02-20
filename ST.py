import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy import stats
import os
from typing import List, Dict, Tuple

# 修复中文字体（Windows系统最优配置）
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


class UltraPrecisionFaceFeatureExtractor:
    def __init__(self):
        """初始化超高精度人脸分析器（含视频预处理，适配低质量视频）"""
        # 手动指定模型目录（保持你的原有路径）
        model_dir = r"C:\Users\29981\.insightface\models\antelopev2"

        # 检查模型文件是否存在
        required_files = ["scrfd_10g_bnkps.onnx", "glintr100.onnx", "2d106det.onnx"]
        missing_files = [f for f in required_files if not os.path.exists(os.path.join(model_dir, f))]
        if missing_files:
            raise FileNotFoundError(f"缺少模型文件：{missing_files}，请检查解压是否完整")

        # 初始化FaceAnalysis，启用高精度配置
        self.app = FaceAnalysis(
            name='antelopev2',
            root=r"C:\Users\29981\.insightface",
            providers=['CPUExecutionProvider']
        )
        # 高精度检测配置：适配低质量视频的宽松阈值+大尺寸检测
        self.app.prepare(
            ctx_id=0,
            det_size=(1024, 1024),  # 最大检测尺寸，提升小人脸检测精度
            det_thresh=0.5  # 极低阈值，确保能检测到人脸
        )

        # 存储原始/筛选/最终特征
        self.raw_features: List[np.ndarray] = []  # 原始512维特征
        self.filtered_features: List[np.ndarray] = []  # 筛选后特征
        self.final_core_feature: np.ndarray = None  # 最终核心特征（唯一表征）
        self.face_landmarks: List[np.ndarray] = []  # 106个特征点列表
        self.frame_indices: List[int] = []  # 对应的帧索引
        self.face_quality_scores: List[float] = []  # 人脸质量分（0-1）

    def safe_preprocess_frame(self, frame: np.ndarray, scale: int = 2) -> np.ndarray:
        """
        安全的视频帧预处理（修复通道异常问题）
        :param frame: 原始帧
        :param scale: 放大倍数
        :return: 增强后的3通道BGR帧
        """
        # 安全检查1：跳过空帧
        if frame is None or frame.size == 0:
            return None

        # 安全检查2：确保是3通道BGR格式
        if len(frame.shape) == 2:  # 灰度帧转3通道
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif len(frame.shape) == 3 and frame.shape[2] == 4:  # 4通道RGBA转3通道
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        elif len(frame.shape) != 3 or frame.shape[2] != 3:  # 其他异常通道
            return None

        try:
            # 1. 超分辨率放大（提升分辨率，解决人脸小问题）
            frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

            # 2. 自适应锐化（去模糊，保留细节）
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])  # 锐化核
            frame = cv2.filter2D(frame, -1, kernel)

            # 3. 简化的亮度增强（避免HSV通道错误）
            # 直接调整亮度/对比度，不拆分通道
            alpha = 1.2  # 对比度增益
            beta = 15  # 亮度增益
            frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)

            # 4. 降噪（减少压缩失真/噪点）
            frame = cv2.fastNlMeansDenoisingColored(frame, None, 8, 8, 7, 21)

            return frame
        except Exception as e:
            print(f"帧预处理警告：{e}，跳过该帧")
            return None

    def calculate_face_quality(self, face) -> float:
        """计算人脸质量分（综合置信度+姿态+清晰度）"""
        # 1. 检测置信度（权重0.7）
        det_score = min(face.det_score, 1.0)
        # 2. 姿态分：偏航角/俯仰角越小，姿态越正（权重0.2）
        pitch, yaw, roll = face.pose if hasattr(face, 'pose') else (0, 0, 0)
        pose_score = 1 - (abs(pitch) + abs(yaw) + abs(roll)) / 180  # 归一化到0-1
        pose_score = max(0, pose_score)
        # 3. 清晰度分：特征点方差越大，人脸越清晰（权重0.1）
        landmarks = face.landmark_2d_106
        clarity_score = np.var(landmarks) / 1000
        clarity_score = np.clip(clarity_score, 0, 1)

        # 加权计算最终质量分
        quality_score = 0.7 * det_score + 0.2 * pose_score + 0.1 * clarity_score
        return quality_score

    def extract_features_from_video(self,
                                    video_path: str,
                                    sample_interval: int = 1,
                                    quality_threshold: float = 0.4,
                                    frame_scale: int = 2,
                                    start_frame: int = 0,
                                    end_frame: int = -1) -> Dict:
        """
        超高精度提取视频人脸特征（修复通道异常，适配极低质量视频）
        :param video_path: 视频路径
        :param sample_interval: 采样间隔（1帧=逐帧采样）
        :param quality_threshold: 质量阈值（0.4适配极低质量视频）
        :param frame_scale: 帧放大倍数（2倍）
        :param start_frame: 起始帧
        :param end_frame: 结束帧（-1表示全部）
        :return: 提取结果字典
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在：{video_path}")

        cap = cv2.VideoCapture(video_path)
        # 强制设置解码器，兼容异常视频
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        end_frame = total_frames if end_frame == -1 else end_frame
        print(f"视频信息：FPS={fps}，总帧数={total_frames}，提取范围：{start_frame}-{end_frame}帧")

        # 清空历史数据
        self.raw_features.clear()
        self.filtered_features.clear()
        self.face_landmarks.clear()
        self.frame_indices.clear()
        self.face_quality_scores.clear()

        # 多尺度检测（应对不同大小/角度的人脸）
        det_sizes = [(640, 640), (800, 800), (1024, 1024)]
        frame_count = 0
        processed_frames = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame_count > end_frame:
                break

            # 跳过起始帧前的内容
            if frame_count < start_frame:
                frame_count += 1
                continue

            # 按间隔采样帧
            if frame_count % sample_interval == 0:
                processed_frames += 1
                # 核心：安全的帧预处理（修复通道异常）
                frame_enhanced = self.safe_preprocess_frame(frame, scale=frame_scale)

                # 跳过预处理失败的帧
                if frame_enhanced is None:
                    frame_count += 1
                    continue

                frame_rgb = cv2.cvtColor(frame_enhanced, cv2.COLOR_BGR2RGB)

                best_face = None
                best_quality = 0

                # 多尺度检测：选质量最高的人脸
                for det_size in det_sizes:
                    self.app.det_size = det_size
                    faces = self.app.get(frame_rgb)
                    if faces:
                        # 遍历所有检测到的人脸，选质量最高的
                        for face in faces:
                            quality = self.calculate_face_quality(face)
                            if quality > best_quality:
                                best_quality = quality
                                best_face = face

                # 保留达标人脸特征（极低阈值适配极低质量视频）
                if best_face and best_quality >= quality_threshold:
                    self.raw_features.append(best_face.normed_embedding)
                    self.face_landmarks.append(best_face.landmark_2d_106)
                    self.frame_indices.append(frame_count)
                    self.face_quality_scores.append(best_quality)

                    # 打印进度
                    if len(self.raw_features) % 5 == 0:  # 每提取5个特征打印一次
                        progress = (frame_count - start_frame) / (end_frame - start_frame) * 100
                        print(f"提取进度：{progress:.1f}%，已提取{len(self.raw_features)}个人脸特征")

            frame_count += 1

        cap.release()

        if not self.raw_features:
            raise ValueError(
                f"未检测到达标人脸！建议：\n"
                f"1. 检查视频是否真的包含人脸\n"
                f"2. 降低quality_threshold（当前{quality_threshold}）\n"
                f"3. 确认视频文件未损坏"
            )

        # ========== 特征提纯 + 异常值剔除 ==========
        features_np = np.array(self.raw_features)
        # 1. 计算每个特征到均值的余弦距离
        mean_feature = np.mean(features_np, axis=0)
        cos_distances = []
        for feat in features_np:
            cos_sim = np.dot(feat, mean_feature) / (np.linalg.norm(feat) * np.linalg.norm(mean_feature))
            cos_distances.append(1 - cos_sim)  # 距离越小越相似

        # 2. 宽松的异常值剔除（适配少量特征）
        q75, q25 = np.percentile(cos_distances, [75, 25])
        iqr = q75 - q25
        upper_bound = q75 + 3.0 * iqr  # 3.0倍四分位距，最大化保留特征
        self.filtered_features = [feat for idx, feat in enumerate(features_np) if cos_distances[idx] <= upper_bound]

        # 3. 生成最终核心特征（均值+中位数融合）
        filtered_np = np.array(self.filtered_features)
        mean_feat = np.mean(filtered_np, axis=0)
        median_feat = np.median(filtered_np, axis=0)
        self.final_core_feature = 0.7 * mean_feat + 0.3 * median_feat  # 加权融合

        # 返回结果
        result = {
            "raw_features": features_np,
            "filtered_features": filtered_np,
            "final_core_feature": self.final_core_feature,
            "landmarks": self.face_landmarks,
            "frame_indices": self.frame_indices,
            "face_quality_scores": self.face_quality_scores,
            "fps": fps,
            "feature_count": {
                "raw": len(self.raw_features),
                "filtered": len(self.filtered_features)
            }
        }
        print(f"\n=== 超高精度特征提取完成 ===")
        print(
            f"处理帧数：{processed_frames} → 原始特征数：{len(self.raw_features)} → 筛选后特征数：{len(self.filtered_features)}")
        print(f"最终核心特征维度：{self.final_core_feature.shape}（512维）")
        return result

    def visualize_landmarks_on_frame(self, video_path: str, frame_idx: int, save_path: str = "landmarks_visualize.jpg"):
        """可视化指定帧的106个人脸特征点（安全版）"""
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            raise ValueError(f"无法读取帧索引{frame_idx}的画面")

        # 安全预处理帧
        frame_enhanced = self.safe_preprocess_frame(frame)
        if frame_enhanced is None:
            frame_enhanced = frame  # 使用原始帧

        frame_rgb = cv2.cvtColor(frame_enhanced, cv2.COLOR_BGR2RGB)
        faces = self.app.get(frame_rgb)

        if not faces:
            raise ValueError("该帧未检测到人脸")

        # 选质量最高的人脸
        face = max(faces, key=lambda x: self.calculate_face_quality(x))
        landmarks = face.landmark_2d_106

        # 绘制特征点
        plt.figure(figsize=(12, 9))
        plt.imshow(cv2.cvtColor(frame_enhanced, cv2.COLOR_BGR2RGB))
        contour_idx = list(range(0, 68))
        eye_idx = list(range(68, 86))
        nose_idx = list(range(86, 96))
        mouth_idx = list(range(96, 106))

        plt.scatter(landmarks[contour_idx, 0], landmarks[contour_idx, 1], c='#1f77b4', s=6, label='面部轮廓')
        plt.scatter(landmarks[eye_idx, 0], landmarks[eye_idx, 1], c='#d62728', s=9, label='眼睛')
        plt.scatter(landmarks[nose_idx, 0], landmarks[nose_idx, 1], c='#2ca02c', s=9, label='鼻子')
        plt.scatter(landmarks[mouth_idx, 0], landmarks[mouth_idx, 1], c='#ff7f0e', s=9, label='嘴巴')

        plt.axis('off')
        plt.title(f'第{frame_idx}帧人脸106个特征点可视化（质量分：{self.calculate_face_quality(face):.3f}）', fontsize=14)
        plt.legend(loc='upper right', fontsize=10)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"特征点可视化图已保存至：{save_path}")

    def visualize_feature_distribution(self, features: np.ndarray, save_path: str = "feature_distribution_2d.jpg",
                                       dim: int = 2):
        """可视化特征分布（颜色关联质量分）"""
        if dim not in [2, 3]:
            raise ValueError("dim只能是2或3")

        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        pca = PCA(n_components=dim)
        features_reduced = pca.fit_transform(features_scaled)

        explained_variance = sum(pca.explained_variance_ratio_)
        print(f"PCA降维方差解释率：{explained_variance:.3f}")

        # 可视化
        fig = plt.figure(figsize=(12, 9))
        quality_scores = self.face_quality_scores[:len(features)]

        if dim == 2:
            ax = fig.add_subplot(111)
            scatter = ax.scatter(features_reduced[:, 0], features_reduced[:, 1],
                                 c=quality_scores, cmap='RdYlGn', s=40, alpha=0.8)
            ax.set_xlabel(f'主成分1（解释方差{pca.explained_variance_ratio_[0]:.3f}）', fontsize=12)
            ax.set_ylabel(f'主成分2（解释方差{pca.explained_variance_ratio_[1]:.3f}）', fontsize=12)
        else:
            ax = fig.add_subplot(111, projection='3d')
            scatter = ax.scatter(features_reduced[:, 0], features_reduced[:, 1], features_reduced[:, 2],
                                 c=quality_scores, cmap='RdYlGn', s=40, alpha=0.8)
            ax.set_xlabel(f'主成分1（解释方差{pca.explained_variance_ratio_[0]:.3f}）', fontsize=12)
            ax.set_ylabel(f'主成分2（解释方差{pca.explained_variance_ratio_[1]:.3f}）', fontsize=12)
            ax.set_zlabel(f'主成分3（解释方差{pca.explained_variance_ratio_[2]:.3f}）', fontsize=12)

        cbar = plt.colorbar(scatter)
        cbar.set_label('人脸质量分（越高越清晰）', fontsize=12)
        plt.title(f'超高精度人脸特征{dim}D分布可视化（方差解释率：{explained_variance:.3f}）', fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"特征分布可视化图已保存至：{save_path}")

    def visualize_feature_similarity(self, features: np.ndarray, save_path: str = "feature_similarity_heatmap.jpg"):
        """可视化特征相似度热力图"""
        # 计算余弦相似度矩阵
        norm_features = features / np.linalg.norm(features, axis=1, keepdims=True)
        similarity_matrix = np.dot(norm_features, norm_features.T)

        # 绘制热力图
        plt.figure(figsize=(14, 12))
        im = plt.imshow(similarity_matrix, cmap='RdYlGn', vmin=0.8, vmax=1.0)

        plt.colorbar(im, label='余弦相似度（1=完全相同）', shrink=0.8)
        plt.xlabel('筛选后特征索引', fontsize=12)
        plt.ylabel('筛选后特征索引', fontsize=12)
        plt.title('超高精度人脸特征相似度热力图', fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"特征相似度热力图已保存至：{save_path}")

    def save_final_core_feature(self, save_path: str = "ultra_precision_face_feature.npy"):
        """保存最终核心特征"""
        if self.final_core_feature is not None:
            np.save(save_path, self.final_core_feature)
            print(f"最终核心特征已保存至：{save_path}（512维）")
        else:
            print("请先执行extract_features_from_video提取特征")


# ------------------- 主函数（开箱即用） -------------------
if __name__ == "__main__":
    # 初始化提取器
    try:
        extractor = UltraPrecisionFaceFeatureExtractor()
    except FileNotFoundError as e:
        print(f"初始化失败：{e}")
        print("请确认：1. 已手动下载antelopev2模型 2. 解压路径正确 3. 模型文件完整")
        exit(1)

    # 配置参数（适配极低质量视频）
    VIDEO_PATH = r"C:\Users\29981\Desktop\ASD\K\m.mp4"  # 你的视频路径
    SAMPLE_INTERVAL = 1  # 逐帧采样（最大化提取特征）
    QUALITY_THRESHOLD = 0.4  # 极低质量阈值
    FRAME_SCALE = 2  # 帧放大倍数
    START_FRAME = 0  # 起始帧
    END_FRAME = -1  # 结束帧

    # 1. 提取特征
    try:
        extract_result = extractor.extract_features_from_video(
            video_path=VIDEO_PATH,
            sample_interval=SAMPLE_INTERVAL,
            quality_threshold=QUALITY_THRESHOLD,
            frame_scale=FRAME_SCALE,
            start_frame=START_FRAME,
            end_frame=END_FRAME
        )
    except Exception as e:
        print(f"特征提取失败：{e}")
        exit(1)

    # 2. 可视化特征点
    if extract_result["frame_indices"]:
        max_quality_idx = np.argmax(extract_result["face_quality_scores"])
        target_frame = extract_result["frame_indices"][max_quality_idx]
        extractor.visualize_landmarks_on_frame(VIDEO_PATH, target_frame)

    # 3. 可视化2D分布
    extractor.visualize_feature_distribution(extract_result["filtered_features"], dim=2)

    # 4. 可视化3D分布
    extractor.visualize_feature_distribution(
        extract_result["filtered_features"],
        save_path="feature_distribution_3d.jpg",
        dim=3
    )

    # 5. 可视化相似度热力图
    extractor.visualize_feature_similarity(extract_result["filtered_features"])

    # 6. 保存核心特征
    extractor.save_final_core_feature()

    print("\n=== 所有任务完成 ===")
    print(f"核心特征文件：ultra_precision_face_feature.npy")
    print(f"可视化文件已保存在代码同目录下")