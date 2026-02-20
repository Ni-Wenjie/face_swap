import cv2
import insightface
from insightface.app import FaceAnalysis
import numpy as np
import os
import csv
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')  # 屏蔽无关警告

# ------------------- 配置参数（精度优先 + 兼容旧版本） -------------------
# 替换为你的K文件夹路径
K_FOLDER_PATH = "C:\\Users\\29981\\Desktop\\ASD\\K"
OUTPUT_FOLDER = "face_features_results_high_precision"
SUPPORTED_FORMATS = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]

# 精度优化参数（兼容旧版本）
DET_SIZE = (1024, 1024)  # 更大的检测尺寸，提升小/模糊人脸检出率
DET_THRESH = 0.4  # 适度提高检测阈值，过滤低质量人脸
SIMILARITY_THRESH = 0.85  # 同人脸特征融合阈值（更高更严格）


# ------------------- 工具函数（精度优化） -------------------
def preprocess_image_high_precision(img):
    """高精度图像预处理：更精细的光照/降噪/锐化"""
    # 1. 多轮去噪（保留细节的同时降噪）
    img_denoised = cv2.fastNlMeansDenoisingColored(img, None, 15, 15, 7, 21)

    # 2. 自适应亮度均衡（避免过曝/欠曝）
    img_yuv = cv2.cvtColor(img_denoised, cv2.COLOR_BGR2YUV)
    # 分块均衡，保留更多细节
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(16, 16))
    img_yuv[:, :, 0] = clahe.apply(img_yuv[:, :, 0])
    img_equalized = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

    # 3. 锐化（提升面部细节）
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    img_sharpened = cv2.filter2D(img_equalized, -1, kernel)

    # 4. 对比度拉伸（扩展像素范围）
    img_norm = cv2.normalize(img_sharpened, None, 0, 255, cv2.NORM_MINMAX)

    return img_norm


def init_arcface_model_high_precision():
    """初始化高精度ArcFace模型（兼容旧版本InsightFace）"""
    # 1. 选择精度更高的模型配置
    app = FaceAnalysis(
        name='buffalo_l',  # buffalo_l是InsightFace中精度最高的模型
        providers=['CPUExecutionProvider'],
        allowed_modules=['detection', 'recognition', 'landmark']  # 加载所有核心模块
    )
    # 2. 精度优先的初始化参数（移除不兼容的det_max_num）
    app.prepare(
        ctx_id=0,
        det_size=DET_SIZE,  # 更大的检测尺寸（兼容所有版本）
        det_thresh=DET_THRESH,  # 过滤低置信度人脸（兼容所有版本）
        # 移除det_max_num和rec_thresh，旧版本不支持
    )
    return app


def calculate_cosine_similarity(feat1, feat2):
    """计算余弦相似度（高精度比对核心）"""
    return np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2))


def fuse_same_face_features(features):
    """融合同一张图中同一个人的多个特征（提升精度）"""
    if len(features) == 0:
        return None
    if len(features) == 1:
        return features[0]

    # 聚类融合：只保留相似度高于阈值的特征
    fused_feat = features[0]
    for feat in features[1:]:
        sim = calculate_cosine_similarity(fused_feat, feat)
        if sim >= SIMILARITY_THRESH:
            # 加权融合，提升稳定性
            fused_feat = (fused_feat + feat) / 2
    return fused_feat


def extract_single_face_feature_high_precision(app, image_path):
    """高精度单张图片特征提取"""
    # 1. 读取图片（以最高精度读取）
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None, f"无法读取图片：{image_path}"

    # 2. 处理透明通道（PNG等）
    if len(img.shape) == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # 3. 多版本预处理（提升鲁棒性）
    img_processed1 = preprocess_image_high_precision(img)
    img_processed2 = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    img_processed2 = cv2.cvtColor(img_processed2, cv2.COLOR_GRAY2BGR)

    # 4. 多轮检测（确保不遗漏高质量人脸）
    all_faces = []
    for img_input in [img_processed1, img_processed2, img]:
        faces = app.get(img_input)
        if len(faces) > 0:
            # 过滤低质量人脸（按置信度排序）
            faces = sorted(faces, key=lambda x: x.det_score, reverse=True)
            all_faces.extend(faces)

    if len(all_faces) == 0:
        return None, f"未检测到有效人脸：{image_path}"

    # 5. 提取所有人脸的特征并去重融合
    face_features = []
    for face in all_faces:
        if face.det_score >= DET_THRESH:  # 只保留高置信度人脸
            face_features.append(face.normed_embedding)

    if len(face_features) == 0:
        return None, f"无高置信度人脸：{image_path}"

    # 6. 融合特征（提升单图特征稳定性）
    fused_feature = fuse_same_face_features(face_features)
    # 取最优人脸的辅助信息
    best_face = all_faces[0]
    bbox = best_face.bbox.astype(int).tolist()
    gender = "女" if best_face.gender == 0 else "男"
    age = int(best_face.age) if best_face.age and best_face.age > 0 else "未知"
    det_score = round(best_face.det_score, 4)  # 人脸检测置信度

    return {
        "image_path": image_path,
        "feature": fused_feature,
        "bbox": bbox,
        "gender": gender,
        "age": age,
        "det_score": det_score,  # 新增：检测置信度（越高越准）
        "status": "成功"
    }, None


# ------------------- 批量处理主函数（精度优先） -------------------
def batch_extract_face_features_high_precision():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    feature_npz_path = os.path.join(OUTPUT_FOLDER, "face_features_high_precision.npz")
    csv_log_path = os.path.join(OUTPUT_FOLDER, "extraction_log_high_precision.csv")

    print("正在加载高精度ArcFace模型（buffalo_l）...")
    app = init_arcface_model_high_precision()
    print("模型加载完成，开始高精度特征提取...\n")

    # 遍历图片（包含子文件夹，按文件大小过滤小图）
    image_paths = []
    for root, dirs, files in os.walk(K_FOLDER_PATH):
        for file in files:
            if Path(file).suffix.lower() in SUPPORTED_FORMATS:
                img_path = os.path.join(root, file)
                # 过滤过小的图片（避免低分辨率）
                if os.path.getsize(img_path) > 10 * 1024:  # 大于10KB
                    image_paths.append(img_path)

    if len(image_paths) == 0:
        print(f"错误：K文件夹 {K_FOLDER_PATH} 中未找到有效图片（>10KB，格式：{SUPPORTED_FORMATS}）")
        return

    # 批量提取
    features_dict = {}
    failed_count = 0
    success_count = 0

    # 初始化CSV（新增检测置信度列）
    with open(csv_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "status", "gender", "age", "bbox", "det_score", "error"])
        writer.writeheader()

        for idx, img_path in enumerate(image_paths, 1):
            print(f"高精度处理中 [{idx}/{len(image_paths)}]：{img_path}")
            result, error = extract_single_face_feature_high_precision(app, img_path)

            if error:
                failed_count += 1
                log_row = {
                    "image_path": img_path,
                    "status": "失败",
                    "gender": "",
                    "age": "",
                    "bbox": "",
                    "det_score": "",
                    "error": error
                }
                print(f"  ❌ {error}\n")
            else:
                success_count += 1
                log_row = {
                    "image_path": result["image_path"],
                    "status": result["status"],
                    "gender": result["gender"],
                    "age": result["age"],
                    "bbox": str(result["bbox"]),
                    "det_score": result["det_score"],
                    "error": ""
                }
                features_dict[result["image_path"]] = result["feature"]
                print(f"  ✅ 提取成功：性别={result['gender']}，年龄={result['age']}，检测置信度={result['det_score']}\n")

            writer.writerow(log_row)

    # 保存特征（压缩保存，提高读取精度）
    np.savez_compressed(feature_npz_path, **features_dict)

    # 输出统计
    print("=" * 70)
    print(f"高精度批量提取完成！")
    print(f"总有效图片数：{len(image_paths)}")
    print(f"成功提取：{success_count} 张（检测置信度≥{DET_THRESH}）")
    print(f"提取失败：{failed_count} 张")
    print(f"结果保存路径：")
    print(f"  - 高精度特征向量：{feature_npz_path}（压缩格式）")
    print(f"  - 提取日志（含置信度）：{csv_log_path}")
    print(f"  - 建议：det_score<0.8的特征谨慎使用")
    print("=" * 70)


# ------------------- 高精度特征加载与比对 -------------------
def load_and_compare_features_high_precision(img_path1, img_path2):
    """高精度特征比对（适配优化后的特征）"""
    feature_npz_path = os.path.join(OUTPUT_FOLDER, "face_features_high_precision.npz")
    if not os.path.exists(feature_npz_path):
        print("未找到高精度特征文件，请先运行批量提取！")
        return None

    features = np.load(feature_npz_path, allow_pickle=True)
    if img_path1 not in features or img_path2 not in features:
        print("图片特征不存在！")
        return None

    feat1 = features[img_path1]
    feat2 = features[img_path2]
    # 高精度余弦相似度计算（修正归一化）
    feat1 = feat1 / np.linalg.norm(feat1)
    feat2 = feat2 / np.linalg.norm(feat2)
    similarity = np.dot(feat1, feat2)

    print(f"\n【高精度比对结果】")
    print(f"图片1：{img_path1}")
    print(f"图片2：{img_path2}")
    print(f"余弦相似度：{similarity:.6f}")
    if similarity >= SIMILARITY_THRESH:
        print(f"判定：是同一个人（阈值={SIMILARITY_THRESH}）")
    else:
        print(f"判定：不是同一个人（阈值={SIMILARITY_THRESH}）")
    return similarity


# ------------------- 运行入口 -------------------
if __name__ == "__main__":
    # 执行高精度批量提取
    batch_extract_face_features_high_precision()

    # （可选）高精度比对示例
    # load_and_compare_features_high_precision(
    #     "C:\\Users\\29981\\Desktop\\ASD\\K\\face1.jpg",
    #     "C:\\Users\\29981\\Desktop\\ASD\\K\\face2.jpg"
    # )