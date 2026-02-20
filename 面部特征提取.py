import cv2
import insightface
from insightface.app import FaceAnalysis
import numpy as np
import os
import csv
from pathlib import Path

# ------------------- 配置参数 -------------------
# 替换为你的K文件夹路径（绝对路径/相对路径都可以）
K_FOLDER_PATH = "C:\\Users\\29981\\Desktop\\ASD\\K"
# 保存结果的文件夹（自动创建）
OUTPUT_FOLDER = "face_features_results"
# 支持的图片格式
SUPPORTED_FORMATS = [".jpg", ".jpeg", ".png", ".bmp"]


# ------------------- 工具函数 -------------------
def preprocess_image(img):
    """图像预处理：提升非标准图片的特征提取效果"""
    # 1. 去噪（应对模糊/噪点）
    img_denoised = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    # 2. 亮度均衡（应对光照不均）
    img_yuv = cv2.cvtColor(img_denoised, cv2.COLOR_BGR2YUV)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    img_equalized = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    # 3. 对比度增强
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_gray = cv2.cvtColor(img_equalized, cv2.COLOR_BGR2GRAY)
    img_clahe = clahe.apply(img_gray)
    img_final = cv2.cvtColor(img_clahe, cv2.COLOR_GRAY2BGR)
    return img_final


def init_arcface_model():
    """初始化ArcFace模型（只初始化一次，提升批量处理速度）"""
    app = FaceAnalysis(
        name='buffalo_l',
        providers=['CPUExecutionProvider']  # GPU用户改为CUDAExecutionProvider
    )
    # 调优检测参数，适配非标准人脸
    app.prepare(ctx_id=0, det_size=(800, 800), det_thresh=0.3)
    return app


def extract_single_face_feature(app, image_path):
    """提取单张图片的人脸特征"""
    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        return None, f"无法读取图片：{image_path}"

    # 预处理非标准图片
    img_processed = preprocess_image(img)

    # 检测人脸（先试预处理后，再试原图）
    faces = app.get(img_processed)
    if len(faces) == 0:
        faces = app.get(img)
        if len(faces) == 0:
            return None, f"未检测到人脸：{image_path}"

    # 取第一张人脸（若有多张，可扩展为提取多张）
    face = faces[0]
    # 提取核心信息
    feature = face.normed_embedding  # 512维特征向量
    bbox = face.bbox.astype(int).tolist()  # 人脸框
    gender = "女" if face.gender == 0 else "男"
    age = int(face.age) if face.age else "未知"

    return {
        "image_path": image_path,
        "feature": feature,
        "bbox": bbox,
        "gender": gender,
        "age": age,
        "status": "成功"
    }, None


# ------------------- 批量处理主函数 -------------------
def batch_extract_face_features():
    # 1. 创建输出文件夹
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    feature_npz_path = os.path.join(OUTPUT_FOLDER, "face_features.npz")
    csv_log_path = os.path.join(OUTPUT_FOLDER, "extraction_log.csv")

    # 2. 初始化模型（只初始化一次，避免重复加载）
    print("正在加载ArcFace模型...")
    app = init_arcface_model()
    print("模型加载完成，开始处理K文件夹中的图片...\n")

    # 3. 遍历K文件夹中的所有图片
    image_paths = []
    for root, dirs, files in os.walk(K_FOLDER_PATH):
        for file in files:
            if Path(file).suffix.lower() in SUPPORTED_FORMATS:
                image_paths.append(os.path.join(root, file))

    if len(image_paths) == 0:
        print(f"错误：K文件夹 {K_FOLDER_PATH} 中未找到支持的图片格式（{SUPPORTED_FORMATS}）")
        return

    # 4. 批量提取特征
    results = []
    features_dict = {}  # 用于保存特征向量（key:图片路径，value:特征）
    failed_count = 0
    success_count = 0

    # 初始化CSV日志文件
    with open(csv_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "status", "gender", "age", "bbox", "error"])
        writer.writeheader()

        # 逐个处理图片
        for idx, img_path in enumerate(image_paths, 1):
            print(f"处理中 [{idx}/{len(image_paths)}]：{img_path}")
            result, error = extract_single_face_feature(app, img_path)

            if error:
                failed_count += 1
                log_row = {
                    "image_path": img_path,
                    "status": "失败",
                    "gender": "",
                    "age": "",
                    "bbox": "",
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
                    "error": ""
                }
                results.append(result)
                features_dict[result["image_path"]] = result["feature"]
                print(f"  ✅ 提取成功：性别={result['gender']}，年龄={result['age']}\n")

            # 写入CSV日志
            writer.writerow(log_row)

    # 5. 保存特征向量（npz格式，方便后续加载使用）
    np.savez(feature_npz_path, **features_dict)

    # 6. 输出统计结果
    print("=" * 60)
    print(f"批量处理完成！")
    print(f"总图片数：{len(image_paths)}")
    print(f"成功提取：{success_count} 张")
    print(f"提取失败：{failed_count} 张")
    print(f"结果保存路径：")
    print(f"  - 特征向量：{feature_npz_path}")
    print(f"  - 提取日志：{csv_log_path}")
    print("=" * 60)


# ------------------- 加载保存的特征（示例） -------------------
def load_extracted_features():
    """加载保存的特征向量，方便后续比对/分析"""
    feature_npz_path = os.path.join(OUTPUT_FOLDER, "face_features.npz")
    if not os.path.exists(feature_npz_path):
        print("未找到特征文件，请先运行批量提取！")
        return None

    # 加载特征
    features = np.load(feature_npz_path, allow_pickle=True)
    # 示例：遍历所有特征
    for img_path, feature in features.items():
        print(f"图片：{img_path}，特征向量维度：{feature.shape}")

    return features


# ------------------- 运行入口 -------------------
if __name__ == "__main__":
    # 执行批量提取
    batch_extract_face_features()

    # （可选）加载提取后的特征
    # features = load_extracted_features()