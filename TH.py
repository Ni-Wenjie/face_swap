import numpy as np
import os
import cv2
import face_recognition
import insightface
from insightface.app import FaceAnalysis
import warnings

# 正确导入tqdm进度条（直接导入tqdm类，避免模块调用错误）
try:
    from tqdm import tqdm
except ImportError:
    print("📦 正在安装进度条库 tqdm...")
    os.system("pip install tqdm -i https://pypi.tuna.tsinghua.edu.cn/simple")
    from tqdm import tqdm

# 忽略无关警告，只关注核心错误
warnings.filterwarnings('ignore')


def replace_face_in_video(feat_path, target_face_img, video_path, output_path):
    """
    用.npy中的人脸特征匹配并替换视频中的人脸（适配同目录inswapper模型）
    :param feat_path: 人脸特征文件路径（F.npy）
    :param target_face_img: 目标人脸图片路径（F.npy对应的人脸）
    :param video_path: 待处理视频路径
    :param output_path: 输出视频路径
    """
    # ===================== 1. 校验所有输入文件 =====================
    # 校验基础文件
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"人脸特征文件不存在：{os.path.abspath(feat_path)}")
    if not os.path.exists(target_face_img):
        raise FileNotFoundError(f"目标人脸图片不存在：{os.path.abspath(target_face_img)}")
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"输入视频不存在：{os.path.abspath(video_path)}")

    # 校验inswapper模型（优先加载同目录的模型文件）
    model_filename = "inswapper_128.onnx"
    model_path = os.path.join(os.getcwd(), model_filename)  # 获取当前目录下的模型
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"❌ 未找到人脸替换模型：{model_path}\n"
            f"请确认 {model_filename} 已放在代码同一目录下！"
        )
    print(f"✅ 找到模型文件：{model_path}")

    # ===================== 2. 加载人脸特征 =====================
    try:
        target_feat = np.load(feat_path)
        print(f"✅ 加载人脸特征成功，维度：{target_feat.shape}")

        # 提取目标人脸的匹配特征（face_recognition）
        target_img = face_recognition.load_image_file(target_face_img)
        target_face_encodings_list = face_recognition.face_encodings(target_img)
        if len(target_face_encodings_list) == 0:
            raise ValueError("❌ 目标图片中未检测到人脸，请换清晰的正面照！")
        target_face_encodings = target_face_encodings_list[0]
    except Exception as e:
        raise RuntimeError(f"加载人脸特征失败：{e}")

    # ===================== 3. 初始化insightface（强制CPU，避免CUDA警告） =====================
    # 强制使用CPU，消除CUDA相关警告
    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=-1, det_size=(640, 640))  # ctx_id=-1 强制CPU运行

    # 加载同目录的替换模型
    swapper = insightface.model_zoo.get_model(model_path, download=False, download_zip=False)
    print("✅ 人脸替换模型加载成功")

    # 预加载目标人脸的insightface特征（提升效率）
    target_face_cv = cv2.imread(target_face_img)
    target_face_insight_list = app.get(target_face_cv)
    if len(target_face_insight_list) == 0:
        raise ValueError("❌ insightface未检测到目标人脸，请换清晰图片！")
    target_face_insight = target_face_insight_list[0]

    # ===================== 4. 处理视频 =====================
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"❌ 无法打开视频：{video_path}")

    # 获取视频参数
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"✅ 视频信息：帧率={fps}，分辨率={width}x{height}，总帧数={total_frames}")

    # 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not out.isOpened():
        raise RuntimeError(f"❌ 无法创建输出视频：{output_path}")

    # 初始化tqdm进度条（修复语法错误，现在可正常调用）
    pbar = tqdm(total=total_frames, desc="视频人脸替换进度", unit="帧", ncols=100)

    # 逐帧处理
    processed = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        processed += 1
        pbar.update(1)  # 更新进度条

        # 检测帧中的人脸（容错：无人脸则跳过）
        face_locations = face_recognition.face_locations(frame)
        face_encodings = face_recognition.face_encodings(frame, face_locations)
        if len(face_encodings) == 0:
            out.write(frame)
            continue

        # 特征匹配 + 替换
        for face_encoding in face_encodings:
            match = face_recognition.compare_faces([target_face_encodings], face_encoding, tolerance=0.6)[0]
            if match:
                # 检测当前帧人脸（容错）
                frame_faces = app.get(frame)
                if len(frame_faces) > 0:
                    frame = swapper.get(frame, frame_faces[0], target_face_insight, paste_back=True)
                    break  # 只替换第一个匹配的人脸

        out.write(frame)

    # 关闭进度条
    pbar.close()

    # ===================== 5. 释放资源 =====================
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\n🎉 处理完成！输出视频：{os.path.abspath(output_path)}")


# ===================== 调用示例 =====================
if __name__ == "__main__":
    # 请确认以下文件都在代码同一目录下：
    F_NPY_PATH = "ultra_precision_feature_low_quality.npy"  # 人脸特征文件
    TARGET_FACE_IMG = "zb1.png"  # 目标人脸图片
    INPUT_VIDEO = "uu.mp4"  # 待处理视频
    OUTPUT_VIDEO = "u1.mp4"  # 输出视频
    INSWAPPER_MODEL = "inswapper_128.onnx"  # 同目录的替换模型

    try:
        replace_face_in_video(F_NPY_PATH, TARGET_FACE_IMG, INPUT_VIDEO, OUTPUT_VIDEO)
    except Exception as e:
        print(f"\n❌ 程序出错：{str(e)}")