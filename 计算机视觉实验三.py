from pathlib import Path
import argparse

import cv2
import numpy as np


def resolve_path(value: str, base_dir: Path) -> Path:
    """把相对路径解释为相对于 main.py 所在目录。"""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.absolute()


def read_image(path: Path) -> np.ndarray:
    # Path.read_bytes 由 Python 处理 Windows Unicode 路径，避免 cv2.imread 的路径编码问题。
    try:
        encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"图片文件不存在：{path}") from error
    except OSError as error:
        raise OSError(f"读取图片失败：{path}") from error

    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"文件存在，但 OpenCV 无法解码图片：{path}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"图片不是有效的彩色图像：{path}")
    return image

def get_sift_features(image: np.ndarray, sift) -> tuple[list, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # CLAHE 仅用于特征检测，不改变最终拼接使用的原图。
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    keypoints, descriptors = sift.detectAndCompute(enhanced, None)
    if descriptors is None or len(keypoints) == 0:
        raise RuntimeError("未提取到有效 SIFT 特征，请检查图片纹理和清晰度。")

    return keypoints, np.ascontiguousarray(descriptors, dtype=np.float32)


def ratio_test_matches(
    matcher,
    query_descriptors: np.ndarray,
    train_descriptors: np.ndarray,
    ratio: float,
) -> list:
    """执行 KNN + Lowe 比率测试；跳过不足两个候选项的查询。"""
    pairs = matcher.knnMatch(query_descriptors, train_descriptors, k=2)
    good = []

    for pair in pairs:
        if len(pair) == 2:
            best, second = pair
            if best.distance < ratio * second.distance:
                good.append(best)

    return good


def mutual_matches(
    descriptors1: np.ndarray,
    descriptors2: np.ndarray,
    ratio: float = 0.75,
) -> list:
    index_params = {"algorithm": 1, "trees": 5}  # FLANN KD-tree
    search_params = {"checks": 100}
    matcher = cv2.FlannBasedMatcher(index_params, search_params)

    forward = ratio_test_matches(matcher, descriptors1, descriptors2, ratio)
    reverse = ratio_test_matches(matcher, descriptors2, descriptors1, ratio)

    # 反向索引转换回 (image1 索引, image2 索引)，只保留双向一致的匹配。
    reverse_pairs = {(match.trainIdx, match.queryIdx) for match in reverse}
    matches = [
        match for match in forward
        if (match.queryIdx, match.trainIdx) in reverse_pairs
    ]
    return sorted(matches, key=lambda match: match.distance)


def draw_match_preview(
    image1: np.ndarray,
    keypoints1: list,
    image2: np.ndarray,
    keypoints2: list,
    matches: list,
    max_count: int = 150,
) -> np.ndarray:
    # 限制预览线条数量，避免匹配图过于拥挤；估计单应矩阵仍使用全部匹配。
    preview_matches = matches[:max_count]
    return cv2.drawMatches(
        image1,
        keypoints1,
        image2,
        keypoints2,
        preview_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )


def estimate_homography(
    keypoints1: list,
    keypoints2: list,
    matches: list,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(matches) < 8:
        raise RuntimeError(
            f"双向一致匹配只有 {len(matches)} 个，至少需要 8 个。"
            "请检查两张图片是否有足够的重叠区域。"
        )

    points1 = np.float32(
        [keypoints1[match.queryIdx].pt for match in matches]
    ).reshape(-1, 1, 2)
    points2 = np.float32(
        [keypoints2[match.trainIdx].pt for match in matches]
    ).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(
        points1,
        points2,
        cv2.RANSAC,
        4.0,
        maxIters=10000,
        confidence=0.999,
    )

    if homography is None or inlier_mask is None:
        raise RuntimeError("RANSAC 单应矩阵估计失败。")
    if not np.isfinite(homography).all():
        raise RuntimeError("单应矩阵包含无效数值，停止拼接。")

    inliers = inlier_mask.ravel().astype(bool)
    inlier_count = int(np.count_nonzero(inliers))
    inlier_ratio = inlier_count / len(matches)

    if inlier_count < 10 or inlier_ratio < 0.15:
        raise RuntimeError(
            f"匹配质量不足：RANSAC 内点 {inlier_count}/{len(matches)} "
            f"（{inlier_ratio:.1%}）。请检查匹配图或重新拍摄有更多重叠的图片。"
        )

    return homography, inliers, points1, points2


def estimate_horizontal_translation(
    keypoints1: list,
    keypoints2: list,
    matches: list,
    image_width: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    透视模型不稳定时，按匹配点最集中的水平位移做不缩放拼接。
    这样会保留原始比例，适合作为保守回退。
    """
    if len(matches) < 4:
        raise RuntimeError(
            f"可用匹配只有 {len(matches)} 个，无法估计平移。"
            "请检查两张图片是否有重叠区域。"
        )

    offsets = np.float32([
        keypoints2[match.trainIdx].pt[0] - keypoints1[match.queryIdx].pt[0]
        for match in matches
    ])

    min_shift = 0.05 * image_width
    max_shift = 0.90 * image_width
    candidates = offsets[
        (np.abs(offsets) >= min_shift)
        & (np.abs(offsets) <= max_shift)
    ]
    if len(candidates) < 4:
        candidates = offsets

    radius = max(20.0, 0.04 * image_width)
    best_cluster = np.array([], dtype=np.float32)
    for center in candidates:
        cluster = candidates[np.abs(candidates - center) <= radius]
        if len(cluster) > len(best_cluster):
            best_cluster = cluster

    if len(best_cluster) < 4:
        dx = int(round(float(np.median(candidates))))
    else:
        dx = int(round(float(np.median(best_cluster))))

    inliers = np.abs(offsets - dx) <= radius
    if int(np.count_nonzero(inliers)) < 4:
        inliers = np.ones(len(matches), dtype=bool)

    # 只平移，不缩放、不做透视拉伸；上下边缘保持齐平。
    transform = np.array(
        [[1.0, 0.0, float(dx)],
         [0.0, 1.0, 0.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return transform, inliers, dx

def make_panorama(
    image1: np.ndarray,
    image2: np.ndarray,
    homography: np.ndarray,
    max_canvas_pixels: int = 80_000_000,
    linear_seam: bool = False,
) -> tuple[np.ndarray, int]:
    """
    homography 将 image1 坐标映射到 image2 坐标。
    把两张图片的变换后边界并入同一画布，再以距离变换权重做羽化融合。
    """
    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]

    corners1 = np.float32(
        [[0, 0], [w1 - 1, 0], [w1 - 1, h1 - 1], [0, h1 - 1]]
    ).reshape(-1, 1, 2)
    corners2 = np.float32(
        [[0, 0], [w2 - 1, 0], [w2 - 1, h2 - 1], [0, h2 - 1]]
    ).reshape(-1, 1, 2)

    denominators = (
        homography[2, 0] * corners1[..., 0]
        + homography[2, 1] * corners1[..., 1]
        + homography[2, 2]
    ).ravel()
    if not np.isfinite(denominators).all() or np.min(denominators) <= 1e-6:
        raise RuntimeError(
            "透视变换在图像范围内接近无穷远，改用不缩放的平移拼接。"
        )

    transformed1 = cv2.perspectiveTransform(corners1, homography)
    if not np.isfinite(transformed1).all():
        raise RuntimeError("图片变换后的角点无效，无法创建拼接画布。")

    all_corners = np.concatenate((transformed1, corners2), axis=0).reshape(-1, 2)
    min_xy = all_corners.min(axis=0)
    max_xy = all_corners.max(axis=0)
    if not np.isfinite(min_xy).all() or not np.isfinite(max_xy).all():
        raise RuntimeError("图片边界包含无效坐标，无法创建拼接画布。")

    # 先在浮点数范围内检查尺寸，避免异常单应矩阵导致整数溢出。
    canvas_width_float = np.ceil(max_xy[0]) - np.floor(min_xy[0]) + 1
    canvas_height_float = np.ceil(max_xy[1]) - np.floor(min_xy[1]) + 1
    if (
        canvas_width_float <= 0
        or canvas_height_float <= 0
        or canvas_width_float > 2.5 * max(w1, w2)
        or canvas_height_float > 2.5 * max(h1, h2)
        or canvas_width_float * canvas_height_float > max_canvas_pixels
    ):
        raise RuntimeError(
            "单应矩阵使画布异常膨胀，已停止拼接以避免整数溢出或占用过多内存。"
            "请检查匹配结果。"
        )

    x_min, y_min = np.floor(min_xy).astype(np.int64)
    x_max, y_max = np.ceil(max_xy).astype(np.int64) + 1
    canvas_width = int(x_max - x_min)
    canvas_height = int(y_max - y_min)

    if canvas_width <= 0 or canvas_height <= 0:
        raise RuntimeError("计算出的画布尺寸无效。")
    if (
        canvas_width > 2.5 * max(w1, w2)
        or canvas_height > 2.5 * max(h1, h2)
        or canvas_width * canvas_height > max_canvas_pixels
    ):
        raise RuntimeError(
            f"单应矩阵使画布异常膨胀（{canvas_width}×{canvas_height}），"
            "已停止拼接以避免占用过多内存。请检查匹配结果。"
        )

    translation = np.array(
        [[1.0, 0.0, -x_min],
         [0.0, 1.0, -y_min],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    transform = translation @ homography
    canvas_size = (canvas_width, canvas_height)

    warped1 = cv2.warpPerspective(
        image1,
        transform,
        canvas_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )

    # image2 作为参考坐标系，直接放在平移后的画布上。
    offset_x = -x_min
    offset_y = -y_min
    if (
        offset_x < 0
        or offset_y < 0
        or offset_x + w2 > canvas_width
        or offset_y + h2 > canvas_height
    ):
        raise RuntimeError("第二张图片超出拼接画布范围。")

    canvas2 = np.zeros_like(warped1)
    canvas2[offset_y:offset_y + h2, offset_x:offset_x + w2] = image2

    source_mask = np.full((h1, w1), 255, dtype=np.uint8)
    mask1 = cv2.warpPerspective(
        source_mask,
        transform,
        canvas_size,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    )
    mask2 = np.zeros((canvas_height, canvas_width), dtype=np.uint8)
    mask2[offset_y:offset_y + h2, offset_x:offset_x + w2] = 255

    valid1 = mask1 > 0
    valid2 = mask2 > 0
    union = valid1 | valid2
    overlap = valid1 & valid2
    overlap_count = int(np.count_nonzero(overlap))

    if overlap_count == 0:
        raise RuntimeError(
            "两张图片在变换后没有重叠区域，请检查匹配图和单应矩阵。"
        )
    if not np.any(union):
        raise RuntimeError("两张图片都没有落入拼接画布，无法生成结果。")

    if linear_seam:
        # 回退平移时，在重叠带中间切换来源，只在窄带内羽化，减少整片重影。
        overlap_x = np.flatnonzero(np.any(overlap, axis=0))
        seam_x = (int(overlap_x[0]) + int(overlap_x[-1])) // 2
        overlap_width = int(overlap_x[-1] - overlap_x[0] + 1)
        feather = max(12, min(80, overlap_width // 20))
        x_coords = np.arange(canvas_width, dtype=np.float32)[None, :]
        weight1_row = np.clip(
            (seam_x + feather / 2 - x_coords) / feather,
            0.0,
            1.0,
        )
        weight1 = np.broadcast_to(
            weight1_row, (canvas_height, canvas_width)
        ).copy()
        weight2 = 1.0 - weight1
        weight1 *= valid1
        weight2 *= valid2
        weight_sum = weight1 + weight2
        weight1 /= np.maximum(weight_sum, 1e-6)
        weight2 /= np.maximum(weight_sum, 1e-6)
    else:
        # 一般透视拼接使用距离变换羽化，减轻接缝。
        distance1 = cv2.distanceTransform(mask1, cv2.DIST_L2, 3)
        distance2 = cv2.distanceTransform(mask2, cv2.DIST_L2, 3)
        weight_sum = distance1 + distance2 + 1e-6
        weight1 = distance1 / weight_sum
        weight2 = distance2 / weight_sum
    blended = (
        warped1.astype(np.float32) * weight1[..., None]
        + canvas2.astype(np.float32) * weight2[..., None]
    )
    panorama = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    # 裁掉画布外侧纯黑区域，保留拼接区域内部的自然边界。
    ys, xs = np.where(union)
    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    panorama = panorama[top:bottom, left:right]

    return panorama, overlap_count


def show_results(images: list[tuple[str, np.ndarray]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("显示结果需要 matplotlib，请在当前 Python 环境中安装 matplotlib。") from error

    for title, image in images:
        display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(14, 8))
        plt.imshow(display_image)
        plt.title(title)
        plt.axis("off")
        plt.tight_layout()

    plt.show()


def choose_image(path: Path, title: str) -> Path:
    """默认图片不存在时，在 PyCharm 运行环境中弹窗选择图片。"""
    if path.is_file():
        return path

    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as error:
        raise FileNotFoundError(
            f"找不到图片：{path}。请把图片放到 main.py 同目录，"
            "或在 PyCharm 的运行参数中指定图片路径。"
        ) from error

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        selected = filedialog.askopenfilename(
            title=title,
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("所有文件", "*.*"),
            ],
        )
    finally:
        root.destroy()

    if not selected:
        raise RuntimeError(f"未选择图片：{title}")
    return Path(selected)

def main() -> None:
    base_dir = Path(__file__).absolute().parent

    parser = argparse.ArgumentParser(
        description="使用 SIFT、双向 FLANN 匹配和 RANSAC 拼接两张图片。"
    )
    parser.add_argument("--image1", default="image1.jpg", help="第一张图片路径")
    parser.add_argument("--image2", default="image2.jpg", help="第二张图片路径")
    args = parser.parse_args()

    image1_path = choose_image(
        resolve_path(args.image1, base_dir),
        "选择第一张拼接图片",
    )
    image2_path = choose_image(
        resolve_path(args.image2, base_dir),
        "选择第二张拼接图片",
    )

    print(f"图片1路径：{image1_path}")
    print(f"图片2路径：{image2_path}")
    image1 = read_image(image1_path)
    image2 = read_image(image2_path)

    if not hasattr(cv2, "SIFT_create"):
        raise RuntimeError(
            "当前 OpenCV 不包含 SIFT_create。请升级 opencv-python 后再运行。"
        )

    sift = cv2.SIFT_create(
        nfeatures=6000,
        contrastThreshold=0.03,
        edgeThreshold=10,
        sigma=1.6,
    )

    keypoints1, descriptors1 = get_sift_features(image1, sift)
    keypoints2, descriptors2 = get_sift_features(image2, sift)

    print(f"图片1尺寸/关键点：{image1.shape[1]}×{image1.shape[0]} / {len(keypoints1)}")
    print(f"图片2尺寸/关键点：{image2.shape[1]}×{image2.shape[0]} / {len(keypoints2)}")

    matches = mutual_matches(descriptors1, descriptors2, ratio=0.75)
    print(f"双向一致匹配：{len(matches)}")

    try:
        homography, inliers, _, _ = estimate_homography(
            keypoints1, keypoints2, matches
        )
        panorama, overlap_count = make_panorama(
            image1, image2, homography
        )
        transform_method = "RANSAC 单应矩阵"
    except RuntimeError as error:
        print(f"透视拼接不稳定，回退到不缩放的水平平移：{error}")
        homography, inliers, dx = estimate_horizontal_translation(
            keypoints1, keypoints2, matches, image1.shape[1]
        )
        panorama, overlap_count = make_panorama(
            image1, image2, homography, linear_seam=True
        )
        transform_method = f"水平平移，dx={dx} 像素，比例保持不变"

    inlier_matches = [
        match for match, is_inlier in zip(matches, inliers) if is_inlier
    ]
    inlier_ratio = len(inlier_matches) / max(1, len(matches))

    match_preview = draw_match_preview(
        image1, keypoints1, image2, keypoints2, matches
    )
    inlier_preview = draw_match_preview(
        image1, keypoints1, image2, keypoints2, inlier_matches
    )

    keypoint_image1 = cv2.drawKeypoints(
        image1,
        keypoints1,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    keypoint_image2 = cv2.drawKeypoints(
        image2,
        keypoints2,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )

    print(f"拼接模型：{transform_method}")
    print(f"RANSAC/位移一致点：{len(inlier_matches)}/{len(matches)} ({inlier_ratio:.1%})")
    print(f"两图重叠像素：{overlap_count}")
    print(f"拼接结果尺寸：{panorama.shape[1]}×{panorama.shape[0]}")
    print("图像结果会直接显示在 PyCharm 中，不会保存到磁盘。")

    show_results(
        [
            ("SIFT Keypoints 1", keypoint_image1),
            ("SIFT Keypoints 2", keypoint_image2),
            ("Mutual FLANN Matches", match_preview),
            ("RANSAC Inlier Matches", inlier_preview),
            ("Final Panorama", panorama),
        ]
    )

if __name__ == "__main__":
    main()











