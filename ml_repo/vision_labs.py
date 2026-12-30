"""카메라 없이 재현 가능한 기초 머신비전 실습 01~09를 제공하는 모듈입니다.

합성 판 이미지와 OpenCV 함수를 사용해 영상 형식, 이진화, 윤곽선, 템플릿,
특징점 매칭, 분할, 색상 검사, 차이 검사와 간단한 평가 지표를 순서대로 설명합니다.
각 실습은 지정된 출력 폴더에 이미지, CSV 또는 JSON을 만들며 실제 장비나 사전 학습 모델을 요구하지 않습니다.
노트북에서는 main(["all"] 또는 실습 번호)을 직접 호출하면 되고, 스크립트에서는 lab 위치 인자로 선택합니다.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2  # OpenCV 영상 생성, 변환, 이진화, 윤곽선, 특징점과 분할 연산을 담당합니다.
import numpy as np  # 이미지 배열과 픽셀 연산, 난수 생성 및 통계 형태의 배열 처리를 담당합니다.

# ROOT는 이 .py 또는 노트북의 파일 위치가 아닌 실제 실습 폴더를 기준으로 기본 출력 경로를 계산합니다.
ROOT = Path(__file__).resolve().parent


def save_image(path, image):
    """NumPy 배열을 확장자에 맞는 이미지 파일로 저장합니다.

    매개변수:
        path (pathlib.Path): 저장할 파일 경로입니다. 부모 폴더가 없으면 함께 만듭니다.
        image (numpy.ndarray): OpenCV가 인코딩할 수 있는 컬러 또는 흑백 배열입니다.

    반환값은 없습니다. 경로의 확장자(.png 등)를 cv2.imencode에 전달해 인코딩하며,
    인코딩 실패 또는 파일 쓰기 실패는 OSError로 보고합니다.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"이미지 인코딩 실패: {path}")
    path.write_bytes(encoded.tobytes())


def load_image(path):
    """파일 시스템에서 컬러 이미지를 읽어 NumPy 배열로 반환합니다.

    cv2.imread 대신 imdecode와 np.frombuffer를 사용하므로 한글 경로를 포함한
    Windows 경로를 바이트 변환 문제 없이 처리할 수 있습니다.

    매개변수:
        path (pathlib.Path | str): 읽을 이미지 경로입니다.

    반환값:
        numpy.ndarray: BGR 컬러 배열입니다.

    예외:
        파일이 없으면 FileNotFoundError, 디코딩할 수 없으면 ValueError가 발생합니다.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"이미지가 없습니다: {path}")
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {path}")
    return image


def make_plate(defect=False):
    """설명용 정상 또는 불량 판 이미지를 생성합니다.

    매개변수:
        defect (bool): True이면 기준판에 추가 검은 원형 흠집을 넣습니다.

    반환값:
        numpy.ndarray: 크기 (320, 480), 채널 수 3, dtype uint8인 BGR 이미지입니다.

    알고리즘을 변경하지 않고 사각형, 원, 문자와 직선을 그려 합성 검사 예제를 만듭니다.
    """
    image = np.full((320, 480, 3), (35, 40, 45), np.uint8)
    cv2.rectangle(image, (60, 50), (420, 270), (190, 195, 205), -1)
    cv2.rectangle(image, (60, 50), (420, 270), (250, 250, 250), 3)
    for x, y in ((100, 90), (380, 90), (100, 230), (380, 230)):
        cv2.circle(image, (x, y), 13, (50, 50, 50), -1)
        cv2.circle(image, (x, y), 5, (210, 210, 210), -1)
    cv2.putText(
        image, "MV-73", (140, 155), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3
    )
    for i in range(10):
        cv2.rectangle(image, (140 + i * 18, 185), (146 + i * 18, 205), (30, 30, 30), -1)
    if defect:
        cv2.circle(image, (300, 225), 12, (15, 15, 15), -1)
    return image


def save_json(path, data):
    """딕셔너리나 목록을 보기 좋은 UTF-8 JSON 파일로 저장합니다.

    매개변수:
        path (pathlib.Path): 저장할 .json 경로입니다.
        data (dict | list): 직렬화 가능한 데이터입니다.

    반환값은 없습니다. ensure_ascii=False를 사용해 한글을 원문으로 기록합니다.
    """
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def difference_score(reference, image, threshold=25):
    """두 이미지를 회색 변환과 이진화로 비교해 변경 픽셀 수를 계산합니다.

    매개변수:
        reference (numpy.ndarray): 기준 BGR 이미지입니다.
        image (numpy.ndarray): 검사 BGR 이미지입니다.
        threshold (int): 회색 밝기 차이의 이진화 임계값으로 기본값은 25입니다.

    반환값:
        tuple[int, numpy.ndarray]: 열림 연산을 적용한 뒤의 변경 픽셀 수와 255/0 마스크입니다.

    크기가 같지 않으면 픽셀별 absdiff가 잘못 계산되는 것을 막기 위해 ValueError를 발생시킵니다.
    """
    if reference.shape != image.shape:
        raise ValueError("기준 영상과 검사 영상의 크기가 같아야 합니다.")
    # 밝기 차이를 이진화한 뒤 열림 연산으로 작은 잡음을 제거한다.
    diff = cv2.absdiff(
        cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
    )
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return int(cv2.countNonZero(mask)), mask


def run_01(out):
    """기본 영상, 결함 영상, 회색 영상과 관심 영역(ROI)을 저장합니다.

    매개변수:
        out (pathlib.Path): 네 결과 이미지를 저장할 폴더입니다.

    반환값은 없습니다. NumPy 슬라이싱 image[상단:하단, 왼쪽:오른쪽]은
    원본 픽셀을 복사하지 않고 보기만 제공하므로 결과를 저장할 때도 원본 형태를 유지합니다.
    """
    image = make_plate()
    save_image(out / "plate_ok.png", image)
    save_image(out / "plate_defect.png", make_plate(True))
    save_image(out / "gray.png", cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    roi = image[50:270, 60:420]
    save_image(out / "roi.png", roi)
    print(f"01: image={image.shape}, roi={roi.shape}, dtype={image.dtype}")


def run_02(out):
    """Otsu 이진화와 열림/닫힘 형태학 연산을 적용한 결과를 저장합니다.

    매개변수:
        out (pathlib.Path): binary/opened/closed 이미지를 저장할 폴더입니다.

    반환값은 없습니다. Otsu 임계값은 영상 밝기 분포에서 자동으로 계산되며,
    열림은 작은 밝은 점을 줄이고 닫힘은 작은 어두운 구멍을 메우는 데 사용됩니다.
    """
    gray = cv2.cvtColor(make_plate(True), cv2.COLOR_BGR2GRAY)
    threshold, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    save_image(out / "binary.png", binary)
    save_image(out / "opened.png", cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel))
    save_image(out / "closed.png", cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel))
    print(f"02: Otsu threshold={threshold:.0f}")


def run_03(out):
    """이진 마스크의 외곽선 중 가장 큰 영역을 찾고 사각형 크기를 측정합니다.

    매개변수:
        out (pathlib.Path): contour.png와 measurements.json을 저장할 폴더입니다.

    반환값은 없습니다. 윤곽선이 전혀 없으면 명확한 교육용 오류로 ValueError를 발생시킵니다.
    boundingRect는 외곽선을 감싼 x, y, 너비, 높이를 픽셀 단위로 제공합니다.
    """
    image = make_plate()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("외곽선을 찾지 못했습니다.")
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    result = image.copy()
    cv2.rectangle(result, (x, y), (x + w - 1, y + h - 1), (0, 0, 255), 2)
    save_image(out / "contour.png", result)
    save_json(
        out / "measurements.json",
        {
            "x_px": x,
            "y_px": y,
            "width_px": w,
            "height_px": h,
            "area_px2": cv2.contourArea(contour),
        },
    )
    print(f"03: bounding box={x},{y},{w},{h} pixels")


def run_04(out):
    """템플릿 매칭을 수행하고 네 구멍 위치의 유사도를 개별 검사합니다.

    매개변수:
        out (pathlib.Path): 템플릿, 전체 매칭, 위치별 검사와 JSON을 저장할 폴더입니다.

    반환값은 없습니다. 반복되는 구멍은 전체 최대 점수만으로 어느 구멍인지 확정할 수 없으므로,
    각 중심 주변의 40x40 영역을 별도로 비교하고 점수 0.8 미만을 누락(NG)으로 판정합니다.
    """
    image = make_plate(True)
    reference = make_plate()
    template = reference[73:107, 83:117]
    # 구멍 모양이 반복되므로 전체 영상의 최고 점수만으로 특정 구멍의 존재를 확정할 수 없다.
    response = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(response)
    visual = image.copy()
    h, w = template.shape[:2]
    cv2.rectangle(visual, (x, y), (x + w, y + h), (0, 0, 255), 2)
    save_image(out / "template.png", template)
    save_image(out / "match.png", visual)
    print(f"04: best match={score:.3f} at ({x}, {y}); repeated holes can be ambiguous")
    missing_hole = reference.copy()
    cv2.rectangle(missing_hole, (80, 70), (120, 110), (190, 195, 205), -1)
    inspection = missing_hole.copy()
    holes = []
    # 알려진 각 위치 주변에서 별도로 비교해 누락 후보를 찾는다.
    for center_x, center_y in ((100, 90), (380, 90), (100, 230), (380, 230)):
        x1, y1 = center_x - 20, center_y - 20
        region = missing_hole[y1 : y1 + 40, x1 : x1 + 40]
        response = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, local_score, _, _ = cv2.minMaxLoc(response)
        missing = local_score < 0.8
        holes.append(
            {
                "center": [center_x, center_y],
                "score": float(local_score),
                "decision": "NG" if missing else "OK",
            }
        )
        color = (0, 0, 255) if missing else (0, 180, 0)
        cv2.rectangle(inspection, (x1, y1), (x1 + 40, y1 + 40), color, 2)
    save_image(out / "template_inspection.png", inspection)
    save_json(out / "template_inspection.json", {"threshold": 0.8, "holes": holes})
    print(
        f"04: template inspection flagged {sum(h['decision'] == 'NG' for h in holes)} missing hole(s)"
    )


def run_05(out):
    """회전한 이미지에서 ORB/SIFT 특징점과 비율 검사 매칭을 수행합니다.

    매개변수:
        out (pathlib.Path): 매칭 결과 PNG를 저장할 실습 출력 폴더입니다.

    반환값은 없습니다. SIFT가 없는 구형 OpenCV에서는 RuntimeError를 발생시키고,
    한쪽이라도 특징점 기술자가 없으면 ValueError를 발생시킵니다.
    """

    image = make_plate()
    matrix = cv2.getRotationMatrix2D((240, 160), 5, 0.96)
    transformed = cv2.warpAffine(image, matrix, (480, 320))
    gray1 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(transformed, cv2.COLOR_BGR2GRAY)
    for name in ("ORB", "SIFT"):
        if name == "SIFT" and not hasattr(cv2, "SIFT_create"):
            raise RuntimeError(
                "현재 OpenCV에 SIFT가 없습니다. OpenCV 4.x 설치를 확인하세요."
            )
        detector = cv2.ORB_create(nfeatures=500) if name == "ORB" else cv2.SIFT_create()
        kp1, desc1 = detector.detectAndCompute(gray1, None)
        kp2, desc2 = detector.detectAndCompute(gray2, None)
        if desc1 is None or desc2 is None:
            raise ValueError(f"{name}: 특징점을 찾지 못했습니다.")
        norm = cv2.NORM_HAMMING if name == "ORB" else cv2.NORM_L2
        candidates = cv2.BFMatcher(norm).knnMatch(desc1, desc2, k=2)
        # 최근접 후보가 두 번째 후보보다 충분히 가까운 경우만 남긴다.
        matches = [
            pair[0]
            for pair in candidates
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
        ]
        result = cv2.drawMatches(
            image,
            kp1,
            transformed,
            kp2,
            matches[:40],
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        save_image(out / f"{name.lower()}_matches.png", result)
        print(
            f"05: {name} keypoints={len(kp1)}/{len(kp2)}, ratio-test matches={len(matches)}"
        )


def run_06(out):
    """GrabCut과 MeanShift 분할을 수행하고 전경 마스크를 저장합니다.

    매개변수:
        out (pathlib.Path): 분할 마스크와 전경 이미지를 저장할 폴더입니다.

    반환값은 없습니다. GrabCut은 사각형 초기값을 사용하고, MeanShift 후처리에서
    전경 연결 요소를 찾지 못하면 ValueError가 발생합니다.
    """

    image = make_plate(True)
    mask = np.zeros(image.shape[:2], np.uint8)
    bg = np.zeros((1, 65), np.float64)
    fg = np.zeros((1, 65), np.float64)
    cv2.grabCut(image, mask, (45, 35, 390, 250), bg, fg, 5, cv2.GC_INIT_WITH_RECT)
    # GrabCut의 확정 전경과 추정 전경을 모두 전경 마스크에 포함한다.
    foreground = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)
    save_image(out / "grabcut_mask.png", foreground)
    save_image(
        out / "grabcut_foreground.png", cv2.bitwise_and(image, image, mask=foreground)
    )
    filtered = cv2.pyrMeanShiftFiltering(image, 15, 30)
    _, color_mask = cv2.threshold(
        cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY), 100, 255, cv2.THRESH_BINARY
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(color_mask)
    if count <= 1:
        raise ValueError("MeanShift 후처리에서 전경 영역을 찾지 못했습니다.")
    # 연결 요소 0은 배경이므로 제외하고 가장 큰 전경 영역을 선택한다.
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    meanshift_mask = np.where(labels == largest, 255, 0).astype(np.uint8)
    save_image(out / "meanshift.png", filtered)
    save_image(out / "meanshift_mask.png", meanshift_mask)
    save_image(
        out / "meanshift_foreground.png",
        cv2.bitwise_and(image, image, mask=meanshift_mask),
    )
    print(f"06: GrabCut foreground={cv2.countNonZero(foreground)} pixels")
    print(
        f"06: MeanShift + threshold foreground={cv2.countNonZero(meanshift_mask)} pixels"
    )


def run_07(out):
    """HSV 색상 분할로 빨간 후보 영역을 찾고 단순 사각형을 표시합니다.

    매개변수:
        out (pathlib.Path): 입력 영상, 빨강 마스크와 후보 결과를 저장할 폴더입니다.

    반환값은 없습니다. 이 실습은 표지판 인식이나 문자 판독이 아니라 빨간 후보 영역 추출만 수행하며,
    OpenCV HSV 색상환에서 빨강은 Hue 0 근처와 179 근처 양끝에 있으므로 두 구간을 합칩니다.
    면적이 500 픽셀 이상인 윤곽선만 후보로 셉니다.
    """
    image = np.full((240, 400, 3), 210, np.uint8)
    cv2.circle(image, (110, 110), 60, (0, 0, 220), -1)
    cv2.circle(image, (110, 110), 42, (245, 245, 245), -1)
    cv2.putText(image, "30", (77, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 3)
    cv2.circle(image, (290, 110), 35, (220, 0, 0), -1)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # OpenCV의 HSV 색상환은 빨강이 양 끝에 걸쳐 있어 두 구간을 합친다.
    mask = cv2.inRange(hsv, (0, 100, 80), (10, 255, 255)) | cv2.inRange(
        hsv, (170, 100, 80), (179, 255, 255)
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = image.copy()
    candidates = 0
    for contour in contours:
        if cv2.contourArea(contour) >= 500:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 140, 0), 2)
            candidates += 1
    save_image(out / "sign_input.png", image)
    save_image(out / "red_mask.png", mask)
    save_image(out / "sign_candidates.png", result)
    print(f"07: red candidate regions={candidates}; this is not sign recognition")


def run_08(out):
    """정상 기준판과 불량 합성판의 차이 마스크를 만들고 OK/NG를 판정합니다.

    매개변수:
        out (pathlib.Path): 차이 마스크, 색상 오버레이와 inspection.json을 저장할 폴더입니다.

    반환값은 없습니다. 100개 이상의 변경 픽셀을 NG로 판정하며 검사 마스크가 255인 위치만
    검사 영상 위에 빨간색으로 덧칠합니다.
    """
    reference = make_plate()
    inspected = make_plate(True)
    count, mask = difference_score(reference, inspected)
    visual = inspected.copy()
    visual[mask > 0] = (0, 0, 255)
    save_image(out / "difference_mask.png", mask)
    save_image(out / "defect_overlay.png", visual)
    save_json(
        out / "inspection.json",
        {
            "changed_pixels": count,
            "threshold_pixels": 100,
            "decision": "NG" if count >= 100 else "OK",
        },
    )
    print(f"08: changed pixels={count}; decision={'NG' if count >= 100 else 'OK'}")


def run_09(out):
    """합성 20개 샘플로 분류 지표와 변경 픽셀 점수를 계산합니다.

    매개변수:
        out (pathlib.Path): evaluation.csv와 metrics.json을 저장할 폴더입니다.

    반환값은 없습니다. 홀수 번호를 불량 정답으로 사용하고 고정 시드 난수로 잡음을 넣습니다.
    TP, TN, FP, FN을 계산하며 분모가 0이면 precision 또는 recall은 None입니다.
    """

    reference = make_plate()
    rng = np.random.default_rng(73)
    records = []
    for i in range(20):
        truth = i % 2 == 1
        image = make_plate(truth)
        noise = rng.integers(-3, 4, size=image.shape, dtype=np.int16)
        # 부호 있는 정수에서 잡음을 더하고 범위를 제한해 uint8 오버플로를 피한다.
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        score, _ = difference_score(reference, image)
        records.append(
            {
                "id": i,
                "actual_defect": int(truth),
                "changed_pixels": score,
                "predicted_defect": int(score >= 100),
            }
        )
    with (out / "evaluation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    tp = sum(r["actual_defect"] == 1 and r["predicted_defect"] == 1 for r in records)
    tn = sum(r["actual_defect"] == 0 and r["predicted_defect"] == 0 for r in records)
    fp = sum(r["actual_defect"] == 0 and r["predicted_defect"] == 1 for r in records)
    fn = sum(r["actual_defect"] == 1 and r["predicted_defect"] == 0 for r in records)
    metrics = {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }
    save_json(out / "metrics.json", metrics)
    print(f"09: {metrics}; synthetic examples only, not real-world performance")


LABS = {f"{number:02}": globals()[f"run_{number:02}"] for number in range(1, 10)}


def main(argv=None):
    """실습 번호 또는 all을 선택해 대응 실행 함수를 순서대로 호출합니다.

    매개변수:
        argv (list[str] | None): 선택할 실습 번호와 --output을 포함한 인자 목록입니다.
            None이면 sys.argv를 사용하고, 노트북에서는 main(["all"])처럼 직접 전달합니다.

    반환값은 없습니다. 선택한 실습의 출력 폴더를 만들고 마지막에 전체 결과 폴더를 표시합니다.
    지원하지 않는 번호는 argparse가 유효한 choices에서 검사해 SystemExit 또는 오류를 발생시킵니다.
    """
    parser = argparse.ArgumentParser(description="장비 없이 실행하는 머신비전 실습")
    parser.add_argument("lab", choices=[*LABS, "all"], help="실습 번호 또는 all")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args(argv)
    for name, lab in LABS.items():
        if args.lab in (name, "all"):
            out = args.output / name
            out.mkdir(parents=True, exist_ok=True)
            lab(out)
    print(f"결과 폴더: {args.output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"실습 오류: {error}", file=sys.stderr)
        sys.exit(1)
