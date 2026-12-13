#!/usr/bin/env python3
"""Цензурирование найденных лиц на изображениях и видео."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np


IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpeg", ".mpg"}
DEFAULT_FPS = 25.0  # Частота кадров для файлов, в которых FPS не задан.
PROGRESS_INTERVAL = 100  # Интервал редких сообщений о ходе обработки видео.
HAAR_SCALE_FACTOR = 1.1  # Шаг масштабирования каскада Хаара.
HAAR_MIN_NEIGHBORS = 5  # Порог подтверждения найденной области лица.
HAAR_MIN_SIZE = (30, 30)  # Отсекаем слишком маленькие области.
MP_MIN_CONFIDENCE = 0.5  # Минимальная уверенность MediaPipe.
MP_FACE_MODEL_NAME = "blaze_face_short_range.tflite"  # Модель BlazeFace (ближний план).
MP_FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/" + MP_FACE_MODEL_NAME
)
DEFAULT_SMOOTH = 0.2  # Время сглаживания по умолчанию (в секундах).
DEFAULT_CENSOR = "black"  # Тип цензуры по умолчанию.
CENSOR_MODES = ("black", "blur", "pixelate")  # Доступные типы цензуры.
BLUR_KERNEL_RATIO = 0.4  # Размер ядра блюра относительно меньшей стороны лица.
MAX_BLUR_KERNEL = 121  # Предел ядра, чтобы не замедлять обработку крупных лиц.
PIXEL_BLOCK_RATIO = 0.1  # Размер «пикселя» относительно меньшей стороны лица.
DEFAULT_EXCLUDE_THRESHOLD = 0.55  # Порог схожести лиц для --exclude (0..1).
FACE_DESCRIPTOR_SIZE = (64, 64)  # Размер, к которому приводится лицо для сравнения.
FaceBox: TypeAlias = tuple[int, int, int, int]

# Единственное глобальное изменяемое состояние — выбранный при запуске детектор.
_DETECTOR: object | None = None


class HaarBackend:
    """Обёртка над каскадом Хаара, созданным один раз на запуск."""

    def __init__(self) -> None:
        """Загружает встроенный в OpenCV каскад.

        Исключения:
            RuntimeError: если файл каскада не удалось загрузить.
        """
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Не удалось загрузить каскад Хаара: {cascade_path}")

    def find(self, frame: np.ndarray) -> list[FaceBox]:
        """Ищет лица на кадре.

        Аргументы:
            frame: цветной кадр BGR.

        Возвращает:
            Список прямоугольников (x, y, ширина, высота).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(
            gray,
            scaleFactor=HAAR_SCALE_FACTOR,
            minNeighbors=HAAR_MIN_NEIGHBORS,
            minSize=HAAR_MIN_SIZE,
        )
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in boxes]


def _ensure_mp_model() -> Path:
    """Возвращает путь к модели BlazeFace, скачивая её при первом запуске.

    Модель ищется рядом со скриптом, затем в кэше пользователя. Если файла
    нет, он скачивается в кэш.

    Исключения:
        RuntimeError: если модель не найдена и не удалось её скачать.
    """
    script_dir = Path(__file__).resolve().parent
    cache_path = Path.home() / ".cache" / "face_blackout" / MP_FACE_MODEL_NAME
    for candidate in (script_dir / MP_FACE_MODEL_NAME, cache_path):
        if candidate.is_file():
            return candidate

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_name(cache_path.name + ".part")
    try:
        urllib.request.urlretrieve(MP_FACE_MODEL_URL, temp_path)
        temp_path.replace(cache_path)
    except OSError as exc:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Не удалось скачать модель MediaPipe. Скачайте её вручную: "
            f"{MP_FACE_MODEL_URL} -> {cache_path}"
        ) from exc
    return cache_path


class MediaPipeBackend:
    """Обёртка над MediaPipe Face Detection с явным освобождением ресурсов."""

    def __init__(self) -> None:
        """Лениво импортирует и создаёт MediaPipe-детектор.

        Исключения:
            RuntimeError: если MediaPipe не установлен или недоступен.
        """
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:
            raise RuntimeError(
                "Для --method mediapipe установите пакет: "
                "python -m pip install -U mediapipe"
            ) from exc

        try:
            options = vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(_ensure_mp_model())),
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=MP_MIN_CONFIDENCE,
            )
            self.detector = vision.FaceDetector.create_from_options(options)
        except (AttributeError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Не удалось инициализировать MediaPipe: {exc}") from exc

        self._mp = mp

    def find(self, frame: np.ndarray) -> list[FaceBox]:
        """Ищет лица и переводит координаты в пиксели.

        Аргументы:
            frame: цветной кадр BGR.

        Возвращает:
            Список прямоугольников (x, y, ширина, высота).
        """
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(image)
        faces: list[FaceBox] = []

        for detection in result.detections or []:
            box = detection.bounding_box
            x1 = max(0, int(box.origin_x))
            y1 = max(0, int(box.origin_y))
            x2 = min(width, int(box.origin_x + box.width))
            y2 = min(height, int(box.origin_y + box.height))
            if x2 > x1 and y2 > y1:
                faces.append((x1, y1, x2 - x1, y2 - y1))
        return faces

    def close(self) -> None:
        """Освобождает внутренние ресурсы MediaPipe."""
        self.detector.close()


def initialize_detector(method: str) -> None:
    """Создаёт выбранный backend один раз перед обработкой.

    Аргументы:
        method: 'haar' или 'mediapipe'.

    Исключения:
        ValueError: если указан неизвестный backend.
        RuntimeError: если backend не удалось создать.
    """
    global _DETECTOR

    if _DETECTOR is not None:
        return
    if method == "haar":
        _DETECTOR = HaarBackend()
    elif method == "mediapipe":
        _DETECTOR = MediaPipeBackend()
    else:
        raise ValueError(f"Неизвестный метод детекции: {method}")


def close_detector() -> None:
    """Закрывает backend, если он предоставляет метод close()."""
    global _DETECTOR

    detector = _DETECTOR
    _DETECTOR = None
    if isinstance(detector, MediaPipeBackend):
        detector.close()


def find_faces(frame: np.ndarray) -> list[FaceBox]:
    """Находит лица, используя backend, выбранный при запуске.

    Аргументы:
        frame: цветное изображение или видеокадр BGR.

    Возвращает:
        Список bbox в формате (x, y, ширина, высота).

    Исключения:
        RuntimeError: если детектор ещё не инициализирован.
    """
    if _DETECTOR is None:
        raise RuntimeError("Детектор не инициализирован")
    return _DETECTOR.find(frame)  # type: ignore[union-attr]


def _face_descriptor(frame: np.ndarray, box: FaceBox) -> np.ndarray | None:
    """Готовит описание лица для сравнения с эталоном.

    Лицо переводится в оттенки серого, приводится к фиксированному размеру
    и эквализуется по гистограмме, чтобы сравнение меньше зависело от
    освещения, масштаба и разрешения исходного файла.

    Аргументы:
        frame: изображение BGR.
        box: bbox лица в формате (x, y, ширина, высота).

    Возвращает:
        Массив float32 размера FACE_DESCRIPTOR_SIZE или None, если область
        пуста после обрезки по границам кадра.
    """
    height, width = frame.shape[:2]
    x, y, box_width, box_height = box
    left = max(0, x)
    top = max(0, y)
    right = min(width, x + box_width)
    bottom = min(height, y + box_height)
    if right <= left or bottom <= top:
        return None

    crop = frame[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, FACE_DESCRIPTOR_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    return gray.astype(np.float32)


def _descriptor_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Считает нормированную корреляцию двух описаний лиц (диапазон -1..1)."""
    a_centered = a - a.mean()
    b_centered = b - b.mean()
    denominator = float(np.linalg.norm(a_centered) * np.linalg.norm(b_centered))
    if denominator == 0.0:
        return 0.0
    return float(np.sum(a_centered * b_centered) / denominator)


class FaceMatcher:
    """Пропускает лица, похожие на лица с указанных эталонных фото."""

    def __init__(self, references: list[np.ndarray], threshold: float) -> None:
        self.references = references
        self.threshold = threshold

    @classmethod
    def from_files(
        cls,
        paths: Iterable[Path | str],
        threshold: float,
        quiet: bool = False,
    ) -> FaceMatcher | None:
        """Строит эталонные описания по фотографиям лиц.

        Если на эталонном фото не удаётся найти лицо, используется всё
        изображение целиком — это удобно для заранее обрезанных портретов.

        Аргументы:
            paths: пути к фотографиям людей, которых нужно оставить без цензуры.
            threshold: минимальная схожесть (0..1) для исключения лица.
            quiet: отключить информационные сообщения.

        Возвращает:
            Готовый FaceMatcher или None, если список путей пуст.

        Исключения:
            RuntimeError: если эталонное фото не читается или ни одного
                описания лица получить не удалось.
        """
        paths = list(paths)
        if not paths:
            return None

        references: list[np.ndarray] = []
        for path in paths:
            source = Path(path)
            if not source.is_file():
                raise RuntimeError(f"Фото лица не найдено: {source}")
            frame = cv2.imread(str(source))
            if frame is None:
                raise RuntimeError(f"Не удалось прочитать фото лица: {source}")
            boxes = find_faces(frame)
            if not boxes:
                if not quiet:
                    print(
                        "[WARN] На эталонном фото не найдено лиц, "
                        f"используется всё изображение: {source}"
                    )
                boxes = [(0, 0, frame.shape[1], frame.shape[0])]
            for box in boxes:
                descriptor = _face_descriptor(frame, box)
                if descriptor is not None:
                    references.append(descriptor)

        if not references:
            raise RuntimeError("Не удалось подготовить ни одного эталонного лица")
        return cls(references, threshold)

    def matches(self, frame: np.ndarray, box: FaceBox) -> bool:
        """Проверяет, похоже ли найденное лицо на одно из эталонных.

        Сравнение выполняется также с зеркальной копией лица: детектор может
        дать bbox с небольшим сдвигом, а зеркальная проверка повышает
        устойчивость к таким отклонениям.
        """
        descriptor = _face_descriptor(frame, box)
        if descriptor is None:
            return False
        flipped = cv2.flip(descriptor, 1)
        for reference in self.references:
            if _descriptor_similarity(descriptor, reference) >= self.threshold:
                return True
            if _descriptor_similarity(flipped, reference) >= self.threshold:
                return True
        return False


def filter_faces(
    frame: np.ndarray,
    faces: list[FaceBox],
    matcher: FaceMatcher | None,
) -> tuple[list[FaceBox], int]:
    """Убирает из списка лица, совпавшие с эталонными.

    Аргументы:
        frame: изображение BGR, на котором найдены лица.
        faces: все найденные bbox.
        matcher: сравнение с эталонами или None, если --exclude не задан.

    Возвращает:
        Пару (bbox, которые нужно закрасить, число исключённых лиц).
    """
    if matcher is None:
        return faces, 0
    kept = [box for box in faces if not matcher.matches(frame, box)]
    return kept, len(faces) - len(kept)


def _blur_roi(roi: np.ndarray) -> np.ndarray:
    """Возвращает размытую копию области лица."""
    min_side = min(roi.shape[:2])
    if min_side < 3:
        return roi.copy()

    # Ядро Гаусса должно быть нечётным и не больше самой области.
    kernel = min(MAX_BLUR_KERNEL, max(3, int(min_side * BLUR_KERNEL_RATIO)))
    if kernel % 2 == 0:
        kernel -= 1
    kernel = min(kernel, min_side if min_side % 2 else min_side - 1)
    return cv2.GaussianBlur(roi, (kernel, kernel), 0)


def _pixelate_roi(roi: np.ndarray) -> np.ndarray:
    """Возвращает пикселизированную копию области лица."""
    height, width = roi.shape[:2]
    block = max(2, int(min(height, width) * PIXEL_BLOCK_RATIO))
    small_width = max(1, width // block)
    small_height = max(1, height // block)
    small = cv2.resize(roi, (small_width, small_height), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def apply_censor(
    frame: np.ndarray,
    faces: list[FaceBox],
    square: bool = False,
    expand: float = 0.0,
    censor: str = DEFAULT_CENSOR,
) -> np.ndarray:
    """Скрывает области лиц выбранным способом прямо в переданном кадре.

    Аргументы:
        frame: изображение BGR, изменяемое на месте.
        faces: bbox в формате (x, y, ширина, высота).
        square: если True, использовать квадрат вокруг центра bbox.
        expand: расширение в процентах с каждой стороны.
        censor: 'black' (чёрная заливка), 'blur' (размытие) или
            'pixelate' (пикселизация).

    Возвращает:
        Тот же массив frame после изменения.
    """
    _validate_censor(censor)

    height, width = frame.shape[:2]
    expansion = max(0.0, expand) / 100.0

    for x, y, box_width, box_height in faces:
        if box_width <= 0 or box_height <= 0:
            continue

        # Процент считается отдельно от ширины и высоты, чтобы расширение
        # соответствовало исходному bbox, а не размеру всего кадра.
        pad_x = int(round(box_width * expansion))
        pad_y = int(round(box_height * expansion))
        left = x - pad_x
        top = y - pad_y
        right = x + box_width + pad_x
        bottom = y + box_height + pad_y

        if square:
            # max(w, h) не даёт обрезать лицо по короткой стороне bbox;
            # квадрат центрируется относительно исходной области лица.
            side = max(right - left, bottom - top)
            center_x = (left + right) / 2.0
            center_y = (top + bottom) / 2.0
            left = int(round(center_x - side / 2.0))
            top = int(round(center_y - side / 2.0))
            right = left + side
            bottom = top + side

        # Кламп не позволяет отрицательным координатам или выходу за край
        # кадра вызвать ошибку и не даёт рисовать за пределами изображения.
        left = max(0, min(width, int(left)))
        top = max(0, min(height, int(top)))
        right = max(0, min(width, int(right)))
        bottom = max(0, min(height, int(bottom)))

        if right <= left or bottom <= top:
            continue

        if censor == "black":
            cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), (0, 0, 0), -1)
        elif censor == "blur":
            frame[top:bottom, left:right] = _blur_roi(frame[top:bottom, left:right])
        else:  # pixelate
            frame[top:bottom, left:right] = _pixelate_roi(frame[top:bottom, left:right])

    return frame


def _match_boxes(old: list[FaceBox], new: list[FaceBox]) -> list[tuple[int, int]]:
    """Жадно сопоставляет старые bbox новым по расстоянию между центрами.

    Аргументы:
        old: bbox текущего (сглаженного) состояния.
        new: bbox, полученные детектором на этом кадре.

    Возвращает:
        Пары индексов (old_index, new_index) для сопоставленных областей.
    """
    if not old or not new:
        return []

    candidates: list[tuple[float, int, int]] = []
    for new_index, (nx, ny, nw, nh) in enumerate(new):
        new_cx = nx + nw / 2.0
        new_cy = ny + nh / 2.0
        for old_index, (ox, oy, ow, oh) in enumerate(old):
            old_cx = ox + ow / 2.0
            old_cy = oy + oh / 2.0
            distance = (new_cx - old_cx) ** 2 + (new_cy - old_cy) ** 2
            candidates.append((distance, old_index, new_index))

    candidates.sort(key=lambda item: item[0])
    used_old: set[int] = set()
    used_new: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, old_index, new_index in candidates:
        if old_index in used_old or new_index in used_new:
            continue
        used_old.add(old_index)
        used_new.add(new_index)
        pairs.append((old_index, new_index))
    return pairs


def _lerp_box(a: FaceBox, b: FaceBox, t: float) -> FaceBox:
    """Линейно интерполирует bbox между a (t=0) и b (t=1)."""
    return tuple(
        int(round(a_i + (b_i - a_i) * t)) for a_i, b_i in zip(a, b)
    )  # type: ignore[return-value]


class FaceSmoother:
    """Экспоненциальное сглаживание bbox между кадрами.

    Временна́я константа задаётся в секундах, поэтому скорость реакции
    не зависит от FPS: alpha = 1 - exp(-dt / tau).
    """

    def __init__(self, time_constant: float, fps: float) -> None:
        if time_constant > 0 and fps > 0:
            alpha = 1.0 - math.exp(-1.0 / (fps * time_constant))
        else:
            alpha = 1.0
        # alpha — доля пути к цели за один кадр.
        self.alpha = max(0.0, min(1.0, alpha))
        self.current: list[FaceBox] = []
        self.target: list[FaceBox] = []

    def set_target(self, boxes: list[FaceBox]) -> None:
        """Запоминает новые bbox, полученные детектором."""
        self.target = list(boxes)

    def step(self) -> list[FaceBox]:
        """Сдвигает текущие bbox на один шаг к цели и возвращает их.

        Новые лица плавно проявляются из крошечного прямоугольника в центре,
        исчезнувшие — убираются сразу (чтобы не перекрывать лицо, которого нет).
        """
        if not self.target:
            self.current = []
            return []
        if not self.current:
            self.current = list(self.target)
            return list(self.current)
        if self.alpha >= 1.0:
            self.current = list(self.target)
            return list(self.current)

        pairs = _match_boxes(self.current, self.target)
        matched_new = {new_index for _, new_index in pairs}

        new_current: list[FaceBox] = []
        for old_index, new_index in pairs:
            new_current.append(
                _lerp_box(self.current[old_index], self.target[new_index], self.alpha)
            )
        for new_index, (x, y, w, h) in enumerate(self.target):
            if new_index in matched_new:
                continue
            # Появление нового лица: стартуем из 2×2 в центре и растём.
            cx = x + w // 2
            cy = y + h // 2
            new_current.append((max(0, cx - 1), max(0, cy - 1), 2, 2))

        self.current = new_current
        return list(self.current)


def _temporary_path(output_path: Path, marker: str) -> Path:
    """Формирует временный путь с исходным расширением контейнера."""
    return output_path.with_name(f".{output_path.stem}.{marker}{output_path.suffix}")


def process_image(
    input_path: Path | str,
    output_path: Path | str,
    square: bool = False,
    expand: float = 0.0,
    quiet: bool = False,
    matcher: FaceMatcher | None = None,
    censor: str = DEFAULT_CENSOR,
) -> None:
    """Обрабатывает одно изображение и атомарно сохраняет результат.

    Аргументы:
        input_path: путь к исходному изображению.
        output_path: путь для обработанного изображения.
        square: рисовать квадраты вместо bbox.
        expand: расширение bbox в процентах.
        quiet: отключить информационные сообщения.
        matcher: лица, совпавшие с эталонными, не закрашиваются.
        censor: тип цензуры ('black', 'blur' или 'pixelate').

    Исключения:
        RuntimeError: если изображение нельзя прочитать или записать.
    """
    source = Path(input_path)
    destination = Path(output_path)
    frame = cv2.imread(str(source))
    if frame is None:
        raise RuntimeError(f"Не удалось прочитать изображение: {source}")

    faces, excluded = filter_faces(frame, find_faces(frame), matcher)
    apply_censor(frame, faces, square=square, expand=expand, censor=censor)
    temporary = _temporary_path(destination, "partial")

    try:
        if not cv2.imwrite(str(temporary), frame):
            raise RuntimeError(f"Не удалось записать изображение: {destination}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

    if not quiet:
        message = f"найдено {len(faces)} лиц" if faces else "лиц не найдено"
        if excluded:
            message += f", исключено {excluded}"
        print(f"[INFO] {message}: {destination}")


def _video_codec(output_path: Path, quiet: bool) -> str:
    """Возвращает FourCC для контейнера выходного видео."""
    codecs = {
        ".mp4": "mp4v",
        ".avi": "XVID",
        ".mov": "mp4v",
        ".mkv": "mp4v",
        ".m4v": "mp4v",
    }
    extension = output_path.suffix.lower()
    if extension not in codecs and not quiet:
        print(f"[WARN] Для {extension or 'файла без расширения'} выбран кодек mp4v")
    return codecs.get(extension, "mp4v")


def _try_copy_audio(
    input_path: Path,
    silent_video: Path,
    output_path: Path,
    quiet: bool,
) -> None:
    """Пробует перенести аудиодорожки из оригинала в обработанное видео.

    Аргументы:
        input_path: исходное видео с возможной аудиодорожкой.
        silent_video: временное видео, созданное OpenCV.
        output_path: итоговый путь.
        quiet: отключить информационные сообщения.

    Примечания:
        Видео берётся из первого входа, звук — из второго. Это сохраняет
        обработанное изображение и копирует аудио без повторного кодирования.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        if not quiet:
            print("[WARN] ffmpeg не найден; итоговое видео останется без звука")
        return

    audio_temp = _temporary_path(output_path, "audio")
    try:
        # Необязательный map 1:a? позволяет успешно завершиться и для видео
        # без аудио. -c copy сохраняет исходную аудиодорожку без потерь.
        subprocess.run(
            [
                ffmpeg, "-y",
                "-i", str(silent_video),
                "-i", str(input_path),
                "-map", "0:v:0",
                "-map", "1:a?",
                "-c:v", "copy",
                "-c:a", "copy",
                str(audio_temp),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        os.replace(audio_temp, silent_video)
        if not quiet:
            print("[INFO] Аудиодорожки перенесены (если они были в исходнике)")
    except (OSError, subprocess.SubprocessError) as exc:
        if not quiet:
            print(f"[WARN] Не удалось перенести аудио; сохранено видео без звука: {exc}")
    finally:
        audio_temp.unlink(missing_ok=True)


def process_video(
    input_path: Path | str,
    output_path: Path | str,
    every: int = 1,
    square: bool = False,
    expand: float = 0.0,
    smooth: float = 0.0,
    quiet: bool = False,
    matcher: FaceMatcher | None = None,
    censor: str = DEFAULT_CENSOR,
) -> None:
    """Обрабатывает видео, периодически детектируя лица и копируя bbox между кадрами.

    Аргументы:
        input_path: путь к исходному видео.
        output_path: путь для результата.
        every: выполнять детекцию на каждом N-м кадре.
        square: рисовать квадраты вместо прямоугольников.
        expand: расширение bbox в процентах.
        smooth: время сглаживания bbox в секундах (0 отключает сглаживание).
        quiet: отключить информационные сообщения.
        matcher: лица, совпавшие с эталонными, не закрашиваются.
        censor: тип цензуры ('black', 'blur' или 'pixelate').

    Исключения:
        RuntimeError: если видео не открывается или результат не записан.
        ValueError: если every меньше единицы.
    """
    if every < 1:
        raise ValueError("--every должен быть не меньше 1")

    source = Path(input_path)
    destination = Path(output_path)
    capture = cv2.VideoCapture(str(source))
    writer: cv2.VideoWriter | None = None
    temporary = _temporary_path(destination, "partial")
    processed_frames = 0
    total_detections = 0
    total_excluded = 0
    last_faces: list[FaceBox] = []
    smoother: FaceSmoother | None = None

    try:
        if not capture.isOpened():
            raise RuntimeError(f"Не удалось открыть видео: {source}")

        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0:
            fps = DEFAULT_FPS
            if not quiet:
                print(f"[WARN] FPS не определён; используется {DEFAULT_FPS:.1f}")

        if frame_width <= 0 or frame_height <= 0:
            raise RuntimeError("Не удалось определить размеры исходного видео")

        # Сглаживание знает FPS, поэтому его можно создавать только здесь.
        if smooth > 0:
            smoother = FaceSmoother(smooth, fps)

        fourcc = cv2.VideoWriter_fourcc(*_video_codec(destination, quiet))
        writer = cv2.VideoWriter(
            str(temporary), fourcc, fps, (frame_width, frame_height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Не удалось создать выходное видео: {destination}")

        while True:
            success, frame = capture.read()
            if not success:
                break

            # Hold-last-bbox — компромисс скорости и точности: между запусками
            # детектора координаты сохраняются, поэтому движущееся лицо может
            # временно выйти из закрашенной области.
            #
            # При включённом --smooth вместо жёсткого перехода между
            # детекциями bbox плавно «догоняет» новую цель на каждом кадре.
            if processed_frames % every == 0:
                detected, excluded = filter_faces(frame, find_faces(frame), matcher)
                total_detections += len(detected) + excluded
                total_excluded += excluded
                if smoother is not None:
                    smoother.set_target(detected)
                    last_faces = smoother.step()
                else:
                    last_faces = detected
            elif smoother is not None:
                last_faces = smoother.step()

            apply_censor(frame, last_faces, square=square, expand=expand, censor=censor)
            writer.write(frame)
            processed_frames += 1

            if not quiet and processed_frames % PROGRESS_INTERVAL == 0:
                print(
                    f"[INFO] обработано кадров: {processed_frames}; "
                    f"детекций лиц: {total_detections}"
                )

        if processed_frames == 0:
            raise RuntimeError(f"В видео нет читаемых кадров: {source}")

        # Освобождаем контейнер до вызова ffmpeg: иначе заголовок/индексы
        # записываемого файла могут быть ещё не финализированы.
        writer.release()
        writer = None
        capture.release()

        _try_copy_audio(source, temporary, destination, quiet)
        os.replace(temporary, destination)

        if not quiet:
            print(
                f"[INFO] готово: {processed_frames} кадров; "
                f"суммарно найдено лиц при детекциях: {total_detections}; "
                f"исключено: {total_excluded}"
            )
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)


def _validate_options(every: int, expand: float, smooth: float) -> None:
    """Проверяет общие для файла и директории параметры обработки.

    Исключения:
        ValueError: если хотя бы один параметр вне допустимого диапазона.
    """
    if every < 1:
        raise ValueError("--every должен быть не меньше 1")
    if expand < 0:
        raise ValueError("--expand не может быть отрицательным")
    if smooth < 0:
        raise ValueError("--smooth не может быть отрицательным")


def _validate_threshold(threshold: float) -> None:
    """Проверяет, что порог схожести лиц лежит в диапазоне 0..1."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("--exclude-threshold должен быть в диапазоне от 0 до 1")


def _validate_censor(censor: str) -> None:
    """Проверяет, что выбран поддерживаемый тип цензуры."""
    if censor not in CENSOR_MODES:
        raise ValueError(
            f"Неизвестный тип цензуры: {censor} "
            f"(допустимо: {', '.join(CENSOR_MODES)})"
        )


def _process_one(
    source: Path,
    destination: Path,
    every: int,
    square: bool,
    expand: float,
    smooth: float,
    quiet: bool,
    matcher: FaceMatcher | None,
    censor: str = DEFAULT_CENSOR,
) -> None:
    """Обрабатывает один файл, выбирая обработчик по расширению."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() in IMAGE_EXT:
        process_image(source, destination, square, expand, quiet, matcher, censor)
    else:
        process_video(
            source, destination, every, square, expand, smooth, quiet, matcher, censor
        )


def process(
    input_path: Path | str,
    output_path: Path | str | None = None,
    method: str = "haar",
    every: int = 1,
    square: bool = False,
    expand: float = 0.0,
    smooth: float = 0.0,
    quiet: bool = False,
    excludes: Iterable[Path | str] = (),
    exclude_threshold: float = DEFAULT_EXCLUDE_THRESHOLD,
    censor: str = DEFAULT_CENSOR,
) -> Path:
    """Проверяет вход, выбирает обработчик по расширению и запускает детектор.

    Аргументы:
        input_path: существующий входной файл.
        output_path: выходной путь или None для автоматического имени.
        method: backend детекции.
        every: частота детекции для видео.
        square: использовать квадратные области.
        expand: расширение bbox в процентах.
        smooth: время сглаживания bbox в секундах (только для видео).
        quiet: отключить информационные сообщения.
        excludes: фото лиц, которые нужно оставить без цензуры.
        exclude_threshold: минимальная схожесть (0..1) для исключения лица.
        censor: тип цензуры ('black', 'blur' или 'pixelate').

    Возвращает:
        Путь к созданному файлу.

    Исключения:
        FileNotFoundError: если входной файл отсутствует.
        ValueError: если расширение не поддерживается или неверны параметры.
        RuntimeError: при ошибке обработки.
    """
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(f"Входной файл не найден: {source}")

    extension = source.suffix.lower()
    if extension not in IMAGE_EXT and extension not in VIDEO_EXT:
        raise ValueError(f"Неизвестное расширение входного файла: {extension or '(нет)'}")
    _validate_options(every, expand, smooth)
    _validate_threshold(exclude_threshold)
    _validate_censor(censor)

    destination = (
        Path(output_path)
        if output_path is not None
        else source.with_name(f"{source.stem}_out{source.suffix}")
    )
    if destination.resolve() == source.resolve():
        raise ValueError("Выходной файл не должен совпадать с исходным")

    destination.parent.mkdir(parents=True, exist_ok=True)
    initialize_detector(method)
    try:
        # Эталоны для --exclude строятся тем же детектором, что выбран запуском.
        matcher = FaceMatcher.from_files(excludes, exclude_threshold, quiet)
        _process_one(
            source, destination, every, square, expand, smooth, quiet, matcher, censor
        )
    finally:
        # Обработчики публикуют результат через os.replace только после успеха,
        # поэтому старый выходной файл не затрагивается при неудачной обработке.
        close_detector()

    return destination


def process_directory(
    input_dir: Path | str,
    output_dir: Path | str | None = None,
    method: str = "haar",
    every: int = 1,
    square: bool = False,
    expand: float = 0.0,
    smooth: float = 0.0,
    quiet: bool = False,
    excludes: Iterable[Path | str] = (),
    exclude_threshold: float = DEFAULT_EXCLUDE_THRESHOLD,
    recursive: bool = False,
    censor: str = DEFAULT_CENSOR,
) -> tuple[list[Path], list[Path]]:
    """Обрабатывает все изображения и видео в директории.

    Структура подкаталогов сохраняется: ``вход/снимок.jpg`` попадёт в
    ``выход/снимок.jpg``. Эталонные фото из ``--exclude`` и файлы, уже
    лежащие в выходной директории, не обрабатываются повторно.

    Аргументы:
        input_dir: директория с исходными файлами.
        output_dir: директория для результатов; по умолчанию
            ``<input_dir>_out`` рядом с исходной.
        method: backend детекции.
        every: частота детекции для видео.
        square: использовать квадратные области.
        expand: расширение bbox в процентах.
        smooth: время сглаживания bbox в секундах (только для видео).
        quiet: отключить информационные сообщения.
        excludes: фото лиц, которые нужно оставить без цензуры.
        exclude_threshold: минимальная схожесть (0..1) для исключения лица.
        recursive: обходить ли подкаталоги.
        censor: тип цензуры ('black', 'blur' или 'pixelate').

    Возвращает:
        Пару (успешно обработанные файлы, файлы с ошибками).

    Исключения:
        FileNotFoundError: если директория не существует.
        ValueError: если выходная директория совпадает с входной или
            параметры некорректны.
    """
    source_dir = Path(input_dir).resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Директория не найдена: {source_dir}")

    _validate_options(every, expand, smooth)
    _validate_threshold(exclude_threshold)
    _validate_censor(censor)

    destination_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else source_dir.with_name(f"{source_dir.name}_out")
    )
    if destination_dir == source_dir:
        raise ValueError("Выходная директория не должна совпадать с исходной")

    excludes = list(excludes)
    reference_paths = {Path(path).resolve() for path in excludes}
    supported_extensions = IMAGE_EXT | VIDEO_EXT

    iterator = source_dir.rglob("*") if recursive else source_dir.iterdir()
    files = sorted(
        path
        for path in iterator
        if path.is_file()
        and path.suffix.lower() in supported_extensions
        # Эталоны и уже готовые результаты повторно не трогаем.
        and path.resolve() not in reference_paths
        and not path.resolve().is_relative_to(destination_dir)
    )

    if not files:
        if not quiet:
            print(f"[WARN] В директории нет изображений или видео: {source_dir}")
        return [], []

    if not quiet:
        print(f"[INFO] найдено файлов: {len(files)}; результат: {destination_dir}")

    succeeded: list[Path] = []
    failed: list[Path] = []
    initialize_detector(method)
    try:
        matcher = FaceMatcher.from_files(excludes, exclude_threshold, quiet)
        for index, source in enumerate(files, start=1):
            destination = destination_dir / source.relative_to(source_dir)
            if not quiet:
                print(f"[INFO] ({index}/{len(files)}) {source}")
            try:
                _process_one(
                    source,
                    destination,
                    every,
                    square,
                    expand,
                    smooth,
                    quiet,
                    matcher,
                    censor,
                )
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                # Один битый файл не должен останавливать обработку остальных.
                failed.append(source)
                print(f"[ERROR] {source}: {exc}", file=sys.stderr)
            else:
                succeeded.append(destination)
    finally:
        close_detector()

    if not quiet:
        print(f"[INFO] готово: успешно {len(succeeded)}, с ошибками {len(failed)}")

    return succeeded, failed


def build_argparser() -> argparse.ArgumentParser:
    """Создаёт парсер аргументов командной строки.

    Возвращает:
        Настроенный ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Скрывает лица на изображениях и видео: "
            "чёрная заливка, размытие или пикселизация."
        )
    )
    parser.add_argument("input", help="путь к входному фото, видео или директории")
    parser.add_argument(
        "output", nargs="?",
        help="путь к результату (для директории — выходная директория)",
    )
    parser.add_argument(
        "--method", choices=("haar", "mediapipe"), default="haar",
        help="backend детекции лиц (по умолчанию: haar)",
    )
    parser.add_argument(
        "--censor", choices=CENSOR_MODES, default=DEFAULT_CENSOR,
        help=(
            "тип цензуры: black — чёрная заливка, blur — размытие, "
            "pixelate — пикселизация (по умолчанию: black)"
        ),
    )
    parser.add_argument(
        "--every", type=int, default=1,
        help="детектировать лица раз в N кадров (только видео; по умолчанию: 1)",
    )
    parser.add_argument(
        "--square", action="store_true",
        help="использовать квадратную область цензуры вокруг лица вместо bbox",
    )
    parser.add_argument(
        "--expand", type=float, default=0.0,
        help="расширить bbox на P процентов с каждой стороны",
    )
    parser.add_argument(
        "--smooth", type=float, nargs="?", const=DEFAULT_SMOOTH, default=0.0,
        metavar="SECONDS",
        help=(
            "сглаживать положение bbox между кадрами (только видео); "
            f"значение — время сглаживания в секундах, при флаге без значения "
            f"используется {DEFAULT_SMOOTH}; 0 отключает сглаживание"
        ),
    )
    parser.add_argument(
        "--exclude", action="append", default=[], metavar="FACE_PHOTO",
        help=(
            "фото лица, которое нужно оставить без цензуры; "
            "можно указывать несколько раз"
        ),
    )
    parser.add_argument(
        "--exclude-threshold", type=float, default=DEFAULT_EXCLUDE_THRESHOLD,
        metavar="T",
        help=(
            "минимальная схожесть лица с эталоном для исключения, 0..1 "
            f"(по умолчанию: {DEFAULT_EXCLUDE_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--recursive", action="store_true",
        help="обрабатывать также подкаталоги, если на входе директория",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="не выводить информационный прогресс"
    )
    return parser


def main() -> int:
    """Точка входа CLI.

    Возвращает:
        0 при успехе, 1 при ошибке, 130 при прерывании пользователем.
    """
    parser = build_argparser()
    args = parser.parse_args()

    try:
        common = {
            "method": args.method,
            "every": args.every,
            "square": args.square,
            "expand": args.expand,
            "smooth": args.smooth,
            "quiet": args.quiet,
            "excludes": args.exclude,
            "exclude_threshold": args.exclude_threshold,
            "censor": args.censor,
        }

        if Path(args.input).is_dir():
            succeeded, failed = process_directory(
                args.input,
                args.output,
                recursive=args.recursive,
                **common,
            )
            if failed:
                print(
                    f"[ERROR] не удалось обработать файлов: {len(failed)}",
                    file=sys.stderr,
                )
                return 1
            if not args.quiet:
                print(f"[INFO] обработано файлов: {len(succeeded)}")
            return 0

        result = process(args.input, args.output, **common)
        if not args.quiet:
            print(f"[INFO] результат сохранён: {result}")
        return 0
    except KeyboardInterrupt:
        print("[WARN] обработка прервана пользователем", file=sys.stderr)
        return 130
    except (FileNotFoundError, ValueError, RuntimeError, OSError, cv2.error) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
