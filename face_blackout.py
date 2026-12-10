#!/usr/bin/env python3
"""Закрашивание найденных лиц на изображениях и видео."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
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
DEFAULT_SMOOTH = 0.2  # Время сглаживания по умолчанию (в секундах).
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


class MediaPipeBackend:
    """Обёртка над MediaPipe Face Detection с явным освобождением ресурсов."""

    def __init__(self) -> None:
        """Лениво импортирует и создаёт MediaPipe-детектор.

        Исключения:
            RuntimeError: если MediaPipe не установлен или недоступен.
        """
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "Для --method mediapipe установите пакет: "
                "python -m pip install mediapipe"
            ) from exc

        try:
            self.detector = mp.solutions.face_detection.FaceDetection(
                model_selection=0,
                min_detection_confidence=MP_MIN_CONFIDENCE,
            )
        except (AttributeError, RuntimeError) as exc:
            raise RuntimeError(f"Не удалось инициализировать MediaPipe: {exc}") from exc

    def find(self, frame: np.ndarray) -> list[FaceBox]:
        """Ищет лица и переводит относительные координаты в пиксели.

        Аргументы:
            frame: цветной кадр BGR.

        Возвращает:
            Список прямоугольников (x, y, ширина, высота).
        """
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.detector.process(rgb)
        faces: list[FaceBox] = []

        for detection in result.detections or []:
            box = detection.location_data.relative_bounding_box
            x1 = max(0, int(round(box.xmin * width)))
            y1 = max(0, int(round(box.ymin * height)))
            x2 = min(width, int(round((box.xmin + box.width) * width)))
            y2 = min(height, int(round((box.ymin + box.height) * height)))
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


def blackout(
    frame: np.ndarray,
    faces: list[FaceBox],
    square: bool = False,
    expand: float = 0.0,
) -> np.ndarray:
    """Закрашивает области лиц чёрным цветом прямо в переданном кадре.

    Аргументы:
        frame: изображение BGR, изменяемое на месте.
        faces: bbox в формате (x, y, ширина, высота).
        square: если True, использовать квадрат вокруг центра bbox.
        expand: расширение в процентах с каждой стороны.

    Возвращает:
        Тот же массив frame после изменения.
    """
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

        if right > left and bottom > top:
            cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), (0, 0, 0), -1)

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
) -> None:
    """Обрабатывает одно изображение и атомарно сохраняет результат.

    Аргументы:
        input_path: путь к исходному изображению.
        output_path: путь для обработанного изображения.
        square: рисовать квадраты вместо bbox.
        expand: расширение bbox в процентах.
        quiet: отключить информационные сообщения.

    Исключения:
        RuntimeError: если изображение нельзя прочитать или записать.
    """
    source = Path(input_path)
    destination = Path(output_path)
    frame = cv2.imread(str(source))
    if frame is None:
        raise RuntimeError(f"Не удалось прочитать изображение: {source}")

    faces = find_faces(frame)
    blackout(frame, faces, square=square, expand=expand)
    temporary = _temporary_path(destination, "partial")

    try:
        if not cv2.imwrite(str(temporary), frame):
            raise RuntimeError(f"Не удалось записать изображение: {destination}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

    if not quiet:
        message = f"найдено {len(faces)} лиц" if faces else "лиц не найдено"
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
                detected = find_faces(frame)
                total_detections += len(detected)
                if smoother is not None:
                    smoother.set_target(detected)
                    last_faces = smoother.step()
                else:
                    last_faces = detected
            elif smoother is not None:
                last_faces = smoother.step()

            blackout(frame, last_faces, square=square, expand=expand)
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
                f"суммарно найдено лиц при детекциях: {total_detections}"
            )
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)


def process(
    input_path: Path | str,
    output_path: Path | str | None = None,
    method: str = "haar",
    every: int = 1,
    square: bool = False,
    expand: float = 0.0,
    smooth: float = 0.0,
    quiet: bool = False,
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
    if every < 1:
        raise ValueError("--every должен быть не меньше 1")
    if expand < 0:
        raise ValueError("--expand не может быть отрицательным")
    if smooth < 0:
        raise ValueError("--smooth не может быть отрицательным")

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
        if extension in IMAGE_EXT:
            process_image(source, destination, square, expand, quiet)
        else:
            process_video(source, destination, every, square, expand, smooth, quiet)
    finally:
        # Обработчики публикуют результат через os.replace только после успеха,
        # поэтому старый выходной файл не затрагивается при неудачной обработке.
        close_detector()

    return destination


def build_argparser() -> argparse.ArgumentParser:
    """Создаёт парсер аргументов командной строки.

    Возвращает:
        Настроенный ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        description="Закрашивает лица на изображениях и видео чёрными областями."
    )
    parser.add_argument("input", help="путь к входному фото или видео")
    parser.add_argument("output", nargs="?", help="путь к результату (необязательно)")
    parser.add_argument(
        "--method", choices=("haar", "mediapipe"), default="haar",
        help="backend детекции лиц (по умолчанию: haar)",
    )
    parser.add_argument(
        "--every", type=int, default=1,
        help="детектировать лица раз в N кадров (только видео; по умолчанию: 1)",
    )
    parser.add_argument(
        "--square", action="store_true",
        help="закрашивать квадрат вокруг лица вместо bbox",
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
        result = process(
            args.input,
            args.output,
            method=args.method,
            every=args.every,
            square=args.square,
            expand=args.expand,
            smooth=args.smooth,
            quiet=args.quiet,
        )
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
