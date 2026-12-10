# Face Blackout

Скрипт `face_blackout.py` автоматически находит лица на изображениях и видео и закрашивает их чёрным цветом.

**Ключевые возможности:**
* **Два метода детекции:** быстрый встроенный каскад Хаара (OpenCV) или более точный MediaPipe.
* **Гибкая настройка области:** выбор формы (прямоугольник или квадрат) и отступов вокруг лица.
* **Оптимизация для видео:** настройка частоты детекции кадров, плавное сглаживание движения рамок и автоматическое сохранение оригинальной аудиодорожки.

---


![Пример до](tony.jpg)
![пример после](tony_out.jpg)



## 📋 Требования

* **Python 3.12** (строго рекомендуется, см. примечание ниже).
* **pip** и **venv** для изоляции зависимостей.
* **ffmpeg** *(опционально, но рекомендуется для видео)* — нужен для переноса звука из исходного видео в итоговое. Без `ffmpeg` видео сохранится без аудиодорожки.

### Зависимости Python

| Пакет | Назначение | Обязателен |
| :--- | :--- | :---: |
| `opencv-python` | Чтение и запись изображений/видео, детектор Хаара | Да |
| `numpy` | Обработка массивов кадров | Да |
| `mediapipe` | Альтернативный, более точный детектор лиц (`--method mediapipe`) | Нет |

> **⚠️ Почему именно Python 3.12?**
> Библиотека MediaPipe официально поддерживает Python версий **3.9 – 3.12**. Для Python 3.13 и новее готовых сборок (wheel-пакетов) на PyPI нет, поэтому установка через `pip` завершится ошибкой `No matching distribution found`. Если вы планируете использовать только стандартный метод (`haar`), подойдёт любая версия Python 3.9+.

---

## 🚀 Шаг 1. Установка Python 3.12

Выберите инструкцию для вашей операционной системы.

<details>
<summary><b>Arch Linux (через uv — рекомендуется)</b></summary>

`uv` — быстрый менеджер пакетов и версий Python от Astral. Он позволяет установить изолированную сборку Python 3.12, не затрагивая системный интерпретатор.

1. Установите `uv`:
   ```bash
   sudo pacman -S uv
   # Или через официальный скрипт, если в репозитории старая версия:
   # curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. Установите Python 3.12 и обновите `PATH`:
   ```bash
   uv python install 3.12
   uv python update-shell
   ```
   *(После этого перезапустите терминал или выполните `source ~/.bashrc` / `source ~/.zshrc`).*
3. Проверьте установку:
   ```bash
   python3.12 --version
   ```
</details>

<details>
<summary><b>Arch Linux (через AUR)</b></summary>

В Arch Linux системный пакет `python` всегда обновляется до самой свежей версии, поэтому Python 3.12 ставится как отдельный пакет `python312`:

```bash
# Установите помощник для AUR (например, yay), если его ещё нет
sudo pacman -S --needed base-devel git
git clone https://aur.archlinux.org/yay.git
cd yay && makepkg -si
cd ..

# Установите Python 3.12
yay -S python312

# Проверьте версию
python3.12 --version
```
</details>

<details>
<summary><b>Ubuntu / Debian</b></summary>

**Ubuntu 24.04:** Python 3.12 уже установлен в системе по умолчанию — этот шаг можно пропустить.

**Ubuntu 20.04 / 22.04** (через репозиторий `deadsnakes`):
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install software-properties-common -y
sudo add-apt-repository ppa:deadsnakes/ppa -y
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-dev -y

# Проверка
python3.12 --version
```

**Debian 11 / 12** (сборка из исходников, так как PPA не поддерживается):
```bash
sudo apt update
sudo apt install -y wget build-essential zlib1g-dev libssl-dev \
    libncurses5-dev libnss3-dev libreadline-dev libffi-dev \
    libsqlite3-dev libbz2-dev

cd /usr/src
sudo wget https://www.python.org/ftp/python/3.12.0/Python-3.12.0.tgz
sudo tar xzf Python-3.12.0.tgz
cd Python-3.12.0
sudo ./configure --enable-optimizations
sudo make -j$(nproc)
sudo make altinstall  # altinstall не перезаписывает системный python3

# Проверка
python3.12 --version
```
</details>

<details>
<summary><b>Windows</b></summary>

1. Перейдите на [python.org/downloads](https://www.python.org/downloads/) и скачайте установщик **Python 3.12.x** для Windows (64-bit).
2. Запустите установщик. На первом экране **обязательно поставьте галочку «Add python.exe to PATH»** в самом низу.
3. Нажмите **Install Now**.
4. Откройте терминал (Command Prompt или PowerShell) и проверьте версию:
   ```cmd
   python --version
   ```
   *Примечание: если у вас уже установлены другие версии Python, используйте встроенный лаунчер для запуска нужной версии: `py -3.12`.*
</details>

<details>
<summary><b>macOS</b></summary>

Рекомендуется установка через менеджер пакетов [Homebrew](https://brew.sh/):

```bash
# Установите Homebrew, если его нет
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Установите Python 3.12
brew install python@3.12

# Проверьте версию
python3.12 --version
```
</details>

---

## 📦 Шаг 2. Установка зависимостей и ffmpeg

Создайте виртуальное окружение (`.venv`), чтобы не смешивать библиотеки проекта с системными.

### Linux / macOS
```bash
# 1. Перейдите в папку со скриптом
cd /path/to/face_blackout

# 2. Создайте и активируйте виртуальное окружение
python3.12 -m venv .venv
source .venv/bin/activate

# 3. Установите обязательные пакеты
pip install --upgrade pip
pip install opencv-python numpy

# 4. Опционально: установите MediaPipe
pip install "mediapipe>=0.10.21"
```
*(Если вы используете `uv`, окружение создаётся командой `uv venv --python 3.12`, а пакеты ставятся через `uv pip install ...`).*

### Windows
```cmd
:: 1. Перейдите в папку со скриптом
cd C:\path\to\face_blackout

:: 2. Создайте и активируйте виртуальное окружение
python -m venv .venv
.venv\Scripts\activate

:: 3. Установите обязательные пакеты
pip install --upgrade pip
pip install opencv-python numpy

:: 4. Опционально: установите MediaPipe
pip install "mediapipe>=0.10.21"
```

### Установка ffmpeg (для сохранения звука в видео)
* **Arch Linux:** `sudo pacman -S ffmpeg`
* **Ubuntu / Debian:** `sudo apt install ffmpeg`
* **macOS:** `brew install ffmpeg`
* **Windows:** скачайте сборку с [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) или [BtbN](https://github.com/BtbN/FFmpeg-Builds/releases), распакуйте архив и добавьте путь к папке `bin` в системную переменную `PATH`.

---

## 💻 Использование

Убедитесь, что виртуальное окружение активировано, и запускайте скрипт по следующему шаблону:

```bash
python face_blackout.py ВХОД [ВЫХОД] [опции]
```
*Если параметр `ВЫХОД` не указан, результат сохранится рядом с исходным файлом с суффиксом `_out` (например, `video_out.mp4`).*

### Параметры командной строки

| Параметр | Описание |
| :--- | :--- |
| `input` | **(Обязательно)** Путь к входному изображению или видеофайлу. |
| `output` | Путь для сохранения результата. По умолчанию: `<имя>_out<расширение>`. |
| `--method {haar,mediapipe}` | Метод распознавания лиц. По умолчанию используется `haar`. |
| `--square` | Закрашивать квадратную область вокруг лица вместо прямоугольной. |
| `--expand P` | Расширить область закрашивания на `P` процентов с каждой стороны (например, `--expand 15`). |
| `--every N` | *(Только для видео)* Искать лица каждый `N`-й кадр (по умолчанию `1`). Ускоряет обработку; в промежуточных кадрах рамка удерживается или плавно двигается при включённом `--smooth`. |
| `--smooth [SECONDS]` | *(Только для видео)* Плавное сглаживание движения рамок между кадрами. Без аргумента использует `0.2` сек. Укажите `0` для отключения. |
| `--quiet` | Тихий режим: скрывает информационные сообщения (предупреждения и ошибки всё равно выводятся). |

### Примеры запуска

**Обработка фотографий:**
```bash
# Базовая обработка (результат сохранится в photo_out.jpg)
python face_blackout.py photo.jpg

# Указать имя выходного файла и расширить область закрашивания на 15%
python face_blackout.py photo.jpg result.jpg --expand 15
```

**Обработка видео:**
```bash
# Стандартная обработка с сохранением в указанный файл
python face_blackout.py video.mp4 video_blackout.mp4

# Использование более точного детектора MediaPipe
python face_blackout.py video.mp4 --method mediapipe

# Квадратные рамки и плавное сглаживание по умолчанию (0.2 с)
python face_blackout.py video.mp4 --square --smooth

# Быстрая обработка длинного видео: детекция раз в 3 кадра + сильное сглаживание (0.5 с)
python face_blackout.py video.mp4 --square --smooth 0.5 --every 3

# Более резкое/отзывчивое сглаживание (0.05 с) без лишних логов в консоли
python face_blackout.py video.mp4 --square --smooth 0.05 --quiet
```

> **💡 Совет по запуску без активации окружения:**
> Если вы запускаете скрипт из другой директории или через планировщик задач, просто укажите прямой путь к Python внутри `.venv`:
> * **Linux / macOS:** `/path/to/face_blackout/.venv/bin/python face_blackout.py video.mp4 --smooth`
> * **Windows:** `C:\path\to\face_blackout\.venv\Scripts\python.exe face_blackout.py video.mp4 --smooth`

---

## 🛠️ Решение возможных проблем

<details>
<summary><b>Ошибка <code>No matching distribution found</code> при установке MediaPipe</b></summary>

Скорее всего, в вашем терминале или виртуальном окружении используется Python 3.13 или новее. Проверьте активную версию:
```bash
python --version
```
Если версия выше 3.12, удалите папку `.venv` и пересоздайте её, явно указав правильный интерпретатор:
```bash
python3.12 -m venv .venv
```
После активации повторите установку `pip install "mediapipe>=0.10.0"`.
</details>

<details>
<summary><b>Итоговое видео сохраняется без звука</b></summary>

Скрипт использует утилиту `ffmpeg` для копирования аудиодорожки из оригинала. Если `ffmpeg` не установлен или не прописан в `PATH`, программа выведет предупреждение и сохранит видеоряд без звука. Установите `ffmpeg` (см. Шаг 2) и перезапустите терминал.
</details>

<details>
<summary><b>Ошибка загрузки каскада Хаара</b></summary>

Обычно это говорит о повреждённых файлах библиотеки OpenCV. Переустановите пакет с очисткой кэша:
```bash
pip install --force-reinstall opencv-python
```
</details>

<details>
<summary><b>Параметр <code>--smooth</code> не даёт никакого эффекта</b></summary>

Сглаживание работает только при обработке **видеофайлов**, так как вычисляет траекторию движения лица между соседними кадрами. При обработке статичных изображений этот флаг игнорируется.
</details>
