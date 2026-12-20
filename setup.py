
import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAC = sys.platform == "darwin" and platform.machine() == "arm64"



def run(*args, env=None):
    subprocess.run(args, cwd=ROOT, env=env, check=True)


def prepare(folder, requirements, wheel="cpu"):
    directory = ROOT / folder
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        print(f"Создаём {folder}", flush=True)
        run(sys.executable, "-m", "venv", directory)
    version = subprocess.check_output(
        [python, "-c", "import platform; print(platform.python_version())"], text=True
    ).strip()
    if not version.startswith("3.11.") or (MAC and version != "3.11.9"):
        sys.exit(f"В {folder} установлен Python {version}. Запустите скрипт с этой версией или перенесите папку окружения.")
    print(f"Проверяем зависимости {folder}", flush=True)
    if not MAC:
        run(python, "-m", "pip", "install", "torch==2.8.0",
            "--index-url", f"https://download.pytorch.org/whl/{wheel}")
    run(python, "-m", "pip", "install", "-r", requirements)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup-only", action="store_true", help="Только подготовить окружение")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Устройство для RuBERT")
    args = parser.parse_args()
    cuda = args.device == "cuda"
    if cuda and sys.platform == "darwin":
        parser.error("CUDA требует NVIDIA на Linux или Windows. Выберите --device cpu.")
    profile = "mac" if MAC else args.device or "cpu"
    if sys.version_info[:2] != (3, 11) or (MAC and platform.python_version() != "3.11.9"):
        sys.exit("Нужен Python 3.11.9 на Apple Silicon или Python 3.11 на Linux и Windows.")
    if sys.platform == "darwin" and not MAC:
        sys.exit("Для macOS требуется Python arm64 на Apple Silicon.")
    if not args.setup_only:
        data = Path(os.getenv("AVITO_DATA", ROOT / "data")).expanduser()
        data = ROOT / data
        missing = [name for name in ("train.csv", "val.csv", "test.csv") if not (data / name).is_file()]
        if missing:
            sys.exit(f"Добавьте в {data} файлы {', '.join(missing)}")
    if MAC:
        python = prepare(".venv", "requirements-mac.txt")
    elif cuda:
        python = prepare(".venv-cuda", "requirements.txt", "cu128")
    else:
        python = prepare(".venv", "requirements.txt")
    classic = prepare(".avito-classic", "requirements-classic.txt") if MAC else python
    kernel = f"findprice-{profile}"
    settings = {"AVITO_PROFILE": profile, "AVITO_CLASSIC_PYTHON": str(classic)}
    if MAC and args.device == "cpu":
        settings["AVITO_MAC_CPU"] = "1"
    kernel_args = []
    for key, value in settings.items():
        kernel_args.extend(["--env", key, value])
    run(python, "-m", "ipykernel", "install", "--sys-prefix", "--name", kernel, *kernel_args)
    if args.setup_only:
        print("Окружение готово.", python)
        return
    env = dict(os.environ, **settings)
    print("Выполняем findPrice.ipynb", flush=True)
    run(python, "-m", "nbconvert", "--to", "notebook", "--execute",
        f"--ExecutePreprocessor.kernel_name={kernel}", "--ExecutePreprocessor.timeout=-1",
        "--output", "findPrice.executed", "findPrice.ipynb", env=env)
    folder = ROOT / "outputs"
    print("Результат", folder / "answer.csv")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
