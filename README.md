# DocMarking Audio Watermarking

[![Tests](https://github.com/ispras/dmaw/actions/workflows/ci.yml/badge.svg)](https://github.com/ispras/dmaw/actions/workflows/ci.yml)

Программный компонент DMAW позволяет встраивать и извлекать цифровые водяные
знаки (ЦВЗ) в аудиофайлы с помощью двух семейств алгоритмов:

* доработанного алгоритма [FSVC](https://ieeexplore.ieee.org/document/9468371);
* нейросетевого алгоритма собственной разработки (пока не опубликован).

В этом документе описаны основные возможности программы, а также инструкции по
её установке и использованию.

## Установка

Требуются Python 3.10 и PyTorch 2.6.0 с совместимой версией torchaudio. Создайте
окружение и установите проект из корня репозитория:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Чтобы установить зависимости pytest и запустить тесты:

```bash
python -m pip install -e '.[test]'
pytest
```

### Нейросетевые модели

Конфигурации и веса нейросетевых профилей загружаются по требованию из публичного
репозитория [на Hugging Face](https://huggingface.co/dmt-obd/dmaw). При первом
обращении DMAW загружает файл `models.yaml`, а затем — конфигурацию и веса только
запрошенной модели в формате Safetensors. Файлы сохраняются в стандартном кэше
Hugging Face. Если актуальная версия модели уже есть в кэше, повторно загружать
её не нужно. Python-пакет DMAW не содержит файлов весов, а его импорт не запускает
загрузку моделей.

С помощью переменной окружения `DMAW_CACHE_DIR` можно указать нестандартное
расположение кэша Hugging Face:

```bash
export DMAW_CACHE_DIR=/path/to/dmaw-model-cache
```

Если переменная не задана, используется стандартный кэш Hugging Face. Его
расположение можно настроить через `HF_HUB_CACHE` или `HF_HOME`. Ранее загруженные
модели доступны без подключения к интернету в автономном режиме Hugging Face:

```bash
HF_HUB_OFFLINE=1 dmaw --extract -i watermarked.wav -p loc256
```

По умолчанию для каждого профиля используется версия `latest` из `models.yaml`.
Версию можно выбрать параметром `--model-version`, например:

```bash
dmaw --extract -i watermarked.wav -p loc256 --model-version v1.0
```

При создании нейросетевой задачи DMAW проверяет загруженные веса. Если CUDA
недоступна, устройство `auto` выберет CPU.

Для нейросетевых профилей устройство можно задать параметром `--device`:

```bash
dmaw --extract -i watermarked.wav -p loc256 --device cuda:0
dmaw --extract -i watermarked.wav -p loc256 --device cpu
```

Поддерживаются `auto`, `cpu`, `cuda` и `cuda:N`. По умолчанию используется
`auto`: CUDA выбирается, если доступна в PyTorch, иначе — CPU. Для FSVC-профилей
`--device` игнорируется. Видимые GPU можно ограничить стандартной переменной
`CUDA_VISIBLE_DEVICES`, например:

```bash
CUDA_VISIBLE_DEVICES=2 dmaw --extract -i watermarked.wav -p loc256
```

## Запуск

Укажите режим `--embed` или `--extract`, путь к аудиофайлу через `-i` и профиль через
`-p`. Если профиль не задан, используется `loc256`.

```bash
dmaw --help
```

### Внедрение

Профили различаются полезной ёмкостью метки и минимальной длиной аудио для
внедрения:

| Профиль | Полезная ёмкость, бит | Синхробиты, бит | Минимальная длина аудио, с |
|---|---:|---:|---:|
| `sync72` | 64 | 8 | ≈ 0,810 |
| `loc64` | 64 | — | ≈ 0,810 |
| `loc256` | 256 | — | ≈ 3,257 |
| `sync256` | 240 | 16 | ≈ 3,257 |
| `fsvc-light` | 256 | — | ≈ 0,372 |
| `fsvc-medium` | 256 | — | ≈ 0,743 |
| `fsvc-hard` | 256 | — | ≈ 1,115 |

> **Примечание:** режим FSVC считается устаревшим и сохранён для совместимости.
> Для новых задач рекомендуется использовать нейросетевые профили.

Фактическая минимальная длительность FSVC зависит от частоты исходного файла.
Для нейросетевых профилей длительность указана после внутреннего
ресемплирования к 22 050 Гц: требуется не менее 80% длины окна модели, более
короткий хвост не внедряется. Значения рассчитаны по конфигурациям моделей v1.0.

Для FSVC-профилей передаётся 256-битная метка (32 байта):

```bash
dmaw --embed deadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeaf \
  -i test/original.wav -o test/watermarked-fsvc.wav \
  -p fsvc-hard --self-test
```

Для Sync-профилей приложение добавляет sync-слово автоматически.
Для `sync256` передавайте референс из 30 байт — sync-биты в нём не указываются.
Пример внедрения 256-битной метки в режиме `loc256`:

```bash
dmaw --embed deadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeaf \
  -i test/original.wav -o test/watermarked-loc256.wav \
  -p loc256 --self-test
```

`--self-test` извлекает метку из результата сразу после внедрения и выводит
метрики качества, BER и `Match`. Время выполнения указывается в итоговых
сообщениях о завершении внедрения и извлечения в режиме self-test.

По умолчанию многоканальный вход сводится в моно. С `--stereo` каждый канал
обрабатывается отдельно с одной и той же меткой, а выходной файл сохраняет
исходное количество каналов. Этот режим применяется и при извлечении: метка и
метрики выводятся отдельно для каждого канала.

```bash
dmaw --embed deadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeaf \
  -i stereo.wav -o watermarked-stereo.wav -p loc256 --stereo
dmaw --extract -i watermarked-stereo.wav -p loc256 --stereo
```

Формат выходного аудио определяется расширением `-o`: поддерживаются `.wav`,
`.wave`, `.flac`, `.ogg`, `.oga`, `.opus`, `.aif`, `.aiff`, `.au` и `.mp3`.
Например, для MP3 укажите `-o watermarked.mp3`. Формат должен поддерживаться
установленной библиотекой `soundfile/libsndfile`.

### Извлечение

Для извлечения укажите тот же профиль, что использовался при внедрении:

```bash
dmaw --extract -i test/watermarked-loc256.wav -p loc256 \
  -r deadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeafdeadbeaf
```

При извлечении используйте тот же профиль и режим обработки каналов, что и при
внедрении. При несовпадении результат может отличаться от внедрённой метки или
быть некорректным.

Параметр `-r / --reference` необязателен. Если он задан, команда дополнительно
выведет BER относительно переданной полезной метки и `Match`: `yes` при полном
совпадении, иначе `no`. Время выполнения обычного извлечения указывается в
итоговом сообщении о завершении.

### Профили

Аргумент `-p / --profile` принимает следующие значения:

* `fsvc-light`, `fsvc-medium`, `fsvc-hard` — FSVC с разными настройками
  устойчивости и незаметности;
* `sync72`, `loc64`, `loc256`, `sync256` — нейросетевые модели PyTorch.

Профиль выбирается из фиксированного списка. Для нейросетевых профилей параметр
`--model-version` выбирает версию из Hub-манифеста; без него используется
`latest`. FSVC не загружает модели, поэтому параметр версии к нему не применяется.

## Программный интерфейс

Задачи выбираются фабриками из `dmaw.tasks`; параметры профиля создаются через
`Settings.from_profile()`:

```python
from dmaw.settings import Settings
from dmaw.tasks import build_embed_task, build_extract_task, build_neural_tasks

settings = Settings.from_profile("loc256")
settings.neural.device = "cuda:0"  # допустимо также "cpu" или None (auto)
settings.neural.model_version = "v1.0"  # по умолчанию используется manifest latest
embed_task = build_embed_task(settings)
extract_task = build_extract_task(settings)
```

Если нужно использовать один загруженный нейросетевой coder для внедрения и
извлечения, создайте пару задач общей фабрикой:

```python
embed_task, extract_task = build_neural_tasks(settings)
assert embed_task.coder is extract_task.coder
```

Реализации алгоритмов находятся отдельно: `dmaw.algorithms.fsvc` и
`dmaw.algorithms.neural`.

## Метрики

При внедрении рассчитываются:

* **SNR** — отношение мощности сигнала к мощности внесённых искажений;
* **PESQ** — оценка качества речи в диапазоне примерно от 1 до 4,5;
* **STOI** — оценка разборчивости речи от 0 до 1.

При использовании `--self-test` или извлечении с `--reference` выводится
**BER** — доля ошибочных битов в извлечённой метке. Для FSVC также выводится **valid frames** — доля кадров,
в которых извлечена корректная метка.
