# Лабораторная работа № 3. Разработка генеративной модели

Сравниваю собственный двухслойный Transformer с [DistilGPT2](https://huggingface.co/distilbert/distilgpt2) на [Tiny Shakespeare](https://huggingface.co/datasets/karpathy/tiny_shakespeare). Обе модели используют одни и те же окна из 64 токенов GPT-2 BPE.

## Запуск в Windows PowerShell

Понадобятся Python 3.11 и свободное место для PyTorch, весов и контрольных точек. Для видеокарты NVIDIA с подходящим драйвером использовал сборку CUDA 12.8.

```powershell
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe fetch.py
.\venv\Scripts\python.exe -u lab03.py
```

Для запуска с окном вывода и автоматическими снимками этого окна в Windows последнюю команду можно заменить на следующую.

```powershell
.\venv\Scripts\python.exe monitor.py .\venv\Scripts\python.exe lab03.py
```

Загрузчик скачивает исходный input.txt по ссылке из tiny_shakespeare.py и файлы DistilGPT2. Для новых весов проверяет SHA-256 по метаданным Hugging Face. После загрузки обучение работает локально.

## Что сохраняется

В каждой папке run_… находятся характеристики компьютера, обучающие и валидационные окна, история потерь и перплексии, графики, лучшие веса по validation loss и примеры генерации. Для сравнения стратегий используются последние эпохи. Лучший по валидации вариант может отличаться.

Изначально разделяю текст около границы 90% по пустой строке. Затем беру начало каждой части. На GPU использую 3072 обучающих окна, на CPU — 768. Проверка всегда по 128 окнам. Размер батча соответственно 8 или 4. Время измеряется только для обучающих шагов, без проверки, генерации и сохранения файлов. Видеопамять измеряется через torch.cuda.max_memory_allocated.

Для каждой модели сравниваю greedy, temperature, top-k и top-p на трёх началах реплик. В случайных режимах запускаю каждый пример с тремя начальными значениями генератора. Distinct-n усредняется по продолжениям без промпта. Повторяемость равна 1 − distinct-n.
