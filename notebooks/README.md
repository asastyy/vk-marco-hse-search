# Ноутбуки экспериментов

## Финальный запуск

[final-defense.ipynb](final-defense.ipynb) — единый ноутбук для защиты и пересчёта. В нём собраны функции, параметры, обучение, оценка и запись CSV. Для просмотра кода достаточно открыть его на GitHub. Для пересчёта укажите данные и веса в первой ячейке.

[bge-depth-l4.ipynb](bge-depth-l4.ipynb) — короткий запуск на Kaggle со скриптами из репозитория. [Команды воспроизведения](../submitted-bge/README.md).

## Эксперименты

Варианты Kaggle собраны в IPYNB. Репозиторий содержит код, конфигурацию запуска и отчёты. Подключите данные через Kaggle и задайте `VK_MARCO_REPO` для доступа к скриптам.

- [bge-depth](experiments/bge-depth.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-bge-depth-private)

- [bge-e5](experiments/bge-e5.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-bge-e5-pilot-private)
- [bge-submission](experiments/bge-submission.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-bge-submission-private)
- [bge-top24](experiments/bge-top24.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-bge-top24-private)
- [dense-full](experiments/dense-full.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-bm25f-e5-full-private)
- [fusion-full](experiments/fusion-full.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-bge-qwen-full-private)
- [fusion-pilot](experiments/fusion-pilot.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-bge-qwen-pilot-private)
- [passage-confirm](experiments/passage-confirm.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-passage-confirmation-private)
- [passage-evidence](experiments/passage-evidence.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-passage-evidence-private)
- [qwen-cached](experiments/qwen-cached.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-qwen-depth-private)
- [qwen-depth](experiments/qwen-depth.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-qwen-depth-private)
- [qwen-precompute](experiments/qwen-precompute.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-qwen-precompute-private)
- [top24-weighted](experiments/top24-weighted.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-top24-weighted-private)
- [vkmarco](experiments/vkmarco.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-reranking-private)
- [vkmarco-adapted](experiments/vkmarco-adapted.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-grade-aware-private)
- [vkmarco-adaptive-depth](experiments/vkmarco-adaptive-depth.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-adaptive-depth-private)
- [vkmarco-adaptive-l4](experiments/vkmarco-adaptive-l4.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-adaptive-depth-private)
- [vkmarco-adaptive-l4-cache](experiments/vkmarco-adaptive-l4-cache.ipynb) · [Kaggle](https://www.kaggle.com/code/asastii/vk-marco-adaptive-depth-private)

## Входные массивы для экспериментов со смешиванием

Для Fusion BGE + Qwen используйте `idf.npz`. Для BGE + E5 нужны также `signals.npz`. Оба файла создаёт [prepare_experiment_inputs.py](../scripts/prepare_experiment_inputs.py). `CACHE` указывает на кэш статистик, созданный `solution.py` из того же набора данных. Для второго массива сначала сохраните оценки E5 из подтверждающего запуска.

```bash
python scripts/dense_pilot.py "$DATA" "$CACHE" weights-e5 dense-confirmation.json \
  --confirm-pilot results/dense-pilot.json --scores dense-scores.npz
python scripts/prepare_experiment_inputs.py "$DATA" "$CACHE" prepared-inputs --dense-scores dense-scores.npz
```

Укажите абсолютный путь к `prepared-inputs` в `VK_MARCO_INPUTS` при запуске этих ноутбуков. Ноутбук Passage Confirmation использует `prepared.npz` из прогона предварительной подготовки. Его можно создать командой `python solution.py --bge-depth "$DATA" --prepare-output prepared.npz`.
