# Flow Corrector · обучение трёх вариантов коррекции

Запускай из корня репозитория в окружении с HumEnv. Все три команды используют VAE Bones, план таза и одни и те же 256 клипов валидации. Для каждого запуска нужен новый или пустой каталог. На шаге 0 тренер измеряет базовое исполнение VAE + BFM. Сравнивай с ним `rollout_loss` и поклиповые результаты по `record_id`.

`--space` определяет источник команд. При `m` на Bones тренер кодирует команды эталона и берёт среднее апостериорного распределения VAE. Если задан совместимый `--flow-checkpoint` в пространстве M, используются токены, предсказанные генератором. Для A и B также доступен прямой вход `--space z` без обоих аргументов VAE.

`--correction-space` задаёт место применения поправки. Для старых чекпоинтов и вызовов без новых параметров сохраняется полноразмерная поправка Z. Смена режима требует отдельного обучения. При дообучении через `--init-checkpoint` должны совпадать конфигурация корректора и веса кодека.

## A · Низкоранговая поправка Z

Актор выдаёт 32 координаты. Линейный слой без смещения разворачивает их в 256 компонент команды MetaMotivo. Его столбцы — главные направления Z, вычисленные по точечным командам на тренировочных клипах из `--stats-clips`. Базис сохраняется в чекпоинте и остаётся фиксированным при PPO. Логарифм вероятности рассчитывается в 32 координатах до преобразования. Сумма базовой команды и поправки нормируется через `project_z`. При `--z-rank 0` используется исходная полноразмерная политика.

```bash
python -m tex2bfm.models.flow_corrector.train \
  --cache-manifest /home/jovyan/Metamotivo/updated/TextMetamotivo/data/textmetamotivo_streaming_cache/cache/cache_manifest_w05_phases_official_v2.jsonl \
  --fb-source /home/jovyan/Metamotivo/metamotivo-M-1 \
  --vae-checkpoint runs/vae_bones_m1/best.pt \
  --vae-config runs/vae_bones_m1/vae_model_config.json \
  --space m --correction-space z --z-rank 32 \
  --conditioning plan --command-window 1 --future-frames 6 \
  --device cuda:1 --seed 42 --env-seed 42 --num-envs 8 \
  --steps 1000 --learning-rate 1e-5 --epochs 4 --minibatch 256 \
  --target-kl 0.03 --stats-clips 2048 --val-clips 256 --val-every 250 \
  --output-root runs/corrector_a_z32_bones
```

## B · Поправка действия

На каждом кадре к выходу замороженного BFM прибавляется вектор размера действия HumEnv. Итог ограничивается диапазоном среды. В NPZ команды `z_exec` совпадают с `z`. Фактически выполненные действия хранятся в `action`.

```bash
python -m tex2bfm.models.flow_corrector.train \
  --cache-manifest /home/jovyan/Metamotivo/updated/TextMetamotivo/data/textmetamotivo_streaming_cache/cache/cache_manifest_w05_phases_official_v2.jsonl \
  --fb-source /home/jovyan/Metamotivo/metamotivo-M-1 \
  --vae-checkpoint runs/vae_bones_m1/best.pt \
  --vae-config runs/vae_bones_m1/vae_model_config.json \
  --space m --correction-space action \
  --conditioning plan --command-window 1 --future-frames 6 \
  --device cuda:1 --seed 42 --env-seed 42 --num-envs 8 \
  --steps 1000 --learning-rate 1e-5 --epochs 4 --minibatch 256 \
  --target-kl 0.03 --stats-clips 2048 --val-clips 256 --val-every 250 \
  --output-root runs/corrector_b_action_bones
```

## C · Поправка токенов M

Политика получает текущий токен, живое наблюдение, команды и план. Один раз в начале блока она меняет текущий токен M. Декодер работает с полной последовательностью исходной длины, учитывает предыдущие правки и оставляет будущие токены исходными. Исполняется только текущий блок. Последний блок обрезается по длине клипа. Такой режим требует повторных проходов декодера и может быть медленнее A и B.

Для одной записи PPO награды блока суммируются с покадровым дисконтированием. Между полными блоками используется `gamma ** compression`. В NPZ `m_exec` содержит исправленные токены, `z_exec` содержит реально исполненные команды. Из-за временного контекста декодера однократное декодирование итогового `m_exec` может дать другие команды.

```bash
python -m tex2bfm.models.flow_corrector.train \
  --cache-manifest /home/jovyan/Metamotivo/updated/TextMetamotivo/data/textmetamotivo_streaming_cache/cache/cache_manifest_w05_phases_official_v2.jsonl \
  --fb-source /home/jovyan/Metamotivo/metamotivo-M-1 \
  --vae-checkpoint runs/vae_bones_m1/best.pt \
  --vae-config runs/vae_bones_m1/vae_model_config.json \
  --space m --correction-space m \
  --conditioning plan --command-window 1 --future-frames 6 \
  --device cuda:1 --seed 42 --env-seed 42 --num-envs 8 \
  --steps 1000 --learning-rate 1e-5 --epochs 4 --minibatch 256 \
  --target-kl 0.03 --stats-clips 2048 --val-clips 256 --val-every 250 \
  --output-root runs/corrector_c_m_bones
```

## Сравнение

В `metrics.jsonl` поле `transitions` считает шаги среды, `decisions` внутри `train` считает решения политики за один сбор. `mean_delta_rms` характеризует среднюю поправку без шума в координатах самой политики. Её масштаб между режимами напрямую несопоставим. `--target-kl` останавливает оставшиеся мини-батчи текущего обновления при превышении порога на очередном мини-батче. `kl_stopped` отмечает такие случаи. `final_kl` измеряется по всей собранной партии после обновления и может превысить порог.

В [ноутбуке](../../../notebooks/flow_corrector_compare.ipynb) верхний ряд показывает GT, BFM и VAE + BFM, нижний — A, B и C. Для оценки генерации по тексту нужна отдельная проверка с генератором. Команды выше проверяют трекинг известных движений.
