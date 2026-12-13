# Tex2BFM

Генерация движения по тексту через FB-команды и физическое исполнение в HumEnv.

| Что запускать | Пакет | Команда |
|---|---|---|
| W05, компактная и глубокая конфигурации | tex2bfm/models/w05 | tex2bfm-w05 |
| W05 с Qwen или LLM2Vec на лету | tex2bfm/models/w05 | tex2bfm-w05-online |
| Root/Body Flow | tex2bfm/models/root_body | tex2bfm-root-body |
| Диффузия в m с планом таза | tex2bfm/models/latent_diffusion | tex2bfm-latent-diffusion |
| Семантический VAE для FB-команд | tex2bfm/models/vae | tex2bfm-vae |
| Суррогат исполнения z → R | tex2bfm/models/rollout_surrogate | tex2bfm-rollout-surrogate |

Загрузчики находятся в `tex2bfm/data`, FB и HumEnv-роллауты в `tex2bfm/physics`, энкодеры в `tex2bfm/text`, оценка в `tex2bfm/evaluation`. Снимок MetaMotivo и его лицензия находятся в `tex2bfm/_vendor/metamotivo`.

## Установка

Из корня репозитория в отдельное Python-окружение. Для GPU установи подходящую сборку PyTorch. Базовый пакет использует кешированные текстовые признаки. Дополнение `text` нужно для свободных промптов и онлайн Qwen. Для онлайн LLM2Vec используй `.[llm2vec,text]`.

~~~bash
python -m pip install -e '.[text]'
tex2bfm-w05 --help
tex2bfm-root-body --help
~~~

## Данные и веса

Сложи JSONL и упомянутые в нём HDF5 в одну папку с сохранением относительных путей. Для существующего W05 нужны FB с `model.safetensors` и `config.json`, VAE с записанным при обучении JSON и для дообучения или оценки соответствующий `.pt` генератора. Можно использовать старые `run_config.json` и переопределять пути к артефактам через CLI.

~~~bash
tex2bfm-check-cache assets/bones/cache_manifest_w05_phases_official_v2.jsonl
~~~

`assets/bones/shard0_dev.jsonl` выбирает только локальные записи из первого шарда, включая связанные ссылки на фазы. Его можно использовать для проверки загрузки. Для обучения на официальном train нужен полный кеш из 298 шардов. Датасеты и веса хранятся вне Git.

## W05

По умолчанию используются конфигурации `compact.json` и `training.json`. Для 24 блоков укажи `--generator-config tex2bfm/models/w05/deep.json`, для фаз — `tex2bfm/models/w05/phase.json`. Для warm-start укажи `--mode finetune --init-checkpoint ...` и конфиг исходной архитектуры.

~~~bash
tex2bfm-w05 --mode scratch \
  --cache-manifest assets/bones/cache_manifest_w05_phases_official_v2.jsonl \
  --fb-source assets/fb \
  --vae-config assets/vae/vae_model_config.json --vae-checkpoint assets/vae/best.pt \
  --batch-size 32 --steps 5000 --val-every 1000 --val-max-batches 16 \
  --output-root runs/w05
~~~

Для DATASET_V2 передай `--dataset assets/DATASET_V2.hdf5` вместо `--cache-manifest`. Для обучения с предиктором исполнения добавь `--reference-model` и, при необходимости, `--reference-loss-weight`. Предиктор должен соответствовать хешам FB и VAE, FPS и схеме HumEnv. Онлайн-маршрут принимает те же параметры манифеста плюс `--text-encoder qwen` или `--text-encoder llm2vec`.

~~~bash
tex2bfm-evaluate --old-run-dir runs/w05 --generator-checkpoint best.pt \
  --free-only --no-free-video --cfg 1 2 5 --prompt-steps 150 \
  --prompts tex2bfm/models/root_body/turn_prompts.json --output-root runs/w05_eval
~~~

Для оценки на эталонах убери `--free-only --prompts ...` и укажи `--cache-manifest` с тем же манифестом и `--task` по одному разу на каждый фиксированный ID dev. Оценка сохраняет отдельно эталон через FB, реконструкцию через VAE и генерацию. Для роликов опусти `--no-free-video`.

## Диффузия в m

Один замороженный LLM2Vec, DDPM в латентах VAE и исполнение через FB. В варианте B денойзер на каждом шаге строит план таза и использует его для прогноза чистого латента. A обучается без головы корня, C учит голову без передачи плана второй стадии, D добавляет потери по декодированным командам и их разностям. Укажи один файл `--text-cache` во всех вариантах для повторного использования эмбеддингов. Для первой подготовки кеша установи пакет с дополнением `.[llm2vec]` и обеспечь доступ к базовой Llama и снимкам LLM2Vec.

~~~bash
tex2bfm-latent-diffusion --variant B \
  --cache-manifest assets/bones/cache_manifest_w05_phases_official_v2.jsonl \
  --fb-source assets/fb --vae-config assets/vae/vae_model_config.json \
  --vae-checkpoint assets/vae/best.pt --text-cache runs/bones_llm2vec.safetensors \
  --output-root runs/latent_b

tex2bfm-sample-latent-diffusion --checkpoint runs/latent_b/best.pt \
  --fb-source assets/fb --vae-config assets/vae/vae_model_config.json \
  --vae-checkpoint assets/vae/best.pt --prompt "A person turns to the left." \
  --output runs/latent_b/turn.npz
~~~

Для проверки на первом шарде используй `assets/bones/shard0_dev.jsonl` и отдельный кеш. Можно переопределить `--steps`, `--batch-size`, `--stats-clips` и `--val-clips`. Флаг `--config` принимает частичные разделы `model` и `training`, значения по умолчанию лежат в `tex2bfm/models/latent_diffusion/config.json`. `--text-device` задаёт устройство подготовки текста. Тренер сохраняет EMA-чекпоинты и выбирает `best.pt` по ошибке денойзинга на фиксированном шуме. Качество движения оценивай по исполнению. Семплер сохраняет `m`, команды `z`, план на узлах и фактическую траекторию HumEnv. `--disable-plan` отключает вход плана на тех же весах.

## Root/Body Flow

~~~bash
tex2bfm-root-body \
  --cache-manifest assets/bones/cache_manifest_w05_phases_official_v2.jsonl \
  --steps 5000 --val-every 1000 --output-root runs/root_body

tex2bfm-evaluate-root --checkpoint runs/root_body/best.pt --fb-source assets/fb \
  --cfg 1 2 5 --prompt-steps 150 --output-root runs/root_body_eval
~~~

Стандартные пробы загружаются из `turn_prompts.json` рядом с моделью. В NPZ оценки сохраняются план и исполнение.

## VAE и суррогат

~~~bash
tex2bfm-vae --mode scratch \
  --cache-manifest assets/bones/cache_manifest_w05_phases_official_v2.jsonl \
  --fb-source assets/fb --batch-size 32 --steps 5000 --output-root runs/vae

python -m tex2bfm.training.refine_rollouts --help
tex2bfm-rollout-surrogate --help
python -m tex2bfm.evaluation.surrogate_gradient --help
~~~

VAE также принимает `--dataset`. CEM-сборщик рассчитан на монолитный HDF5 и формирует коллекцию для обучения суррогата. Генератор может использовать совместимый суррогат и на манифесте. Команды для подготовки фаз и split доступны через `python -m tex2bfm.data.build_phases --help` и `python -m tex2bfm.data.prepare_split --help`.

## Проверка переноса

~~~bash
python -m unittest discover -s tests
~~~

Для сравнения с прежним W05 используй те же FB, VAE, JSON, seed, CFG, длительность и старт HumEnv. Для LLM2Vec перенесена реализация из Kimodo, использованная исходным запуском. Для оценки с онлайн-чекпоинтами сохрани ревизии текстовых моделей и соответствующий `run_config.json`.

Подробнее о [переносе](docs/migration.md).
