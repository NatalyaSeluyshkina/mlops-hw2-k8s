# ДЗ2: MNIST MLP в Kubernetes

Сервис из ДЗ1 ([dacorvo/mnist-mlp](https://huggingface.co/dacorvo/mnist-mlp) по Open Inference
Protocol v2, REST) развёрнут в Kubernetes. Сделаны все пункты задания, включая три дополнительных.

## Запуск

Нужны Docker, `kubectl`, [kind](https://kind.sigs.k8s.io) и [uv](https://docs.astral.sh/uv/).

```bash
cluster/setup.sh
```

Скрипт создаёт кластер kind `mlops`, ставит metrics-server (без него HPA не видит CPU), собирает
образы `mnist-oip:2.0.0` и `mnist-oip:2.1.0` и загружает их в узел. Реестр не нужен, но в другом
кластере этих образов не будет. Затем:

```bash
kubectl create namespace inference-demo
```

```bash
kubectl apply -n inference-demo -f k8s/
```

```bash
kubectl -n inference-demo rollout status deployment/inference
```

## Сдача программой преподавателя

Программа `hw2-<ОС>-<архитектура>` запускается из этого каталога: она читает `check.yaml`
и `examples/`. Режимы:

| Команда | Что делает |
|---|---|
| `hw2 -no-upload` | проверяет уже развёрнутый Deployment `inference` в текущем кластере, ничего не отправляет |
| `hw2 -no-upload -manifests` | применяет `k8s/` во временном namespace и проверяет его, ничего не отправляет |
| `hw2` | проверяет развёрнутый сервис и отправляет отчёт в S3 курса; расходует попытку |

Перед зачётным запуском:

1. В кластере должен быть ровно один Deployment `inference`, развёрнутый из `k8s/` (раздел «Запуск»).
   После `scripts/check.py` дождитесь, пока удалится namespace `inference-check-*`, иначе программа
   найдёт два Deployment и остановится.
2. Тест обновления ищет предыдущий образ в истории Deployment, поэтому один раз обновите и откатите
   сервис (раздел «Обновление и откат»). Без этого задание засчитывается как пропущенное.
3. Прогоните `hw2 -no-upload` и убедитесь, что результат 13 из 13.

Параметры теста базы программа берёт из двух мест: `db` в `check.yaml` для режима `-manifests`
и ключ `db.json` в ConfigMap `inference-config` для проверки развёрнутого сервиса. В режиме
`-manifests` она меняет изображение командой `redis-cli SET` в поде `feature-db`, а при проверке
развёрнутого сервиса поднимает свой Redis и передаёт копии сервиса адрес и пароль через `DB_HOST`
и `DB_PASSWORD`. Оба описания генерирует `scripts/make_examples.py`.

Своя, более подробная проверка тех же критериев во временном namespace, около 3 минут:

```bash
uv run python scripts/check.py
```

## Запросы

```bash
kubectl -n inference-demo port-forward service/inference 8080:8080
```

Метаданные модели и сервера, во втором терминале:

```bash
curl -s localhost:8080/v2/models/mnist-mlp; curl -s localhost:8080/v2
```

Inference по пикселям, ответ `label` равен 7:

```bash
curl -s -H 'Content-Type: application/json' -d @examples/request.json localhost:8080/v2/models/mnist-mlp/infer
```

Inference по признакам из базы: в запросе только `entity_id`, изображение хранится в Redis.

```bash
curl -s -H 'Content-Type: application/json' -d @examples/request-features.json localhost:8080/v2/models/mnist-mlp/infer
```

Внутри кластера сервис доступен по адресу `http://inference:8080`.

## Что где лежит

| Файл | Содержимое |
|---|---|
| `k8s/deployment.yaml` | Deployment `inference`: две реплики, ресурсы, пробы, том только для чтения |
| `k8s/service.yaml` | ClusterIP Service `inference`, порт 8080 |
| `k8s/configmap.yaml` | `inference-config`: `MODEL_NAME` и `MODEL_PATH` |
| `k8s/pvc.yaml`, `k8s/job.yaml` | том `inference-data` и Job `model-download` |
| `k8s/hpa.yaml` | HPA `inference`: 2-3 реплики, цель 60% CPU |
| `k8s/secret.yaml` | `inference-db`: пароль тестовой базы, ключ `DB_PASSWORD` |
| `k8s/feature-db.yaml`, `k8s/feature-db-init.yaml` | тестовый Redis и три изображения в нём |
| `check.yaml` | параметры для программы проверки курса |
| `scripts/make_examples.py` | генерирует примеры запросов, данные Redis и `db.json` |
| `cluster/` | создание кластера и metrics-server |

## Как это работает

- **Модель не входит в образ.** Job скачивает зафиксированную ревизию с Hugging Face, сверяет sha256
  и кладёт файл на том. При повторном запуске готовый файл не скачивается.
- **Порядок применения манифестов не важен.** Реплика стартует сразу и ждёт файл. Пока модель не
  загружена, `/v2/health/ready` отвечает 503, а `/v2/health/live` отвечает 200, поэтому под не
  получает трафик, но и не перезапускается.
- **`MODEL_NAME` входит в путь.** После смены имени в ConfigMap и `kubectl rollout restart` модель
  доступна как `/v2/models/<новое имя>`, старое имя возвращает 404.
- **Версия образа** видна в поле `version` ответа `/v2` и в `properties.service_version` метаданных
  модели. Код у 2.0.0 и 2.1.0 одинаковый, различается только версия, вшитая при сборке.
- **База не влияет на готовность.** Если Redis недоступен, запросы по `entity_id` получают 503,
  а запросы с пикселями работают.

## Обновление и откат

```bash
kubectl -n inference-demo set image deployment/inference inference=mnist-oip:2.1.0
```

```bash
kubectl -n inference-demo rollout undo deployment/inference
```

## Изменение признаков

Изображение объекта `N` хранится в Redis под ключом `image:N`: 784 пикселя 0-255 в виде hex-строки
(или сырых байтов). Пароль Redis берёт из Secret через `--requirepass $(DB_PASSWORD)`, сервис
получает его из того же Secret. Команда из `check.yaml` (`db.mutate`) записывает объекту 1
изображение двойки, и тот же запрос вместо 7 возвращает 2:

```bash
kubectl -n inference-demo exec deploy/feature-db -- sh -c 'redis-cli SET image:1 "$(redis-cli GET image:2)"'
```

Redis работает без сохранения на диск: после пересоздания пода возвращаются исходные изображения.

## Ограничения

- Том `ReadWriteOnce` рассчитан на кластер из одного узла. Если узлов несколько, нужен
  `ReadOnlyMany` или `ReadWriteMany`.
- Пароль в `k8s/secret.yaml` тестовый, проверка подставляет свой временный. Если сменить его после
  запуска, перезапустите `feature-db` и `inference`.

## Разработка

```bash
uv run pytest && uv run ruff check .
```

Удалить кластер:

```bash
kind delete cluster --name mlops
```
