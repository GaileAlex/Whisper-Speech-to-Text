# Whisper Speech-to-Text

Speech recognition for [gaile.ee](https://gaile.ee/) (project [CV](https://github.com/GaileAlex/cv)): the voice
messages of the chat, their fluency analysis and the audio files of the speech-to-text page (up to hours long).
An audio file goes in, the text with timestamps comes out.
Runs on the GPU of the host with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and the Whisper
`large-v3` model; Estonian goes to a Whisper fine-tuned for Estonian by TalTech
([whisper-large-v3-turbo-et-verbatim-2604](https://huggingface.co/TalTechNLP/whisper-large-v3-turbo-et-verbatim-2604)).

## 🏗 Architecture

```
cv-app ──► cv-whisper-app (Spring Boot, :8389) ──► cv-whisper (Python, :5001) ──► GPU
```

- **cv-whisper-app** (`src/`) - the API for CV: takes the upload (up to 200 MB, streamed to disk), maps the language
  tag (`et-EE` → `et`), passes the file on and the errors of the Python service back (the progress of a long file
  as a stream); metrics and the traceId of CV.
- **cv-whisper** (`whisper-service/`) - Flask + gunicorn: ffmpeg converts the input (audio containers only) to 16 kHz
  mono WAV, faster-whisper transcribes it, Silero VAD finds the intervals of speech. A model is loaded on its first
  request (the main one also ahead of it by `/warmup`) and unloaded after 30 minutes without requests (the GPU memory
  is free for the other services in between). The requests run in parallel on a model: CTranslate2 takes their work
  batch by batch, so a voice message waits a couple of seconds behind a long file, not the whole file.
- Estonian (`et`, given or detected by `large-v3`) is decoded by the TalTech model: on FLEURS (2026-10-12) 5.7% of
  words wrong instead of 18.2% (`large-v3` splits compound words and garbles endings), 3.5 times faster. It writes
  numbers as words ("kahe tuhande üheteistkümnendal") and its English is worse, so the other languages stay on
  `large-v3`.
- A long file is cut into 30 s chunks of speech decoded in batches (6 times faster than the sequential decoding of
  a voice message); chunks that lost a sentence are found by the word timestamps and decoded again the sequential way.

## 🛠 Technologies

- **Java 25** with **Spring Boot 4.1** - Spring MVC on virtual threads, RestClient (JDK HttpClient), Actuator,
  Micrometer Tracing
- **Python 3.12** - faster-whisper 1.2 (CTranslate2 4.9), Flask, gunicorn; pyannote.audio 4.2 (torch) for who speaks
  when in a file
- **NVIDIA CUDA 12.9 + cuDNN 9**, models `large-v3` and the Estonian `large-v3-turbo` of TalTech in `float16`
- **ffmpeg** - decoding of the audio formats
- **Docker Compose** - both services on the network `kokoro-net` of CV

## 📋 Prerequisites

- **NVIDIA GPU** (Blackwell needs CUDA 12.8+) and a driver for CUDA 12.9; Docker with GPU support
  (Docker Desktop on WSL 2 or the NVIDIA Container Toolkit)
- The Docker network `kokoro-net`: CV creates it, so CV goes up first (or `docker network create kokoro-net`)
- About 4 GB of GPU memory while the main model is loaded, 2 GB more while the Estonian one is, 3-4 GB more while a
  long file is decoded in a batch of 8 (the batch is smaller when less is free), up to 2.7 GB while the speakers of
  a file are told apart (after its decoding); 4.6 GB of disk for the models in the volume `hf-cache`
- The diarization model in the volume `diarization-model` (below), put there by hand once

Development: **Java 25**; Maven comes with the wrapper (`mvnw`).

## 🚀 Running

```bash
docker compose up -d --build
```

- `cv-whisper-app` is published on `127.0.0.1:8389`, `cv-whisper` on `127.0.0.1:5001` (only the host itself; CV
  reaches them over `kokoro-net`).
- The models (~3 GB and 1.6 GB) are kept in the volume `hf-cache` (the Hugging Face cache), so a new container or
  image downloads nothing. Each model is pinned to a revision (`MAIN_MODEL`, `LANGUAGE_MODELS` in `whisper_api.py`):
  a model is downloaded only when the volume does not have it, a new model or a new revision set there, and its load
  asks the Hub nothing. A missing model is downloaded by the first request that needs it, which then waits minutes:
  on a new host or after a new revision fetch them ahead:

  ```bash
  docker compose run --rm whisper python -c "import whisper_api as w; w.model_path(w.MAIN); [w.model_path(k) for k in w.LANGUAGE_MODELS]"
  ```
- Not a folder of the host: through the folder of Windows (9p of Docker Desktop) the main model took 14 s to read,
  from the volume 2 s.
- The volume `cuda-cache` keeps the CUDA kernels compiled for the GPU: without it the first request after a new
  container takes ~25 s longer.
- The first request after a start or an idle half hour loads the model (1-2 s).
- The speakers of a file (`speakers=` of `/transcribe-file`) are told apart by
  [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
  (CC-BY-4.0, by pyannote). It is gated: accept its conditions with a Hugging Face account, download `config.yaml`,
  `segmentation/pytorch_model.bin`, `embedding/pytorch_model.bin`, `plda/plda.npz` and `plda/xvec_transform.npz` of
  revision `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee` into a folder `community-1` with these subfolders, and copy it
  into the volume once (the build and the service download nothing; without it a file with speakers gets its text
  without them and the log says why):

  ```bash
  docker run --rm -v whisper_diarization-model:/m -v "<folder with community-1>:/src:ro" busybox cp -r /src/community-1 /m/
  ```

  The volume is created by `docker compose up` (or ahead with `docker volume create --label
  com.docker.compose.project=whisper --label com.docker.compose.volume=diarization-model whisper_diarization-model`).

### Development

```bash
./mvnw spring-boot:run -Dspring-boot.run.profiles=dev
```

The `dev` profile listens on 8395 (Actuator on 8396) and calls the Python service at `http://localhost:5001`
(`WHISPER_URL`), e.g. the container of `docker compose up -d whisper`.

## 📚 API

### `POST /transcribe/{lang}`

A voice message. `lang`: `en-US`, `et-EE`, `ru`, ...; `none` - the language is detected. `multipart/form-data`:

| Field    | Required | Description                                                                   |
|----------|----------|-------------------------------------------------------------------------------|
| `file`   | yes      | audio in a format ffmpeg reads (webm, mp3, m4a, ogg, wav, flac, ...)          |
| `speech` | no       | `true` - also the intervals of speech (see below)                             |
| `words`  | no       | `true` - also the times of the words (`words`: `start`, `end`, `word`)        |
| `prompt` | no       | the words the speech is expected to have, given to the model as the text before it (the numbers drill of CV: the number words, so a single "kolm" is not heard as "palun"); at most 1000 characters |

```bash
curl -F file=@answer.webm -F speech=true http://localhost:8389/transcribe/en-US
```

```json
{
  "text": "Yesterday I went to the market. Then I met an old friend.",
  "language": "en",
  "segments": [
    {"start": 0.0, "end": 2.6, "text": "Yesterday I went to the market."},
    {"start": 3.8, "end": 5.9, "text": "Then I met an old friend."}
  ],
  "speech": [
    {"start": 0.21, "end": 2.48},
    {"start": 3.69, "end": 5.83}
  ]
}
```

- `segments` - Whisper's segments, seconds from the start.
- `speech` - only with `speech=true`: the intervals of speech found by the VAD (silences from 250 ms, no padding);
  the gaps between them are the pauses. Whisper's own timestamps stretch the words over the pauses, so CV measures
  the pauses and the tempo of the speaker by these intervals.

Errors come as `{"error": "..."}`:

| Status | When                                                         |
|--------|--------------------------------------------------------------|
| 400    | ffmpeg cannot decode the file                                |
| 413    | longer than 3 hours (`reason` `too_long`, with `seconds`)    |
| 500    | the transcription failed                                     |
| 502    | the Python service is not reachable                          |
| 504    | no answer within `whisper.timeout` (100 minutes)             |

A request without `file` gets the standard 400 of Spring Boot.

### `POST /transcribe-file/{lang}?maxSeconds=10800[&speakers=auto|2..8]`

A long audio file (`multipart/form-data`, field `file`). With `speakers` the voices are told apart: the number of
the people, or `auto` to find it. A file that cannot be taken is refused at once with
`{"error", "reason"}`: 400 `decode` (not an audio file ffmpeg reads), 415 `video` (has a video track), 413
`too_long` (longer than `maxSeconds`, with `seconds`). Otherwise the answer is a stream of JSON lines
(`application/x-ndjson`):

```
{"stage": "converting"}
{"stage": "recognizing", "progress": 0}
{"stage": "recognizing", "progress": 0.412}
{"stage": "checking"}
{"stage": "speakers", "progress": 0.73}
{"result": {"text": "...", "language": "et", "duration": 3184.7, "speakers": 2, "segments": [{"start": 0.1, "end": 4.6, "text": "...", "speaker": 1}]}}
```

`segments` are subtitles of up to 6 s made of the word timestamps. With `speakers` a subtitle ends where the voice
changes and has `speaker` (1, 2, ... in the order they first speak); `speakers` of the result is their number. The
voices are found by `diarize.py` (pyannote community-1, language-independent): a process of its own that loads the
model while the file is decoded and works on the GPU after the decoding, about 1.5 minutes for an hour of audio; the
`speakers` stage is that work. Without the number (`auto`) a group with less than 5% of the speech and less than 15 s
is joined to the most similar voice. An error after the start comes as the last
line, `{"error", "reason"}`: `decode`, `too_long`, or `internal` for any other failure. Closing the connection stops the work.

### `POST /warmup`

Starts loading the main model and answers at once: `{"loaded": true}` when it is loaded already. CV calls it when
the microphone is pressed, so the recording does not wait for the load (1-2 s). The Estonian model is loaded by
the first Estonian recording.

## 📝 Configuration

`whisper-service` (environment of the container):

| Variable                | Default        | Description                                                     |
|-------------------------|----------------|-----------------------------------------------------------------|
| `WHISPER_DEVICE`        | `cuda`         | `cuda` or `cpu`                                                 |
| `WHISPER_COMPUTE_TYPE`  | `float16`      | CTranslate2 compute type (`int8_float16`: 20% slower, 1.7 GB less GPU memory) |
| `WHISPER_BEAM_SIZE`     | `5`            | 1 = greedy (faster), 5 = beam search (fewer errors in noise)    |
| `WHISPER_IDLE_TIMEOUT`  | `1800`         | seconds without requests before a model is unloaded             |
| `WHISPER_MAX_VOICE_SECONDS` | `10800`    | the longest audio of `/transcribe`                              |
| `WHISPER_MAX_FILE_SECONDS` | `14400`     | the longest audio of `/transcribe-file`                         |
| `DIARIZATION_DEVICE`    | `cuda`         | where `diarize.py` works (on the CPU an hour of audio takes ~40 min) |
| `DIARIZATION_MODEL`     | `/opt/diarization/community-1` | the folder of the pipeline (the volume `diarization-model`) |
| `PYANNOTE_METRICS_ENABLED` | `false`     | set in the image: no usage metrics to pyannote.ai               |

Spring Boot (`src/main/resources/application.yml`):

| Property                         | Value                   | Description                                         |
|----------------------------------|-------------------------|-----------------------------------------------------|
| `whisper.url` (`WHISPER_URL`)    | `http://cv-whisper:5001`| the Python service                                  |
| `whisper.timeout`                | `100m`                  | keep in sync with gunicorn `--timeout`              |
| `spring.servlet.multipart.max-file-size` | `200MB`         | the largest upload                                  |

## 📈 Monitoring

Collected by the project [observability](https://github.com/GaileAlex/observability) (Grafana, Loki, Prometheus):

- `/actuator/health` and `/actuator/prometheus` of cv-whisper-app on the management port 8081 (inside the Docker
  network only), with the histogram of the transcription times;
- `[traceId-spanId]` in the log lines of cv-whisper-app: the traceId of the request of CV (`traceparent` header),
  so one search finds a voice message in the logs of both projects; nothing is exported;
- the Python service logs one line per transcription: file, language, model, length of the audio, time; for a long
  file also the chunks, the batch and the repaired chunks.

## 🧪 Testing

```bash
./mvnw verify
```

Unit tests of the controller (`@WebMvcTest`, the Python service mocked), of the request to the Python service
(`MockRestServiceServer`) and of the language mapping.

## 🔐 Dependencies

- GitHub Dependabot alerts and security updates are on; the automatic dependency submission reports the Maven
  dependencies the Spring Boot BOM brings (Tomcat, Jackson, ...), not only the ones in `pom.xml`.
- `pom.xml` may override versions of the Boot BOM (`tomcat.version`, `jackson-bom.version`) for an advisory that the
  current Boot release does not fix yet: drop the override when Boot catches up.
- `whisper-service/requirements.txt` pins the direct Python dependencies and PyAV (version 19 breaks
  faster-whisper 1.2.1, see the comment there); the other transitive ones (numpy, onnxruntime, huggingface-hub, ...)
  are the latest compatible at the time of the image build. A check of a running container:
  `docker exec cv-whisper pip freeze` against [OSV](https://osv.dev/).
