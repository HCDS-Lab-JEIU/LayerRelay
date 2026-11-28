# LayerRelay

**그래픽카드 메모리에 다 담기지 않는 AI 모델도 조금씩 불러와 내 컴퓨터에서 실행할 수 있습니다.**

## 프로젝트 소개

고성능 서버에서 학습하고 실행하는 모델이 커지면서, 공개된 가중치를 내려받아도 가정용 GPU 메모리에 다 담을 수 없는 경우가 생깁니다. 이런 모델을 쓰려면 서버를 빌리거나, 가중치의 정밀도를 낮춘 양자화 모델이나 큰 모델의 동작을 학습한 작은 모델(지식 증류)을 선택할 수 있습니다. 원본 가중치로 결과를 재현하거나 여러 번 실험해야 하는 개인과 연구실에는 서버 비용과 장비 접근성이 걸림돌이 됩니다.

LayerRelay는 **이미 가진 GPU에서 원본 가중치로 대형 모델을 실행하고, 메모리 제약 때문에 늘어나는 추론 시간을 최소화하는 것**을 목표로 시작했습니다. 현재는 추론을 지원합니다. 학습에서는 역전파에 쓸 중간값과 기울기, 옵티마이저 상태까지 보관해야 하므로, 같은 아이디어를 어디까지 적용할 수 있는지는 후속 연구 과제입니다.

LayerRelay는 순서대로 실행되는 블록으로 나눌 수 있는 PyTorch 모델의 추론을 지원합니다. 입력·출력 모듈은 GPU에 두고 중간 가중치는 디스크에서 읽어 고정 크기의 GPU 슬롯에 복사합니다. 디노이징처럼 같은 블록을 여러 번 호출하면 슬롯에 남긴 가중치를 다음 스텝에 재사용합니다.

![디스크의 가중치가 고정 페이지 호스트 버퍼를 거쳐 GPU의 상주 슬롯과 스트리밍 슬롯으로 이동하는 과정](docs/figures/overview-memory.png)

[이미지 생성 실험의 입력·출력, 추론 시간과 메모리 비교 보기](#이미지-한-장을-만드는-데-필요한-시간과-메모리)

## 프로젝트 구조

```text
layerrelay/           추론 실행기, 스케줄러, 실행 구조 분석
examples/             모델 다운로드 없이 실행하는 데모
benchmarks/           T5·LTX 실험과 모델 경로 설정
  results/t5/         T5 측정 기록
  results/ltx/        LTX 디노이징 측정 기록
tests/                회귀 테스트
models/               로컬 임베딩과 임시 샤드 (Git 제외)
```

## 설치와 첫 실행

Python 3.11과 PyTorch 2.8에서 검증했습니다. 저장소를 클론한 뒤 선택한 Python 환경에서 실행하세요. GPU를 사용할 때는 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에서 환경에 맞는 CUDA 빌드를 선택하세요.

```sh
git clone https://github.com/HCDS-Lab-JEIU/LayerRelay.git
cd LayerRelay
python -m pip install torch numpy
python -m examples.demo --device cpu --pool-mib 6 --verify
```

CUDA 환경에서는 다음 명령을 사용합니다.

```sh
python -m examples.demo --device cuda --pool-mib 6 --verify
```

데모가 임시 가중치 파일을 생성하므로 별도의 체크포인트 다운로드 없이 실행할 수 있습니다. 크기가 다른 잔차 블록 18개를 스트리밍하고, 배치 1·4에서 전체 상주 모델과 결과가 일치하는지 검사합니다. 출력에는 슬롯 수, 슬롯당 바이트, 배치별 최대 절대 오차가 표시됩니다.

`--width`, `--layers`로 예제를 확장할 수 있습니다. 큰 모델은 `--verify`를 생략해 스트리밍 경로만 실행하세요. 예제 생성에는 블록 파일 전체를 담을 임시 디스크 공간이 필요합니다. CPU에서 기능을 확인하려면 `--device cpu`를 사용하세요.

## 내 컴퓨터에 맞게 메모리 풀 설정하기

실행기를 만들 때 **중간 레이어의 가중치를 GPU에 얼마나 보관할지** 정할 수 있습니다. 아래 두 명령 중 하나를 선택하세요.

```sh
python -m examples.demo --device cuda --pool auto
python -m examples.demo --device cuda --pool 512MB
```

**VRAM이 512 MB 남아 있다면 풀에 512 MB를 전부 배정하면 안 됩니다.** `--pool`은 중간 가중치만 제한합니다. 아래 T5 실험에서 `512MB`를 지정했을 때 실제 풀은 368 MiB였고, 입력 임베딩만 약 251 MiB를 더 사용했습니다. 출력 레이어와 연산 중간값까지 합쳐 PyTorch가 최대 630 MiB를 사용하고 646 MiB를 예약했습니다. 여기에 CUDA 자체와 다른 프로그램도 VRAM을 씁니다. 가장 큰 입력과 배치로 시험해 풀 밖의 사용량과 여유 공간을 먼저 남겨 두세요. `auto`도 입력 크기별 최대 사용량까지 보장하지는 않습니다. MB는 10⁶바이트, MiB는 2²⁰바이트입니다.

| 원하는 설정 | `--pool`에 넣을 값 |
| --- | --- |
| 현재 GPU 여유 메모리에 맞춰 자동 결정 | `auto` |
| 고정 상한 | `512MB`, `1GB`, `2GB`, `4GB`, `8GB` 등 |

`auto`는 입출력 레이어를 GPU에 올린 뒤 CUDA가 보고하는 **여유 VRAM의 절반**을 풀의 상한으로 잡습니다. 초기화 시 한 번 결정하며, 나머지 공간은 활성값과 연산에 쓸 여유로 둡니다. 입력 크기, 다른 프로그램의 사용량, 별도로 설정한 프로세스 한도에 따라 실제로 가능한 크기는 달라집니다. CPU에서는 고정값을 사용하세요.

고정값은 **최대치**입니다. 모델이 작으면 실행기는 필요한 만큼만 할당합니다. 가장 큰 중간 블록 하나는 상한 안에 들어가야 합니다. GPU에는 풀 외에도 입출력 가중치와 활성값이 필요하고, 호스트 RAM에는 실제 풀과 같은 크기의 복사용 버퍼를 둡니다. 예를 들어 8 GB GPU에서 `--pool 8GB`를 지정하면 연산 공간이 부족할 수 있습니다.

```python
from layerrelay import StreamingModel

runner = StreamingModel(input_layer, output_layer, blocks, paths, budget="1GB", device="cuda")
print(runner.pool_budget_bytes, runner.pool.numel())  # 설정한 상한, 실제 할당 바이트
```

Python에서도 `budget="auto"`를 사용할 수 있습니다. `MB`·`GB`는 10진 단위이고 `MiB`·`GiB`는 2진 단위입니다. 예를 들어 `1GB`는 1,000,000,000바이트, `1GiB`는 1,073,741,824바이트입니다. 기존 `--pool-mib 6`과 Python의 정수 바이트 예산도 사용할 수 있습니다.

## 단일 실행과 반복 실행의 성능

**한 번만 호출할 때**는 가중치를 읽기 시작해 첫 결과가 나올 때까지 측정했습니다. **같은 모델을 다시 호출할 때**는 전체 상주 방식이 모든 가중치를 GPU에서 재사용하고, LayerRelay는 한 묶음을 GPU에 남기고 나머지를 다시 전송합니다.

![첫 결과 지연시간은 전체 상주 971ms, LayerRelay 837ms이며 반복 요청은 각각 9.7ms와 319ms](docs/figures/request-latency.png)

| 측정 항목 · 중앙값 | 전체 GPU 상주 | LayerRelay · 1 GiB 제한 |
| --- | ---: | ---: |
| 단일 실행 · 로딩 포함 첫 결과 | 971 ms | 837 ms |
| 반복 실행 · 준비된 실행기에서 요청 1건 | 9.66 ms | 319.44 ms |
| 7건 처리 · 초기 로딩과 7회 추론 시간의 합 | 1.027초 | 2.850초 |
| 추론 중 PyTorch 최대 예약 VRAM | 2,116 MiB | 1,014 MiB |

### 왜 반복 실행에서 성능이 떨어지나요?

전체 상주 방식은 가중치를 처음 한 번 GPU에 올려 두면 다음 요청에서 바로 계산을 시작합니다. LayerRelay는 작은 GPU에서도 실행할 수 있도록 가중치를 여러 묶음으로 나눕니다. GPU에 남아 있는 묶음은 그대로 쓰고, 자리가 부족해 밀려난 묶음은 필요할 때 호스트 메모리에서 GPU로 다시 복사합니다. 기존 슬롯은 다음 묶음으로 덮어쓰므로 사용한 가중치를 CPU로 되돌려 보낼 필요는 없습니다.

파일 내용이 이미 시스템 RAM에 캐시되어 있어도 GPU로 복사하는 시간은 듭니다. 다음 묶음의 복사가 현재 묶음의 계산보다 오래 걸리면 GPU는 가중치가 도착할 때까지 기다립니다. 이 때문에 아래처럼 입력이 짧고 계산이 금방 끝나는 작업에서 전체 상주 방식과의 차이가 큽니다.

RTX 2070 SUPER에서 T5-XXL의 FP16 **5블록 구성(2.04 GiB)**, 배치 1, 17토큰으로 측정했습니다. 이번 측정에서 LayerRelay의 첫 결과는 중앙값 기준 134 ms 빨랐고, 반복 요청 1건은 전체 상주보다 약 33배 오래 걸렸습니다. 반복 시에도 LayerRelay는 요청당 중간 가중치 1.54 GB를 전송합니다.

**측정 조건.** 방식별로 새 프로세스 3개를 실행해 각 프로세스에서 7회 호출했습니다. 첫 호출 전에는 모델 가중치·GPU 풀을 준비하거나 체크포인트 파일을 미리 읽지 않았습니다. CUDA 초기화와 Python 임포트는 제외했고 OS 파일 캐시는 비우지 않았습니다. 첫 결과 범위는 전체 상주 **0.95–18.94초**, LayerRelay **0.83–0.84초**였습니다. 전체 실험의 맨 첫 시행이 전체 상주였으므로 이 결과만으로 디스크 캐시가 완전히 비었을 때의 우열을 판단하기는 어렵습니다. 반복 요청은 프로세스별 3~7번째 호출의 중앙값을 구한 뒤 세 프로세스의 중앙값을 취했습니다. 모든 프로세스의 최종 출력 해시가 일치했습니다. [회차별 측정값](benchmarks/results/t5/request-latency.json) · [측정 코드](benchmarks/compare_t5.py)

### 같은 모델에서 풀 상한을 바꾸면?

RTX 2070 SUPER에서 위와 같은 T5 5블록 모델(FP16, 2.04 GiB)에 17토큰을 배치 1로 입력했습니다. **첫 결과는 1GB 설정에서 가장 빨랐고, 반복 요청은 2GB부터 약 10 ms로 줄었습니다.** 이 모델의 중간 가중치 1.93 GB가 처음으로 전부 들어가는 설정이 2GB입니다.

![T5 풀 상한별 첫 요청 시간, 반복 요청 시간, PyTorch 최대 할당 VRAM. 2GB부터 중간 가중치 전체를 재사용한다.](docs/figures/t5-pool-sweep.png)

| 풀 상한 | 실제 가중치 풀 | 단일 실행 · 로딩 포함 | 반복 요청 1건 | 피크 VRAM 할당 / 예약 | 반복 요청당 중간 가중치 전송 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512MB | 368 MiB | 804.5 ms | 501.4 ms | 630 / 646 MiB | 1.93 GB |
| 1GB | 736 MiB | 758.4 ms | 331.0 ms | 998 / 1,014 MiB | 1.54 GB |
| 2GB | 1,840 MiB | 1,076.7 ms | 10.0 ms | 2,102 / 2,118 MiB | 0 |
| 4GB | 1,840 MiB | 1,160.4 ms | 10.9 ms | 2,102 / 2,118 MiB | 0 |
| auto (약 3.61 GB) | 1,840 MiB | 1,066.5 ms | 10.2 ms | 2,102 / 2,118 MiB | 0 |

512MB에서는 한 슬롯을 매번 덮어씁니다. 1GB에서는 두 슬롯 중 하나에 블록을 남기고, 2GB부터는 두 번째 호출 이후 중간 가중치를 전송하지 않습니다. 4GB와 이번 실행의 `auto`도 같은 크기의 풀을 할당했습니다. 이 세 설정은 전송량과 메모리 배치가 같아 작은 시간 차이로 우열을 정하기 어렵습니다. `auto` 상한은 실행 당시의 여유 VRAM에 따라 달라집니다.

설정별로 새 프로세스 3개에서 각 7회 호출했고, 실행 순서를 섞었습니다. 첫 결과는 가중치 로딩과 첫 추론 시간의 합입니다. 반복 시간은 각 프로세스의 3~7번째 호출 중앙값을 구한 뒤 세 프로세스의 중앙값을 취했습니다. 파일은 미리 읽지 않았고 OS 파일 캐시는 비우지 않았습니다. VRAM은 가중치 풀·입출력 모듈·활성값을 포함한 **추론 중 PyTorch 피크 할당량과 예약량**이며, CUDA 컨텍스트나 다른 프로그램의 메모리는 제외합니다. 15개 프로세스의 출력 해시는 모두 일치했습니다.

재현 예시: `python -m benchmarks.compare_t5 stream --pool 2GB --runs 5`. 이 명령에서는 중간 가중치 풀에만 지정한 상한을 적용합니다. 앞선 전체 상주 비교에서 사용한 별도 1 GiB 프로세스 한도는 적용하지 않습니다. [15회 측정 원본](benchmarks/results/t5/pool-sweep.json)

### 8 GiB GPU에서 8.87 GiB 인코더로 영상 만들기

**입력 문장** · “A small red fox walks through a snowy pine forest at sunrise.” (해 뜰 무렵 작은 붉은여우가 눈 덮인 소나무 숲을 걷는다.)

[![눈 위를 움직이는 작은 동물과 햇빛이 비치는 숲. 클릭하면 24 fps MP4가 열립니다.](docs/examples/fox/preview.gif)](docs/examples/fox/fox.mp4)

LTX-Video에 들어가는 T5-XXL **전체 24블록 인코더**의 FP16 가중치는 9,524,621,312바이트입니다. 가중치만으로도 RTX 2070 SUPER의 8 GiB를 초과합니다. 위 문장(17토큰, 배치 1)을 매번 실제 인코더로 처리하고, 각 풀에서 얻은 결과를 영상 생성기에 전달했습니다.

| 중간 가중치 풀 상한 | 실제 인코더 풀 | 첫 결과까지 | 반복 인코딩 1건 | PyTorch 피크 할당 / 예약 | GPU 전체 관측 피크 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1GB](benchmarks/results/t5/full-encoder-1GB.json) | 736 MiB | 55.73초 | 1.87초 | 998 / 1,014 MiB | 2,921 MiB |
| [2GB](benchmarks/results/t5/full-encoder-2GB.json) | 1,472 MiB | 3.03초 | 1.76초 | 1,734 / 1,750 MiB | 3,494 MiB |
| [4GB](benchmarks/results/t5/full-encoder-4GB.json) | 3,680 MiB | 3.25초 | 1.67초 | 3,942 / 3,958 MiB | 5,542 MiB |

표는 **텍스트 인코딩 단계**를 측정했습니다. 설정마다 새 프로세스에서 5회 실행했고, 첫 결과는 실행기 준비와 첫 호출의 합, 반복 시간은 3~5번째 호출의 중앙값입니다. 1→2→4GB 순서로 실행했고 OS 파일 캐시는 비우지 않았습니다. 첫 1GB 실행의 55.73초에는 파일 캐시 상태와 실행 순서의 영향이 섞일 수 있어 풀 크기별 첫 실행 속도의 우열은 판단하기 어렵습니다. GPU 전체 피크는 다른 프로그램까지 포함해 NVML로 50 ms 간격으로 관측한 최댓값입니다.

**출력 검증.** 세 설정 모두 같은 토큰을 받아 동일한 FP16 텐서 `[1, 17, 4096]`을 만들었습니다. 각 텐서로 LTX-Video의 디노이저에도 각각 같은 풀 상한을 적용하고 시드 42로 7스텝을 실행했습니다. VAE로 복원한 영상은 384×256, 24 fps, 65프레임이며, MP4 압축 전 세 영상의 8비트 RGB 값이 모두 일치했습니다. 이 비교의 기준은 1GB 풀 실행입니다. [프레임 비교 기록](docs/examples/fox/verification.json) · [대표 프레임 4장](docs/examples/fox/frames.jpg)

체크포인트를 준비한 뒤 저장소 루트에서 다음 명령으로 재현할 수 있습니다.

```sh
python -m benchmarks.benchmark_t5 --pool 1GB --runs 5 --output .cache/fox-1GB.pt
python -m benchmarks.benchmark_t5 --pool 2GB --runs 5 --output .cache/fox-2GB.pt
python -m benchmarks.benchmark_t5 --pool 4GB --runs 5 --output .cache/fox-4GB.pt
python -m benchmarks.verify_fox
```

## 어떤 모델에서 동작하나요?

모델을 실행 순서가 정해진 블록으로 나누고, 각 블록이 다음 블록에 필요한 상태를 전달할 수 있으면 적용할 수 있습니다. 다음 두 모델은 RTX 2070 SUPER에서 사전학습 가중치와 동일한 입력을 사용해 원본 모델의 전체 GPU 상주 추론과 비교했습니다. 풀 크기는 **중간 가중치 전용**이며 활성값과 입출력 모듈의 VRAM은 별도입니다.

| 모델 | 비교한 출력 | 중간 가중치 → 실제 풀 | 최대 절대 오차 |
| --- | --- | ---: | ---: |
| CIFAR-10 DDPM · 이미지 생성 U-Net | 시드 42, 32×32 RGB 이미지 생성. 50개 디노이징 스텝의 샘플 전체 | 135.08 → 57.72 MiB | 0 |
| DINOv2-Large · 이미지 인코더 | 시드 42의 224×224 합성 입력. 최종 특징 텐서 전체 `[1, 257, 1024]` | 1,153.41 → 96.12 MiB | 0 |

**U-Net**은 다운 블록 4개, 중간 블록 1개, 업 블록 4개로 나눴습니다. 어댑터가 다운 블록의 특징 맵을 GPU에 보관했다가 대응하는 업 블록에 전달하고, 매 스텝의 시간 임베딩을 블록 인자로 넘깁니다. **DINOv2**는 패치 임베딩과 최종 정규화층을 GPU에 고정하고 인코더 블록 24개를 스트리밍했습니다. 이미지 해상도를 키우면 가중치 풀의 크기가 같아도 활성값과 스킵 연결에 필요한 메모리가 늘어날 수 있습니다.

두 실험은 FP32 출력 동등성을 확인합니다. 검증 스크립트는 기준 출력을 만들기 위해 먼저 원본 모델 전체를 GPU에 올리므로 비교 실행에는 그만큼의 VRAM이 필요합니다. 다른 U-Net 변형이나 조건부 이미지 생성 파이프라인은 해당 모델의 스킵 연결·조건 입력에 맞는 어댑터로 검증해야 합니다.

선택적 의존성은 아래 벤치마크 설치 절을 참고하세요. DDPM에는 `config.json`, `scheduler_config.json`, `diffusion_pytorch_model.safetensors`가 필요하고, DINOv2에는 `config.json`과 `model.safetensors`가 필요합니다. [DDPM 검증 체크포인트](https://huggingface.co/google/ddpm-cifar10-32/tree/267b167dc01f0e4e61923ea244e8b988f84deb80) · [비교 코드](benchmarks/verify_vision.py)

```sh
python -m benchmarks.verify_vision ddpm models/ddpm-cifar10-32
python -m benchmarks.verify_vision dinov2 models/dinov2-large
```

## 이미지 한 장을 만드는 데 필요한 시간과 메모리

**실험 질문** · RTX 2070 SUPER에서 같은 이미지를 만들 때, 각 방식이 비슷한 양의 GPU 메모리를 사용하면 얼마나 걸릴까요?

| 실험 조건 | 설정 |
| --- | --- |
| 모델과 장비 | CIFAR-10 DDPM U-Net, FP32 가중치 136.36 MiB · RTX 2070 SUPER 8 GiB · PyTorch 2.8.0+cu126 |
| 입력과 출력 | 시드 42의 표준정규 노이즈 텐서 1개 → 디노이징 50회 → 32×32 RGB 이미지 1장. 배치 1 |
| LayerRelay 메모리 제한 | 중간 가중치 풀 상한 64 MiB, 실제 풀 57.72 MiB. 입력·출력 레이어, 시간 임베딩, 연산 중간값 등을 합친 **실측 피크 83.56 MiB** |
| 다른 방식의 메모리 제한 | 실제 가중치 배치를 조절해 같은 추론 피크를 목표로 삼았습니다. 아래 일곱 설정이 83.52~83.56 MiB에 들어왔습니다. |

![LayerRelay 블록 유지 방식에서 직접 수집한 입력 노이즈와 1·10·25·50스텝의 이미지](benchmarks/results/ddpm/matched/gallery-layerrelay.png)

<details>
<summary>같은 입력으로 실행한 다른 10개 설정의 디노이징 과정 보기</summary>

![설정별로 직접 수집한 결과. 각 행은 하나의 설정이고 열은 입력, 1, 10, 25, 50스텝 순서입니다.](benchmarks/results/ddpm/matched/gallery-other-methods.png)

각 행은 같은 체크포인트와 시드로 독립 실행했습니다. 32×32 원본을 확대해 표시했습니다. [스텝별 RGB 해시와 전체 상주 대비 오차](benchmarks/results/ddpm/matched/gallery-verification.json)

</details>

| 방식 | 1장 추론, 초 (범위) | 시작 할당 MiB | 1장 누적 할당 GiB | 피크 할당 MiB | 피크 예약 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diffusers · 선행 전송 | 1.88 (1.74–2.08) | 62.37 | 19.75 | 83.52 | 120 |
| LayerRelay · 블록 유지 | 2.04 (1.87–6.94) | 67.41 | 15.54 | 83.56 | 100 |
| LayerRelay · 매번 로드 | 2.32 (2.21–7.34) | 67.41 | 15.54 | 83.56 | 100 |
| MMGP · 부분 상주 | 2.69 (2.55–2.84) | 63.00 | 24.42 | 83.53 | 118 |
| Diffusers · 동기 전송 | 3.16 (3.09–3.81) | 62.87 | 19.82 | 83.52 | 100 |
| Accelerate · CPU | 3.72 (3.65–3.80) | 62.87 | 19.82 | 83.52 | 100 |
| Accelerate · 디스크 | 7.40 (6.90–8.91) | 62.87 | 19.82 | 83.52 | 100 |

![이미지 한 장의 반복 추론 시간 분포, 누적 GPU 할당량과 피크 할당량](benchmarks/results/ddpm/matched/image-cost.png)

<details>
<summary>피크가 다른 네 가지 참고 설정 보기 (반복 4장)</summary>

| 방식 | 1장 추론, 초 (범위) | 시작 할당 MiB | 1장 누적 할당 GiB | 피크 할당 MiB | 피크 예약 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 전체 GPU 상주 | 1.05 (1.02–1.09) | 148.30 | 15.71 | 164.45 | 188 |
| Diffusers · 기본 그룹 선행 전송 | 1.82 (1.74–1.90) | 8.12 | 22.25 | 78.32 | 112 |
| MMGP · 기본 예산 | 3.28 (3.12–3.64) | 14.98 | 27.15 | 77.70 | 124 |
| TensorRT · 최대 스트리밍 | 2.18 (2.14–2.23) | 129.61 | 0.13 | 129.70 | 142 |

</details>

**지표 읽는 법.** 시간은 준비가 끝난 뒤 이미지 한 장을 생성하는 데 걸린 벽시계 시간입니다. GPU 동기화, 스케줄러, 각 스텝의 검증용 CPU 복사를 포함합니다. **시작 할당**은 입력을 만들기 직전에 이미 사용 중인 GPU 메모리, **누적 할당**은 시작 할당에 50스텝 동안 새로 할당한 바이트를 모두 더한 값입니다. 같은 주소를 반납했다가 다시 쓰면 누적량에 다시 잡힙니다. **피크 할당**은 입력·출력 텐서와 가중치, 임시 버퍼를 포함해 동시에 사용한 최댓값입니다. 카드에 필요한 여유 공간을 판단할 때는 피크와 함께 할당기가 확보해 둔 예약량, CUDA 컨텍스트와 다른 프로그램의 사용량도 고려해야 합니다. [PyTorch 2.8 메모리 통계](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.memory.memory_stats.html)

### 실험 결과를 어디까지 신뢰할 수 있나요?

- **재측정에서 확인한 편차.** 누적 할당량을 수집하려고 11개 설정을 각각 새 프로세스에서 3장씩 다시 실행했습니다. 시작·누적 할당은 이 추가 실행의 워밍업 후 2장 중앙값입니다. 이때 LayerRelay 블록 유지는 1.74초, Diffusers 선행 전송은 1.78초로 본 측정(2.04초, 1.88초)과 순서가 바뀌었습니다. 이 두 방식 사이에 일관된 속도 우위가 있다고 판단하기에는 근거가 부족합니다. 누적량은 GPU 할당기를 거친 바이트를 세므로 CPU→GPU 전송량과도 구분됩니다. [본 측정 원자료](benchmarks/results/ddpm/matched/matched-results.json) · [추가 측정 원자료](benchmarks/results/ddpm/matched/allocation-ledger.json)
- **출력 일치.** 전체 상주와 메모리를 맞춘 일곱 설정을 같은 노이즈로 실행해 50개 중간 텐서를 비교했습니다. 갤러리 재실행에서는 전체 11개 설정의 최종 RGB 이미지가 일치했습니다. MMGP 두 설정은 10스텝에서 RGB 채널값 3,072개 중 하나가 달랐습니다. 50개 텐서 전체에서 최대 절대 오차는 MMGP 약 6.04×10⁻⁶, TensorRT 약 2.86×10⁻⁶이었고 나머지 설정은 0이었습니다. 이는 이 입력에서 원본 계산을 보존했다는 검증입니다. 한 시드로 생성 품질의 분포나 FID를 평가할 수는 없습니다.
- **시간과 메모리.** 207개 배치 후보를 짧은 생성으로 탐색한 뒤 선택한 설정을 실제 50스텝에서 재검증했습니다. 주 비교는 설정별 새 프로세스 3개, 매 프로세스 첫 장 제외, 반복 10장의 중앙값입니다. 범위에는 느린 회차도 포함합니다. 디스크 방식의 OS 파일 캐시는 유지했습니다. 장비 한 대에서 얻은 결과이고 반복값은 프로세스 안에서 캐시를 공유하므로, 작은 속도 차이를 다른 GPU나 대형 모델까지 일반화하기는 어렵습니다.
- **논문과 대조.** Ho 등의 DDPM 논문과 동일하게 CIFAR-10 무조건부 생성, 가우시안 노이즈, 학습 시간축 1,000과 선형 β 스케줄(0.0001→0.02)을 사용했습니다. 원 논문의 샘플링은 1,000스텝입니다. 여기서는 여러 방식을 빨리 비교하려고 50스텝으로 줄였습니다. 공개 체크포인트의 가중치 파일과 모델·스케줄러 설정 파일은 고정 버전 원본과 해시가 모두 일치했습니다. [DDPM 논문 §4](https://arxiv.org/pdf/2006.11239) · [검증한 체크포인트](https://huggingface.co/google/ddpm-cifar10-32/tree/267b167dc01f0e4e61923ea244e8b988f84deb80)
- **외부 구현과 대조.** Diffusers의 블록별 선행 전송, Accelerate의 CPU·디스크 훅, MMGP의 예산·비동기 복사, TensorRT의 가중치 스트리밍은 공식 기능을 호출했습니다. 피크를 맞추기 위한 부분 상주 배치와 U-Net 어댑터는 이 프로젝트의 실험 설정입니다. 외부 논문의 성능 수치나 SOTA 순위를 재현했다는 결론은 이 실험 범위를 벗어납니다. [구현별 대조와 재현 방법](benchmarks/results/ddpm/matched/README.md)

## 4 GB급 이미지 생성 모델에서도 같은 그림이 나올까요?

Stable Diffusion 1.5로 눈 쌓인 숲의 붉은여우를 생성했습니다. FP32 가중치 파일은 합계 **4.27 GB**이며, 매 스텝 반복 호출되는 U-Net이 **3.44 GB**를 차지합니다(GB는 10억 바이트). 세 방식 모두 같은 체크포인트와 VAE를 사용했습니다. 텍스트 인코더는 CPU에서, VAE 디코더는 GPU에서 실행하고 U-Net의 가중치 배치 방식만 바꿨습니다. [체크포인트 고정 버전](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

**입력 프롬프트** · “A photograph of a red fox standing in fresh snow in a pine forest, soft morning light, detailed wildlife photography”

![LayerRelay로 생성한 여우. 왼쪽부터 입력 잠재 노이즈와 DDIM 1·10·25·50스텝을 같은 VAE로 디코딩한 결과](benchmarks/results/sd15/gallery-layerrelay.png)

[LayerRelay 최종 이미지 원본 · 384×384](benchmarks/results/sd15/output.png)

<details>
<summary>전체 GPU 상주와 Diffusers 선행 전송의 같은 스텝 보기</summary>

![전체 GPU 상주와 Diffusers 선행 전송으로 각각 생성한 이미지. 입력과 1·10·25·50스텝 순서](benchmarks/results/sd15/gallery-others.png)

</details>

RTX 2070 SUPER에서 배치 1, 시드 42, FP32, 384×384, DDIM 50스텝, 가이던스 7.5로 측정했습니다. 방식마다 새 프로세스 하나에서 같은 입력으로 3장을 생성했습니다. 첫 장 시간은 모델 준비 후부터 측정하며 토큰화·텍스트 인코딩, 매 스텝 검증용 CPU 복사, 최종 VAE 디코딩과 RGB 변환까지 포함합니다. 다운로드·체크포인트 로딩·샤드 준비와 중간 이미지 시각화는 측정 구간 밖입니다.

| U-Net 가중치 배치 | 첫 장 (초) | 반복 2장 중앙값 (범위, 초) | 반복 1장 누적 할당 (GiB) | 피크 할당 (MiB) | 피크 예약 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 전체 GPU 상주 | 10.28 | 8.33 (8.32–8.34) | 417.40 | 4,062.65 | 4,410 |
| Diffusers · 블록별 선행 전송 | 21.76 | 20.52 (20.46–20.57) | 576.03 | 2,659.19 | 3,168 |
| LayerRelay · 블록 유지 | 33.25 | 29.64 (29.58–29.70) | 419.29 | 2,748.29 | 3,072 |

LayerRelay의 중간 가중치 풀은 상한 2,048 MiB 중 1,978.14 MiB를 확보했습니다. 전체 상주보다 피크 할당은 **32% 감소**했고 반복 생성에는 **3.56배**의 시간이 걸렸습니다. Diffusers 선행 전송은 LayerRelay보다 한 장당 **9.12초** 빨랐고 피크 할당도 **89.10 MiB** 낮았습니다. 이 실험에서는 Diffusers가 호스트 RAM에서, LayerRelay가 로컬 샤드에서 가중치를 공급했습니다. OS 파일 캐시는 유지했고 두 방식의 피크는 별도로 맞추지 않았습니다.

세 방식 모두 입력 노이즈와 50개 스텝의 잠재 텐서가 전체 상주와 정확히 일치했습니다(마지막 실행 기준 최대 절대 오차 0). 세 방식에서 생성한 9장의 최종 RGB 해시도 같았습니다. 시간은 GPU 한 대에서 프롬프트와 시드 하나로 관측한 값입니다.

![같은 여우 이미지 한 장의 반복 생성 시간과 방식별 피크 할당량](benchmarks/results/sd15/performance.png)

원자료에는 각 실행의 시간·메모리·최종 RGB 해시와 전체 상주 대비 오차를 담았습니다. 같은 환경에서 저장소 루트의 `python -m benchmarks.compare_sd15 --download`로 고정 버전 FP32 파일을 받아 재현할 수 있습니다. [실험 코드](benchmarks/compare_sd15.py) · [측정값과 출력 검증](benchmarks/results/sd15/results.json)

## 풀 크기 결정

`schedule(sizes, budget)`은 실제 dtype의 파라미터·버퍼 바이트와 16바이트 정렬 패딩을 포함한 블록 크기를 받습니다. 블록 내부는 한 번에 계산하며 순서를 유지합니다.

1. 모든 중간 가중치가 예산에 들어가면 정확히 그 크기의 단일 슬롯으로 한 번에 전송합니다. 가장 큰 블록도 들어가지 않으면 필요한 바이트를 보고합니다.
2. 그 외에는 가장 큰 블록 두 개분이 들어갈 때 이중 버퍼링을 선택합니다. 예산이 더 작으면 단일 슬롯을 사용합니다.
3. 정해진 슬롯 수에서 연속 블록을 앞에서부터 묶어 전송 횟수를 최소화합니다. 이어서 이진 탐색으로 그 횟수를 유지하는 최소 슬롯 용량을 찾습니다. 이는 전송 묶음 수와 할당량 기준 최적화이며 실행 시간은 디스크·PCIe 대역폭과 연산량에 따라 달라집니다.

GPU에는 하나의 바이트 텐서를 할당한 뒤 슬롯별로 나눕니다. CPU 읽기 스레드는 대응하는 고정 페이지 호스트 슬롯에 파일을 직접 읽습니다. 별도 CUDA 스트림이 사용 구간을 복사하고, 연산 스트림은 해당 복사 이벤트를 기다린 뒤 슬롯을 dtype·shape에 맞는 뷰로 해석합니다. 같은 GPU 슬롯에 다음 가중치를 덮어쓰려면 이전 연산 완료 이벤트가 필요합니다. CPU 슬롯도 해당 복사가 끝난 뒤에만 다시 채웁니다. GPU 슬롯에 남은 묶음은 다음 호출에서 그대로 사용할 수 있습니다.

### 스케줄러의 목적함수

블록 $i$의 정렬 패딩 포함 크기를 $b_i$ (bytes), 중간 가중치 풀 예산을 $B$, 최대 블록 크기를 $M=\max_i b_i$, 전체 크기를 $T=\sum_i b_i$라고 둡니다. $B<M$이면 실행할 수 없습니다. 실행 가능한 경우 슬롯 수 $s$는 다음 정책으로 먼저 결정합니다.

$$
s =
\begin{cases}
1 & T \le B,\\
2 & T>B \;\land\; 2M\le B,\\
1 & T>B \;\land\; B<2M.
\end{cases}
$$

정수 바이트 단위의 슬롯 용량 $C$에 대해, $K(C)$는 모든 블록을 순서대로 정확히 한 번씩 덮는 **연속 묶음의 최소 개수**입니다. $\mathcal P$는 이러한 분할을 나타냅니다.

$$
K(C)=\min_{\mathcal P} |\mathcal P|
\quad \text{subject to}\quad
\sum_{i\in G} b_i \le C \quad (\forall G\in\mathcal P).
$$

블록 크기가 양수이고 순서가 고정되어 있으므로 매 묶음에 들어가는 가장 긴 접두 구간을 취하면 $K(C)$를 얻습니다. $K(C)$는 $C$가 커질수록 증가하지 않습니다. 따라서 스케줄러는 슬롯 수를 고정한 뒤, 최대 허용 용량 $U=\lfloor B/s\rfloor$와 **동일한 묶음 수를 달성하는 최소 용량**을 이진 탐색합니다. 모든 가중치가 들어가는 경우에는 곧바로 $C^\star=T$를 반환합니다.

$$
C^\star=\min\{ C\in\mathbb Z : M\le C\le U,\ K(C)=K(U)\},
\qquad B_{\mathrm{pool}}=sC^\star\le B .
$$

### 상주 묶음의 선택

재사용 횟수 $r_i$는 실행 프로파일에서 관측한 호출 수 $n_i$를 쓸 때 $\max(0,n_i-1)$입니다. 호출자가 예상 재사용 횟수를 제공하면 그 값을 직접 쓰고, 정보가 없으면 모든 블록의 가중치를 $r_i=1$로 둡니다. 두 슬롯 중 하나에 묶음을 보존할 때는 **재전송을 피할 것으로 예상되는 바이트**를 기준으로 선택합니다.

$$
S(G)=\sum_{i\in G} b_i r_i,\qquad
S(G^\star)=\max_{G\in\mathcal P} S(G),\quad G^\star\in\mathcal P .
$$

점수가 같으면 실행 순서상 첫 묶음을 선택합니다. $K(C)$는 캐시가 비어 있는 첫 패스의 전송 묶음 수이고, $S(G)$는 이후 호출의 우선순위 점수입니다. 실제 스텝 시간은 파일 읽기, 호스트→GPU 복사, 연산의 중첩 정도에도 의존합니다. [스케줄러 구현](layerrelay/scheduler.py)

![스케줄러가 LTX의 28개 블록을 14개 묶음으로 나누고 다음 디노이징 스텝에서 첫 묶음을 재사용하는 예](docs/figures/overview-schedule.png)

위 실험에서 블록 0·1을 담은 첫 묶음은 두 번째 스텝부터 재전송을 생략합니다. [벡터 PDF](docs/figures/overview-schedule.pdf) · [편집용 TikZ 원본](docs/figures/overview-schedule.tex)

## 반복 호출과 디노이징 스텝

디노이징 루프 바깥에서 실행기를 한 번 만들고 각 스텝의 새 입력을 같은 실행기에 전달합니다. 가중치만 보관하며 활성값은 스텝마다 새로 계산합니다. 모든 중간 블록이 풀에 들어가면 첫 호출 후 중간 가중치 전송량은 0입니다. 두 슬롯에 모델 일부만 들어가면 한 슬롯에 우선순위가 높은 묶음을 유지하고 다른 슬롯을 교체합니다. 슬롯 하나에 모델 일부만 들어가면 순서대로 덮어써야 합니다.

기본값은 블록별 재사용 횟수가 같다는 가정입니다. 첫 호출은 순환 버퍼로 수행하고 다음 호출부터 상주 묶음을 선택합니다. 반복 구조를 아는 어댑터는 생성자에 블록별 예상 재사용 횟수인 `reuse_counts`를 전달하여 첫 호출부터 우선순위를 지정할 수 있습니다. 각 묶음에서 ‘블록 크기 × 예상 재사용 횟수’의 합이 가장 큰 묶음을 선택합니다. 이 정책은 실행기 하나의 순차 경로에 적용됩니다.

어댑터에 실행 구조가 있으면 `execution_model`로 레이어별 횟수를 자동 계산할 수 있습니다. 아래에서 `pipeline`은 동일한 `meta` 블록 인스턴스를 등록한 추론용 `nn.Module`이고, `steps`는 그 `forward`의 인자입니다.

```python
from layerrelay import StreamingModel

runner = StreamingModel(input_layer, output_layer, blocks, paths, budget,
                        execution_model=pipeline, concrete_args={"steps": 30})
print(runner.expected_calls)
```

실행기는 체크포인트를 읽거나 GPU 풀을 만들기 전에 PyTorch FX로 호출 지점을 셉니다. 상주 점수에는 첫 사용을 제외한 횟수를 반영합니다. 디노이징 루프를 포함한 진입점을 넘겨야 전체 스텝이 집계됩니다. 블록은 표준 `module(...)` 방식으로 호출하고, 고정 옵션은 실제 실행과 동일하게 지정하세요. 이 분석은 배치 계획에 쓸 정보만 제공합니다. 실제 루프와 분기는 호출자가 실행하며, 실행기 자체는 순차 블록 경로를 수행합니다. 텐서 값에 의존하는 분기 등 추적할 수 없는 경로에서는 오류를 반환합니다.

`runner.last_transfer_bytes`는 직전 호출에서 읽어 온 중간 가중치 바이트입니다. 실행 중 가중치 소스를 교체하면 다음 호출 전에 `runner.invalidate_weights()`를 호출하세요. 기존 순환 방식은 `retain_weights=False`로 비교할 수 있습니다.

## LTX-Video와 T5 벤치마크

기본 데모와 별도로 실제 모델을 측정하는 스크립트를 제공합니다. 위 Python 환경에 실험용 의존성을 설치하고 모델 파일을 준비하세요. T5 확장 API와 가중치 키 이름은 버전에 따라 달라질 수 있습니다. 이 실험에 사용한 버전은 Transformers 5.22.2와 Diffusers 0.38.0입니다.

```sh
python -m pip install "transformers==5.22.2" "diffusers==0.38.0" accelerate sentencepiece safetensors nvidia-ml-py
```

`LAYERRELAY_LTX_DIR`는 아래 `models` 폴더를 포함하는 **LTX-Video 디렉터리**를 가리킵니다. 기존 AITools 배치에서는 자동으로 찾습니다.

```text
LTX-Video/
  models/
    ltxv-2b-0.9.8-distilled.safetensors
    text_encoders/
      t5xxl_fp16.safetensors
      spiece.model
```

독립 클론에서는 다음처럼 경로를 지정합니다. 아래는 PowerShell 예시입니다.

```powershell
$env:LAYERRELAY_LTX_DIR = 'D:\models\LTX-Video'
python -m benchmarks.benchmark_t5 --runs 1 --output models/t5-fox-embedding.pt
python -m benchmarks.compare_t5 resident
python -m benchmarks.compare_t5 stream
python -m benchmarks.benchmark_ltx
```

첫 명령은 뒤의 실험에 필요한 프롬프트 임베딩을 만듭니다. T5 비교는 같은 5개 블록의 전체 상주와 1 GiB 제한 스트리밍을 측정합니다. LTX 비교는 28개 블록을 FP16으로 변환하고 동일한 입력에서 7스텝 디노이징을 수행합니다. 실행 중 임시 디스크 공간 약 3.5 GiB가 추가로 필요합니다.

LTX를 다시 측정하면 결과는 `.cache/ltx-denoising-comparison.json`에 저장됩니다. 기존 측정 기록은 `benchmarks/results/`에서 확인할 수 있습니다.

RTX 2070 SUPER에서 LTX 스텝 2~7의 중앙값은 매번 재전송할 때 0.941초, 블록 0·1을 유지할 때 0.897초였습니다. 두 방식 모두 PyTorch 최대 예약 VRAM은 688 MiB였습니다. 체크포인트 변환과 VAE 디코딩은 이 시간에서 제외됩니다. [LTX 측정 원본](benchmarks/results/ltx/ltx-denoising-comparison.json)

## 기존 모델 연결

- 모델을 입력 모듈, 순서가 정해진 중간 블록들, 출력 모듈로 나눕니다. 각 중간 블록은 텐서 하나를 받아 다음 블록에 전달할 텐서를 반환해야 합니다. 블록 내부의 잔차 연결은 사용할 수 있습니다.
- 기존 체크포인트에서 중간 블록 하나씩 CPU에 복원하고 `write_layer(path, module)`로 저장합니다. 변환기의 CPU 메모리 사용량은 원본 체크포인트의 부분 로딩 지원 여부에 따라 달라집니다.
- 동일한 구조·dtype의 중간 블록을 `with torch.device("meta"):` 안에서 생성합니다. 학습된 입력·출력 모듈과 순서대로 나열한 템플릿·파일 경로를 `StreamingModel(input_layer, output_layer, layers, paths, budget, device)`에 전달하고 `runner(inputs)`를 호출합니다. 실행 가능한 연결 예시는 [demo.py](examples/demo.py)에 있습니다.
- 대상은 dense 파라미터·버퍼를 사용하는 추론 전용 블록입니다. 블록의 forward는 가중치를 변경하거나 가중치 뷰를 출력으로 넘기지 않아야 합니다. 여러 블록에 걸친 스킵 연결, 토큰별 KV 캐시, 모델별 마스크·위치 인자는 별도 어댑터가 필요합니다.
- GPU 예산 `budget`은 **중간 가중치 풀의 바이트 한도**입니다. 입출력 가중치, 활성값, CUDA 작업 공간은 별도로 남겨 두세요. CUDA 모드에서는 같은 크기의 고정 페이지 호스트 메모리도 확보합니다.
