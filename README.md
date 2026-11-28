# LayerRelay

**그래픽카드 메모리에 다 담기지 않는 AI 모델도 조금씩 불러와 내 컴퓨터에서 실행할 수 있습니다.**

LayerRelay는 순서대로 실행되는 블록으로 나눌 수 있는 PyTorch 모델의 추론을 지원합니다. 입력·출력 모듈은 GPU에 두고 중간 가중치는 디스크에서 읽어 고정 크기의 GPU 슬롯에 복사합니다. 디노이징처럼 같은 블록을 여러 번 호출하면 슬롯에 남긴 가중치를 다음 스텝에 재사용합니다.

![디스크의 가중치가 고정 페이지 호스트 버퍼를 거쳐 GPU의 상주 슬롯과 스트리밍 슬롯으로 이동하는 과정](docs/figures/overview-memory.png)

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
G^\star\in\operatorname*{arg\,max}_{G\in\mathcal P} S(G).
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
