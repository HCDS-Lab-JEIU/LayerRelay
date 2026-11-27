# LayerRelay

LayerRelay는 GPU 메모리보다 큰 PyTorch 모델을 순차 블록 단위로 추론합니다. 입력·출력 모듈은 GPU에 두고 중간 가중치는 디스크에서 읽어 고정 크기의 GPU 슬롯에 복사합니다. 디노이징처럼 같은 블록을 여러 번 호출하면 슬롯에 남긴 가중치를 다음 스텝에 재사용합니다.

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

## 풀 크기 결정

`schedule(sizes, budget)`은 실제 dtype의 파라미터·버퍼 바이트와 16바이트 정렬 패딩을 포함한 블록 크기를 받습니다. 블록 내부는 한 번에 계산하며 순서를 유지합니다.

1. 모든 중간 가중치가 예산에 들어가면 정확히 그 크기의 단일 슬롯으로 한 번에 전송합니다. 가장 큰 블록도 들어가지 않으면 필요한 바이트를 보고합니다.
2. 그 외에는 가장 큰 블록 두 개분이 들어갈 때 이중 버퍼링을 선택합니다. 예산이 더 작으면 단일 슬롯을 사용합니다.
3. 정해진 슬롯 수에서 연속 블록을 앞에서부터 묶어 전송 횟수를 최소화합니다. 이어서 이진 탐색으로 그 횟수를 유지하는 최소 슬롯 용량을 찾습니다. 이는 전송 묶음 수와 할당량 기준 최적화이며 실행 시간은 디스크·PCIe 대역폭과 연산량에 따라 달라집니다.

GPU에는 하나의 바이트 텐서를 할당한 뒤 슬롯별로 나눕니다. CPU 읽기 스레드는 대응하는 고정 페이지 호스트 슬롯에 파일을 직접 읽습니다. 별도 CUDA 스트림이 사용 구간을 복사하고, 연산 스트림은 해당 복사 이벤트를 기다린 뒤 슬롯을 dtype·shape에 맞는 뷰로 해석합니다. 같은 GPU 슬롯에 다음 가중치를 덮어쓰려면 이전 연산 완료 이벤트가 필요합니다. CPU 슬롯도 해당 복사가 끝난 뒤에만 다시 채웁니다. GPU 슬롯에 남은 묶음은 다음 호출에서 그대로 사용할 수 있습니다.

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
