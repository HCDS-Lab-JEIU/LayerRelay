# CIFAR-10 이미지 생성 오프로딩 비교

같은 GPU 메모리를 사용했을 때의 속도와 전송량은 [83.56 MiB 피크를 기준으로 다시 측정한 실험](matched/README.md)에서 확인할 수 있습니다.

RTX 2070 SUPER에서 같은 노이즈를 32×32 RGB 이미지로 복원하는 실험입니다. 작은 U-Net이므로 전체 GPU 상주 결과를 직접 구해 모든 방식의 50개 중간 출력과 마지막 이미지를 대조할 수 있습니다. 체크포인트 가중치 파일의 SHA-256은 `1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f`입니다. [고정한 모델 버전](https://huggingface.co/google/ddpm-cifar10-32/tree/267b167dc01f0e4e61923ea244e8b988f84deb80)

![같은 시드에서 1, 10, 25, 50번째 스텝을 거쳐 32×32 이미지가 만들어지는 과정](trajectory.png)

## 결과

![스텝 시간과 U-Net 호출당 CPU에서 GPU로 복사한 바이트 비교](comparison.png)

| 방식 | 첫 이미지까지 (s) | 반복 (ms/스텝) | PyTorch 피크 할당 (MiB) | GPU 전체 관측 피크 (MiB) | H→D (MiB/스텝) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU resident | 9.05 | 22.8 | 164.5 | 1,722 | 0.0 |
| LayerRelay retain | 8.67 | 39.5 | 83.6 | 2,191 | 106.2 |
| Diffusers prefetch | 9.47 | 42.2 | 90.0 | 2,256 | 136.4 |
| TensorRT streaming | 31.55 | 43.2 | — | 2,233 | 17.2 |
| LayerRelay reload | 9.23 | 50.7 | 83.6 | 2,231 | 135.1 |
| MMGP | 11.51 | 66.8 | 77.7 | 2,231 | 236.6 |
| Diffusers blocks | 12.66 | 89.9 | 65.4 | 1,791 | 136.4 |
| Accelerate CPU | 14.07 | 132.4 | 28.8 | 2,077 | 136.4 |
| Accelerate disk | 27.24 | 311.4 | 28.8 | 2,008 | 136.4 |

[회차별 측정 원본](measurements.json) · [32×32 원본 출력 PNG](sample.png)

같은 57.72 MiB 풀에서 LayerRelay가 블록을 다음 스텝까지 남기자 전송량이 135.1에서 106.2 MiB로, 스텝 시간은 50.7에서 39.5 ms로 줄었습니다. Diffusers는 선행 전송을 켜도 전송량은 같았지만 스텝 시간이 89.9에서 42.2 ms로 줄었습니다. 한쪽은 복사할 양을 줄이고, 다른 쪽은 복사를 계산과 겹친 효과를 보여줍니다. 전체 상주가 가능한 이 작은 U-Net에서는 상주 실행이 22.8 ms로 가장 빨랐습니다.

9가지 설정에서 5회씩 생성한 마지막 RGB 이미지는 모두 동일했습니다. 50스텝 실수 텐서도 TensorRT의 최대 절대 오차 2.66×10⁻⁶ 이내에서 일치했고, 나머지 방식은 오차가 0이었습니다. TensorRT 엔진에서 스트리밍 가능하다고 보고한 가중치는 17.17 MiB였습니다. GPU 전체 관측 피크에는 측정 당시 다른 프로그램이 사용한 메모리도 포함되므로, 설정 간 차이 전체를 해당 구현에 귀속할 수 없습니다.

## 측정 조건

- Windows, CUDA용 PyTorch 2.8.0+cu126, FP32, 배치 1, 시드 42, DDPMScheduler 50스텝. 방식마다 새 프로세스를 시작해 동일한 체크포인트와 스케줄러를 사용합니다. CUDA 연산이 끝날 때까지 기다려 시간을 재며, 모든 방식에서 각 스텝 출력을 CPU에 복사하는 검증 비용을 포함합니다.
- **첫 이미지까지**는 CPU 모델 로딩·방식별 준비·첫 생성의 합입니다. TensorRT는 ONNX 변환과 엔진 빌드, 디스크 방식은 샤드 작성까지 포함합니다. 공통 인터프리터·CUDA 초기화는 제외했습니다. 방식별 한 프로세스에서 5회 생성했고 OS 파일 캐시는 비우지 않았습니다. **반복 ms/스텝**은 2~5번째 이미지 생성 시간 중앙값을 50으로 나눈 값입니다.
- **PyTorch 피크 할당**은 추론 중 활성 텐서 메모리입니다. TensorRT는 엔진이 직접 VRAM을 할당하므로 이 열에서 제외합니다. **GPU 전체 피크**는 NVML로 10 ms 간격으로 관측한 값으로, 바탕화면과 다른 프로그램도 포함합니다. 실행 전 기준값 및 예약량은 JSON에 있습니다. 각 방식의 메모리 정책을 그대로 사용했으므로 관측한 피크가 서로 다릅니다.
- **스텝당 H→D**는 별도 프로파일에서 워밍업한 U-Net의 forward 한 번 동안 발생한 CPU→GPU 복사를 모두 합한 실측값입니다. CUDA 프로파일러에 기록된 전송 바이트를 사용했고, 기록 검증용 복사 8,191바이트는 제외했습니다. 스케줄러, GPU→CPU 결과 복사, 디스크 읽기는 이 값에서 제외합니다.

## 비교 방식

| 구현 | 이번 실험에서 사용한 설정 |
| --- | --- |
| Accelerate 1.16.0 | CPU 가중치를 필요한 모듈마다 복사하는 `cpu_offload`, 디스크에 저장한 가중치를 메모리 매핑하여 사용하는 `disk_offload`. [공식 구현](https://github.com/huggingface/accelerate/blob/main/src/accelerate/big_modeling.py) |
| Diffusers 0.38.0 | `apply_group_offloading`, 그룹당 블록 1개. 기본 블록 전송과 `use_stream=True`를 각각 측정했습니다. [공식 문서](https://huggingface.co/docs/diffusers/en/optimization/memory) |
| MMGP 3.8.2 | DeepBeepMeep의 `offload.all`에 64 MiB 예산, pinned RAM, 비동기 전송을 적용했습니다. FP32 가중치를 유지하도록 양자화와 dtype 변환을 껐습니다. [공식 프로젝트](https://github.com/deepbeepmeep/mmgp) |
| NVIDIA TensorRT 10.8.0.43 | 고정 입력 형태로 strongly typed 엔진을 빌드하고 TF32를 껐습니다. 스트리밍 가능한 가중치의 상주 예산을 0으로 설정했습니다. 스트리밍 가능한 부분만 이 예산에 포함됩니다. [공식 문서](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/weight-streaming.html) |
| LayerRelay | 파일 기반 9개 중간 블록, 64 MiB 풀 상한. 동일한 실행기에서 `retain_weights`만 바꿔 스텝 간 가중치 재사용 효과를 비교했습니다. [실행 코드](../../compare_ddpm.py) |

DeepSpeed ZeRO-3 CPU 오프로딩은 태그 `v0.20.1` 소스로 Windows 패키지를 빌드했습니다. 이 PC의 PyTorch Windows 빌드에서 단일 랭크 Gloo 초기화가 `makeDeviceForHostname(): unsupported gloo device`로 실패해 성능표에서 제외했습니다. 호환 환경을 위한 별도 진입점은 `--method zero3`입니다. [PyTorch 이슈](https://github.com/pytorch/pytorch/issues/150381)

## 재현

CUDA PyTorch, Pillow, NumPy, safetensors, nvidia-ml-py를 사용할 수 있는 환경에서 실행합니다. 측정한 외부 패키지 버전은 아래와 같습니다. 이 PC에서는 다운로드한 패키지를 프로젝트의 `.cache` 아래에 두고 `PYTHONPATH`로 연결했습니다.

```sh
python -m pip install diffusers==0.38.0 accelerate==1.16.0 mmgp==3.8.2 optimum-quanto==0.2.7 onnx==1.17.0
python -m pip install --extra-index-url https://pypi.nvidia.com tensorrt-cu12-bindings==10.8.0.43 tensorrt-cu12-libs==10.8.0.43
python -m benchmarks.compare_ddpm --runs 5 --checkpoint models/ddpm-cifar10-32
```

저장소 루트에서 실행하면 `.cache/ddpm-comparison`에 방식별 JSON과 PNG, 전체 상주 기준 텐서가 생성됩니다. 하나만 다시 비교할 때는 같은 출력 디렉터리에서 먼저 `--method resident`를 실행한 다음, 예를 들어 `--method diffusers-prefetch`를 실행하세요.
