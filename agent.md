# LayerRelay 개발 에이전트 안내

사용자용 설치·실행 예시는 [README.md](README.md)에 있습니다. 아래는 실행기와 벤치마크를 수정할 때 필요한 코드 위치와 검증 절차입니다.

| 파일 | 담당 동작 |
| --- | --- |
| `layerrelay/streaming.py` | 블록 레이아웃·샤드 기록, 고정 페이지 호스트 버퍼, GPU 슬롯, CUDA 이벤트, 캐시 무효화 |
| `layerrelay/scheduler.py` | 바이트 예산에 맞는 연속 블록 묶음과 슬롯 수 결정, 재사용 비용에 따른 상주 묶음 선택 |
| `layerrelay/execution_profile.py` | 같은 모듈 인스턴스에 대한 FX 호출 횟수 집계 |
| `examples/demo.py`, `tests/test_execution_profile.py` | 전체 상주 출력과의 비교, 프로파일 집계·입력 의존 분기 검증 |
| `benchmarks/benchmark_paths.py` | 독립 클론과 AITools 작업공간의 선택적 모델 자산 경로 |
| `benchmarks/benchmark_t5.py`, `benchmarks/compare_t5.py`, `benchmarks/benchmark_ltx.py` | 실제 체크포인트의 메모리·시간·출력 검증 |
| `benchmarks/verify_vision.py` | CIFAR-10 DDPM의 U-Net 스킵 연결과 DINOv2 인코더의 전체 출력에 대한 상주·스트리밍 비교 |

## 실행기 변경 시

- 호스트 슬롯을 덮어쓰기 전에 이전 비동기 복사가 끝났는지 확인합니다. GPU 슬롯을 덮어쓰기 전에는 그 슬롯을 읽는 연산의 완료 이벤트를 기다립니다. 복사와 연산은 서로 다른 CUDA 스트림에서 실행됩니다.
- 풀 예산은 정렬 패딩을 포함하는 중간 가중치의 바이트 수입니다. 측정 결과에서는 이 값과 PyTorch 최대 할당량·예약량을 구분합니다.
- 상주 태그는 성공한 호출 이후에 확정합니다. 체크포인트 교체 후에는 `invalidate_weights()`로 이전 태그를 비웁니다.
- FX 집계의 대상은 실행기에 전달한 것과 같은 블록 인스턴스입니다. 호출 그래프에 루프가 포함되는지, 고정 인자가 실제 실행 조건과 일치하는지 확인합니다.

## 검증

저장소 루트에서 아래 명령을 실행합니다. AITools Windows 작업공간에서는 상위 프로젝트가 지정한 `translator` Conda 인터프리터를 명시합니다.

```sh
python -m unittest discover -s tests -v
python -m examples.demo --device cpu --pool-mib 6 --verify
python -m examples.demo --device cuda --pool-mib 6 --verify
```

스케줄링 변경은 동일한 입력·가중치에서 출력 일치와 실제 전송 바이트를 비교합니다. 반복 호출이 중요한 경우 첫 호출 시간과 이후 스텝 중앙값을 따로 기록합니다. 저장소의 JSON은 완료된 실험 기록이므로 새 실험의 설정이나 결과가 다르면 별도 경로에 저장합니다.
