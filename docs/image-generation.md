# 이미지 생성 · VAE와 DDPM

저장소 루트에서 아래 명령을 실행합니다. Python과 NumPy만 사용합니다.

```sh
python -m examples.tiny_vae --output vae.pgm
python -m examples.tiny_ddpm --output ddpm.pgm
```

예제는 16×16 원, 사각형, 마름모와 십자 모양을 즉석에서 만듭니다.
각 PGM 파일에는 생성한 흑백 샘플 네 장이 가로로 들어갑니다.
`--output`을 생략하면 파일을 쓰지 않습니다. 빠른 실행 확인에는
`python -m examples.tiny_ddpm --updates 30`을 사용하세요.

## 입력과 레이어

- 이미지는 `(N, C, H, W)` 순서입니다. 모델에는 픽셀을 `[-1, 1]`로 정규화한 실수 배열을 전달합니다.
  예를 들어 8비트 픽셀은 `pixels.astype(float) / 127.5 - 1`로 변환합니다.
- `nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True)`는
  높이와 너비에 정수 하나 또는 두 값의 쌍을 받습니다. 양쪽에 같은 크기로 0을 채우고
  완전한 윈도우만 사용합니다. 가중치의 축은 출력 채널, 입력 채널, 커널 높이, 너비 순서입니다.
- `nn.AvgPool2d(kernel_size, stride=None)`는 기본적으로 창 크기만큼 이동합니다.
  `nn.Upsample(scale_factor=2)`는 최근접 이웃으로 픽셀을 반복합니다.
  `nn.GroupNorm(groups, channels)`는 채널 수가 그룹 수로 나누어떨어져야 합니다.
  `nn.SiLU()`는 활성화 함수이고 `nn.concat((a, b), axis=1)`는 채널 축을 연결합니다.

## VAE

```python
import deepdelu as dd
from examples._images import shapes

x = shapes()
vae = dd.VAE(image_shape=(1, 16, 16), latent_dim=4, seed=7)
opt = dd.AdamW(vae.parameters(), lr=0.005)
opt.zero_grad()
recon, mu, logvar = vae(x)
dd.vae_loss(x, recon, mu, logvar, beta=0.02).backward()
opt.step()
images = vae.sample(4, seed=11)
```

`vae.encode(x)`는 `(N, latent_dim)` 모양의 평균과 로그 분산을 반환합니다.
학습 중에는 `z = mu + exp(0.5 * logvar) * noise`로 잠재값을 표본 추출합니다.
`vae(x, noise=...)`로 표준 정규 잡음을 직접 지정할 수 있습니다.
`vae.eval()` 후 잡음을 생략하면 평균으로 복원합니다. `vae.decode(z)`는 설정한 이미지 모양으로 복원하고
`sample`은 표준 정규분포에서 새 잠재값을 뽑습니다. 손실은 전체 픽셀의 평균 제곱 오차에
잠재 차원별 KL 발산을 합한 배치 평균을 `beta`만큼 곱해 더합니다.

## U-Net과 DDPM

```python
import deepdelu as dd
from examples._images import shapes

x = shapes()
net = dd.UNet(in_channels=1, base_channels=8, groups=2, seed=7)
diffusion = dd.DDPM(net, steps=16, seed=11)
opt = dd.AdamW(net.parameters(), lr=0.004)
opt.zero_grad()
diffusion.loss(x).backward()
opt.step()

net.save("denoiser.npz")
restored = dd.UNet(in_channels=1, base_channels=8, groups=2).load("denoiser.npz")
samples = dd.DDPM(restored, steps=16).sample((4, 1, 16, 16), seed=17)
```

- `net(x, t)`는 입력과 같은 모양의 잡음을 예측합니다. 사인·코사인 시간 임베딩,
  잔차 블록, 두 해상도와 스킵 연결을 사용합니다. 홀수 크기는 업샘플링 후 원래 크기로 자릅니다.
  `attention=True`로 저해상도 공간 어텐션을 켤 수 있습니다.
- `t`는 0 이상 `steps` 미만의 정수 또는 이미지별 정수 벡터 `(N,)`입니다.
  코사인 스케줄의 `alpha_bar[t]`를 사용해 `q_sample(x, t, noise)`가 한 번에 잡음을 더합니다.
  `loss(x)`는 이미지별 시간과 표준 정규 잡음을 다시 뽑아 예측 MSE를 계산합니다.
  시간과 잡음을 고정하려면 `loss(x, t, noise)`를 사용하세요.
- `sample(shape, seed=...)`은 정규 잡음에서 시작해 역순으로 진행합니다.
  복원한 원본 추정값을 `[-1, 1]`로 제한하고 마지막 단계에서는 잡음을 추가하지 않습니다.
  두 모델의 샘플러는 `model.inference()`로 평가·그래프 비기록 모드에 들어가고 이전 모드로 복귀합니다.
- 두 모델 모두 같은 구조로 다시 만든 뒤 `.load(...)`를 호출합니다. NPZ에는 가중치만 포함됩니다.
  모델 설정, DDPM 단계 수, 시드와 옵티마이저 상태는 별도로 관리하세요.

## CPU 검증과 다음 작업

Linux, Python 3.12.16, NumPy 2.3.5, `OPENBLAS_NUM_THREADS=1`에서 학습·샘플링·PGM 저장을 포함해 한 번 측정했습니다.
환경과 BLAS에 따라 실행 시간과 결과는 달라질 수 있습니다.

| 예제 | 업데이트 | 측정값 | 학습 전 → 후 | CPU 시간 | 최대 RSS |
| --- | ---: | --- | ---: | ---: | ---: |
| VAE | 160 | 평균 잠재값으로 학습 도형 복원 MSE | 1.06728 → 0.00443 | 1.00초 | 43.6 MiB |
| DDPM | 300 | 별도 고정 잡음과 시간 단계에서 예측 MSE | 1.54167 → 0.13592 | 7.39초 | 75.4 MiB |

같은 네 이미지에서 계산한 학습 동작 지표입니다. 새 이미지에 대한 일반화나 생성 품질을 평가하지 않았습니다.
작은 표본에서는 윤곽이 흐려지거나 잡음이 남습니다. 합성곱 윈도우와 공간 어텐션은 해상도에 따라
메모리 사용량이 커지므로 작은 배치로 시작하세요.

- [x] 합성곱·정규화·업샘플링·VAE의 유한차분, U-Net의 방향 미분 검증
- [x] 시간별 순방향 잡음, 역방향 사후분포, 고정 시드와 NPZ 복원 검증
- [ ] 분리한 검증 데이터에서 학습·생성 품질과 메모리 측정
- [ ] 클래스 조건부 생성과 텍스트 교차 어텐션 검토
