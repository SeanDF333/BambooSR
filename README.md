<p align="center">
  <img src="logo.png" width="140" alt="BambooSR">
</p>

<h1 align="center">BambooSR</h1>

<p align="center">
  Super-Resolving Dark Matter Detection with Physics-Aware Implicit Neural Representation<br>
  <strong>ICLR 2027</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.31909">Paper</a> ·
  <a href="https://huggingface.co/datasets/SeanDF/BambooSR-Benchmark">Dataset</a> ·
  <a href="https://huggingface.co/papers/2612.31909">Hugging Face Papers</a> ·
  <a href="https://github.com/SeanDF333/BambooSR/raw/main/bamboosr.pt">Weights</a>
</p>

BambooSR reconstructs a continuous light field from 169 PandaX-4T sensor readings and integrates it over 1,261 virtual photocathodes. The pretrained model includes the sensor geometry and integration weights.

## Quick start

Clone this repository and install PyTorch. For standalone inference, you only need [model.py](model.py) and [bamboosr.pt](bamboosr.pt) in the same directory.

~~~python
import torch
from model import load_model

model = load_model()  # or load_model(device="cuda")
lr = torch.ones(1, 169)  # replace with a batch of sensor readings
hr = model(lr)
print(hr.shape)  # torch.Size([1, 1261])
~~~

Use nonnegative charges in photoelectrons in benchmark channel order. The model masks PMT3 and normalizes each event internally.

## Benchmark inference

Install the dependencies and download the [Run 2 wall sample](https://huggingface.co/datasets/SeanDF/BambooSR-Benchmark/resolve/main/data/bamboosr_wall_run2_5583_v1.npz) or the [simulation benchmark](https://huggingface.co/datasets/SeanDF/BambooSR-Benchmark/resolve/main/data/bamboosr_sim_benchmark_v1.h5) into the repository directory.

~~~bash
pip install torch numpy h5py

python infer.py wall bamboosr_wall_run2_5583_v1.npz
python infer.py sim bamboosr_sim_benchmark_v1.h5
~~~

Add <code>--limit 8</code> for a quick test. Inference uses CUDA when available. Both commands save the original event indices and predicted counts as <code>event_index</code> and <code>hr</code>.

| Sample | Output | Evaluation |
| --- | --- | --- |
| 5,583 real wall events | wall_predictions.npz | No measured HR ground truth |
| 11,280 simulated test events | sim_predictions.npz | Reports channel RMSE in PE/channel |

The [MIT license](LICENSE) covers this repository. The benchmark is distributed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
