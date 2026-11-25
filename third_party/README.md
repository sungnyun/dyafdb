# Third-party code

DyaFDB contains no model code. Each model runs from its authors' repository,
linked here as a git submodule at the commit the experiments used.

```bash
bash scripts/setup_third_party.sh            # all four
bash scripts/setup_third_party.sh Lychee-FD  # or only the ones you need
```

| Submodule | Repository | Commit | License | Used for |
|---|---|---|---|---|
| `personaplex` | [NVIDIA/personaplex](https://github.com/NVIDIA/personaplex) | `3428dfd` | MIT (code) | the `moshi` package that runs PersonaPlex |
| `Raon-Speech` | [krafton-ai/Raon-Speech](https://github.com/krafton-ai/Raon-Speech) | `afec411` | Apache-2.0 | Raon runtime and the SGLang export |
| `Raon-SpeechChat-Demo` | [krafton-ai/Raon-SpeechChat-Demo](https://github.com/krafton-ai/Raon-SpeechChat-Demo) | `5b3bc6f` | Apache-2.0 | Raon's full-duplex worker and gateway |
| `Lychee-FD` | [HITsz-TMG/Lychee-FD](https://github.com/HITsz-TMG/Lychee-FD) | `259a068` | Apache-2.0 | Lychee-FD realtime runtime and vocoder glue |

MiniCPM-o needs no repository. Its code ships with the weights and is loaded
through `transformers` with `trust_remote_code`.

## Model weights

Weights are not part of this repository and carry their own terms. Read each
model card before use.

| Model | Weights | License of the weights |
|---|---|---|
| PersonaPlex | [nvidia/personaplex-7b-v1](https://huggingface.co/nvidia/personaplex-7b-v1) | gated, see the model card |
| MiniCPM-o 4.5 | [openbmb/MiniCPM-o-4_5](https://huggingface.co/openbmb/MiniCPM-o-4_5) | Apache-2.0 |
| Raon-SpeechChat-9B | [KRAFTON/Raon-SpeechChat-9B](https://huggingface.co/KRAFTON/Raon-SpeechChat-9B) | CC-BY-NC-4.0 |
| Lychee-FD | [HIT-TMG/Lychee-FD](https://huggingface.co/HIT-TMG/Lychee-FD) (`lychee_full_duplex/`) | Apache-2.0 |
| Token2Wav vocoder (for Lychee-FD) | [stepfun-ai/Step-Audio-2-mini](https://huggingface.co/stepfun-ai/Step-Audio-2-mini) (`token2wav/`) | see the model card |
| Whisper base.en (audio check) | [openai/whisper-base.en](https://huggingface.co/openai/whisper-base.en) | Apache-2.0 |

Audio you record with these models is their output. Whether you may share it
depends on each model's terms.

## What this repository adds on top

Two small files live in `scripts/patches/`. The setup script applies them inside
the submodules. Nothing else in the submodules is changed.

**`lychee_duplex.py`** (ours, MIT). The public Lychee-FD repository imports
`lychee_fd.models.lychee_duplex`, which it does not ship. The model class itself
is shipped, under `Training_package/Code/Models/`. The setup script copies three
files from there into `lychee_fd/models/` (`StepAudioDuplexV9.py`,
`modeling_step_audio_2.py`, `configuration_step_audio_2.py`, unmodified, all
from the Lychee-FD repository) and adds this 10-line module, which re-exports
the class under the names the runtime expects.

**`raon_attention_backend.patch`** (optional, applied with `RAON_PATCH=1`). A
7-line change to `raon_runtime/sglang_backend.py` in Raon-SpeechChat-Demo
(Apache-2.0). It reads `RAON_ATTENTION_BACKEND` and passes it to SGLang, so the
attention backend can be set to `triton` on machines without a CUDA toolkit for
the default backend's JIT compiler. It does nothing unless the variable is set.

## Citations

If you use a model through this benchmark, cite its authors.

```bibtex
@inproceedings{roy2026personaplex,
  title={Personaplex: Voice and role control for full duplex conversational speech models},
  author={Roy, Rajarshi and Raiman, Jonathan and Lee, Sang-gil and Ene, Teodor-Dumitru and Kirby, Robert and Kim, Sungwon and Kim, Jaehyeon and Catanzaro, Bryan},
  booktitle={IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={16137--16141},
  year={2026},
  organization={IEEE}
}

@article{cui2026minicpm,
  title={Minicpm-o 4.5: Towards real-time full-duplex omni-modal interaction},
  author={Cui, Junbo and Xu, Bokai and Wang, Chongyi and Yu, Tianyu and Sun, Weiyue and Xu, Yingjing and Wang, Tianran and He, Zhihui and Ma, Wenshuo and Cai, Tianchi and others},
  journal={arXiv preprint arXiv:2604.27393},
  year={2026}
}

@article{kim2026raon,
  title={Raon-Speech Technical Report},
  author={Kim, Beomsoo and Choi, Changho and Kim, Dohyun and Lee, Dongki and Ewer, Ethan and Kim, Eunchong and Kim, Gyeongman and Kim, Haechan and Kim, Hyeonghwan and Park, Inkyu and others},
  journal={arXiv preprint arXiv:2605.23912},
  year={2026}
}

@inproceedings{liu2026hierarchical,
  title={Hierarchical Acoustic-Semantic Modeling: Modality Separation and Semantic Coherence for Full-Duplex {SLMs}},
  author={Liu, Zhenyu and Zhang, Xuanyu and Li, Yunxin and Teng, Qixun and Jiang, Shenyuan and Chen, Haolan and Zhao, Mingjun and Meng, Fanbo and Xu, Yu and He, Yancheng and others},
  booktitle={Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages={9264--9280},
  year={2026}
}
```

The turn-taking metrics follow the four behaviors of Full-Duplex-Bench, and the
audio check uses Whisper. No code from either is included here.

```bibtex
@inproceedings{lin2025full,
  title={Full-duplex-bench: A benchmark to evaluate full-duplex spoken dialogue models on turn-taking capabilities},
  author={Lin, Guan-Ting and Lian, Jiachen and Li, Tingle and Wang, Qirui and Anumanchipalli, Gopala and Liu, Alexander H and Lee, Hung-yi},
  booktitle={2025 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)},
  pages={1--8},
  year={2025},
  organization={IEEE}
}

@inproceedings{radford2023robust,
  title={Robust speech recognition via large-scale weak supervision},
  author={Radford, Alec and Kim, Jong Wook and Xu, Tao and Brockman, Greg and McLeavey, Christine and Sutskever, Ilya},
  booktitle={International Conference on Machine Learning},
  pages={28492--28518},
  year={2023},
  organization={PMLR}
}
```
