---
deeplabcut:
  last_content_updated: '2026-11-18'
  last_metadata_updated: '2026-12-08'
  ignore: false
  visibility: online
  status: outdated
  recommendation: update
  notes: Useful but needs to be updated and clarified.
---

(file:hardware-requirements)=

# Technical & hardware considerations

## Quick summary

On our {ref}`install page <sec:hardware-considerations-during-install>`
we highlight that for GPU computing through standard installation you need a NVIDIA GPU, with at least 8 GB of memory.
Note, some info is repeated here, and will be updated as systems and hardware changes.

### Computer

For reference, we use e.g. Dell workstations (79xx series) with **Ubuntu 16.04 LTS, 18.04 LTS, or 20.04 LTS** and run a Docker container that has TensorFlow, etc. installed (https://github.com/DeepLabCut/Docker4DeepLabCut2.0).

### Computer hardware

Ideally, you will use a strong GPU with *at least* 8GB memory such as the [NVIDIA GeForce 1080 Ti, 2080 Ti, or 3090](https://marketplace.nvidia.com/en-us/consumer/graphics-cards/). A GPU is not strictly necessary, but on a CPU the (training and evaluation) code is considerably slower (10x) for ResNets, but MobileNets and EfficientNets are slightly faster. Still, a GPU will give you a massive speed boost. You might also consider using cloud computing services like [Google cloud/amazon web services](https://github.com/DeepLabCut/DeepLabCut/issues/47) or Google Colaboratory.

```{note}
If you encounter errors during inference related to
`torch.inference_mode` and DirectML, set the environment variable
`DLC_DIRECTML_NO_GRAD=true` before starting Python. This switches the inference
context to `torch.no_grad`, which is compatible with the DirectML execution path.
```

### Camera Hardware

The software is very robust to track data from any camera (cell phone cameras, grayscale, color; captured under infrared light, different manufacturers, etc.). See demos on our [website](https://www.mousemotorlab.org/deeplabcut/).

### Software

**Operating System:** Linux (Ubuntu), MacOS\* (Mojave), or Windows 10. However, the authors strongly recommend Ubuntu! \*MacOS does not support NVIDIA GPUs (easily), so we only suggest this option for CPU use or a case where the user wants to label data, refine data, etc and then push the project to a cloud resource for GPU computing steps, or use MobileNets.

**Anaconda/Python3:** Anaconda: a free and open source distribution of the Python programming language (download from https://www.anaconda.com/). DeepLabCut is written in Python 3 (https://www.python.org/) and not compatible with Python 2.

**For the TensorFlow Engine:** You will need [TensorFlow](https://www.tensorflow.org/).
We used version 1.0 in the paper, later versions also work with the provided code (we
tested **TensorFlow versions 1.0 to 1.15, and 2.0 to 2.18**); we
recommend TF2.12 for Python 3.10 with GPU support. Note that native GPU support for Windows was dropped after TF version 2.10. We recommend Windows users to install [the Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/install) if they want to keep GPU support with TensorFlow.

To note, is it possible to run DeepLabCut on your CPU, but it will be VERY slow (see:
[Mathis & Warren](https://www.biorxiv.org/content/early/2018/10/30/457242)). However, this is the preferred path if you want to test
DeepLabCut on your own computer/data before purchasing a GPU, with the added benefit of
a straightforward installation! Otherwise, use our COLAB notebooks for GPU access for
testing.

Docker: We highly recommend advanced users use the supplied [Docker container](docker-containers).

NOTE: [Currently GPU support in Docker Desktop is only available on Windows with the
WSL2 backend.](https://docs.docker.com/desktop/features/gpu/)
