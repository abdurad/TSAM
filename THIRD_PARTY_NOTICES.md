# Third-party notices

## Segment Anything

Files in `tsam/sam/` contain components from Meta's Segment Anything implementation. Copyright notices and useful upstream documentation are retained. The Apache License 2.0 is provided in `licenses/SAM-LICENSE`.

Source: https://github.com/facebookresearch/segment-anything

## Ref-AVS

The dataset organization and evaluation metric definitions derive from the Ref-AVS implementation by GeWu-Lab. Attribution is included at the top of the relevant modules. Its MIT license is provided in `licenses/REF-AVS-LICENSE`.

Source: https://github.com/GeWu-Lab/Ref-AVS

## VGGish

`tsam/audio/vggish.py` is the unmodified VGGish implementation and input processor from TorchAudio v2.5.1, derived from torchvggish and TensorFlow's VGGish. Its original TensorFlow copyright and Apache-2.0 notice are retained. The license is in `licenses/VGGISH-LICENSE`; source provenance and SHA-256 are in `tsam/audio/source.json`. The extractor downloads official pretrained weights separately and does not include them in the source repository.

Source: https://github.com/pytorch/audio/blob/v2.5.1/src/torchaudio/prototype/pipelines/_vggish/_vggish_impl.py

## Project website

The existing project website retains its template attribution and CC BY-SA 4.0 notice in `index.html`. The code license does not replace those website notices.

## Conference logo

`static/images/cvpr2025-logo.png` is the conference logo supplied for the project page, downloaded from https://muskie82.github.io/4dtam/media/logo/logo-cvpr.png. It is used to identify the conference; the implementation license does not apply to this logo.
