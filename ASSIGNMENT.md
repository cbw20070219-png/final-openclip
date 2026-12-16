# NumPy OpenCLIP — Student Lab

Complete the real fine-tuned ViT-B-32 using elementary NumPy. Exercise locations, numbers and selected Step positions match `szu-python/lab.md`: **nine exercises with 45 step blanks**, rather than entire missing functions. 183/249 executable lines (73.5%) are provided; 66/249 (26.5%) are withheld. Detailed answers and teaching explanations are in [../lab.md](../lab.md).

The release contains exactly six Python files:

| File | Purpose | Exercises |
| --- | --- | --- |
| preprocess_image.py | PIL resize/crop, pixel normalization and tensor layout | Fully provided |
| preprocess_text.py | Original BPE, caption+headline, token IDs and padding | Fully provided |
| image_encoder.py | Patches, multi-head attention, residual blocks and image encoding | TODO-01 to TODO-06 |
| text_encoder.py | Word/position embeddings, causal attention and EOT pooling | TODO-07 |
| clip.py | Loading, cosine similarity, symmetric CLIP loss and ranking | TODO-08 to TODO-09 |
| test.py | Reference checks and arbitrary text/image retrieval | Fully provided |

| Exercise | File and method | Answer lines | Focus |
| --- | --- | ---: | --- |
| TODO-01 | image_encoder.py · ImageEncoder.patchify | 3 | Patch axes and pixel order |
| TODO-02 | image_encoder.py · MultiHeadAttention.split_heads | 2 | Head splitting |
| TODO-03 | image_encoder.py · MultiHeadAttention.__call__ | 16 | Q/K/V, scaled scores and stable softmax |
| TODO-04 | image_encoder.py · TransformerBlock.__call__ | 8 | Pre-norm and two residual paths |
| TODO-05 | image_encoder.py · ImageEncoder.embed | 3 | Patch projection, CLS and positions |
| TODO-06 | image_encoder.py · ImageEncoder.__call__ | 10 | Twelve layers, CLS pooling and image normalization |
| TODO-07 | text_encoder.py · TextEncoder.__call__ | 13 | Causal layers, EOT pooling and projection |
| TODO-08 | clip.py · CLIP.similarity | 1 | Bidirectional cosine matrix |
| TODO-09 | clip.py · CLIP.contrastive_loss | 10 | Symmetric CLIP objective |

Only `[TODO-XX]` steps need answers. Replace each `raise NotImplementedError("TODO-XX Step N")` with the calculation described by the adjacent English comment. Keep the provided steps and calling structure. Shapes, axes and weight-transpose rules are documented beside each blank. Preprocessing, LayerNorm, ordinary GELU, causal masking, word embeddings, text L2 normalization, weight loading, sorting and tests are already complete.

Use elementary NumPy: array, reshape, transpose, tile, concatenate, stack, mean/sum/max, sqrt/exp, matrix multiplication and indexing, plus basic Python loops and lists. math.log and the provided math.erf GELU are Python standard-library functions. Do not call PyTorch, open_clip, SciPy, regex, ftfy or advanced NumPy model helpers.

Inputs are `[B,3,224,224]` images and `[B,77]` BPE IDs; both towers return normalized `[B,512]`. The visual tower has 12 layers, width 768, 12 heads and MLP width 3072; text has 12 layers, width 512, 8 heads and MLP width 2048. Head dimension is 64. Linear weights are `[out,in]` and need `.T`; final visual.proj/text_projection are `[in,out]` and do not. Use causal=True on text; the real checkpoint has no padding-key mask. Locate the first EOT=49407. Text normalization is provided to avoid repeating the image-normalization exercise.

`openclip.npz` contains the single fine-tuned 151,277,313-parameter FP32 model and original BPE merges. No model configuration or pretrained-model selection is needed. Model math uses NumPy, Pillow handles image I/O, and standard-library modules handle text and files. This directory contains inference and objective exercises; actual fine-tuning is in the teacher project.

```powershell
cd C:\Users\Fanfy\Desktop\fylab\szu_python_openclip\openclip_student
python test.py
python test.py --check
python test.py --text "a person riding a bicycle"
python test.py --image "C:\path\to\photo.jpg"
python test.py --interactive
python test.py --text "a basketball player" --output results
```

Unfinished code reports the first missing step. After completion, `python test.py` starts continuous interaction: type plain text or paste an image path. Text returns only one best image path; an image returns only the best caption and headline. The model/gallery loads once. Enter `q` to exit; `text:...` and `image:...` also work. `--output` exports this single result. The default gallery contains ten curated local pairs.

`python test.py --check` calculates its own features, checks reference tokens/embeddings and the objective, then runs five text-to-image and five image-to-text cases.

`data.csv` preserves all 20,000 source records. `demo_data` holds images, texts, source URLs, cases and independent references. These ten selected successes validate code, not overall accuracy.

## Restore demo data

Keep `demo_data/data.csv` and `demo_data/rebuild.py`. Restore images, cases and independent reference with:

```powershell
python demo_data/rebuild.py
```

An existing restored dataset can be used with `--source-root "C:\path\to\datasets"`. The reference comes from the teacher file, not the unfinished student code. See [demo_data/README.md](demo_data/README.md).

## Restore the complete dataset

The shared datasets directory keeps only its source CSV and Python recovery script:

```powershell
python ../datasets/rebuild.py
python test.py --full-gallery --text "a person riding a bicycle"
```

This creates raw/images and processed/all.csv; full-gallery mode then searches the 20,000 candidates using matching teacher features. Fine-tuning records and code are in `openclip_teacher`.
