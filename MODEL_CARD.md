---
library_name: pytorch
pipeline_tag: image-classification
---
# Agent Agro

Six convolutional blocks classify RGB satellite patches for an IBM AI capstone.
The checkpoint is a PyTorch state dictionary. Use model.py with load_model(repo_id)
and predict(net, [pil_image]). Inputs are resized to 64 by 64 with bilinear
interpolation and normalized using ImageNet channel statistics.
Output columns are non-agricultural (0) and agricultural (1).

The course comparison notebook reports 99.88% accuracy on 6,000 images.
Independence from training data has not been established. This result has
not been reproduced on a new region. Differences in season, resolution,
cloud cover and mixed land use can affect predictions. Use for exploration.
This classifier does not delineate field boundaries or measure acreage.
