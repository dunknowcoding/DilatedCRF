# DilatedCRF
Pytorch implementation for fully-learnable DilatedCRF. 
***********************************
If you find my work helpful, please consider our paper:
```
@article{Mo2022dilatedcrf,
    title={Dilated Continuous Random Field for Semantic Segmentation},  
    author={Xi Mo, Xiangyu Chen, Cuncong Zhong, Rui Li, Kaidong Li, Sajid Usman},
    booktitle={IEEE International Conference on Robotics and Automation}, 
    year={2022}  
}
```
***********************************
## Easy Setup
Please install these required packages by official guidance:

`python >= 3.6`   
`pytorch >= 1.0.0`  
`torchvision`   
`pillow`   
`numpy`

### CPU smoke test

Run `python DialatedCRF.py --help` and `python -m unittest discover -v -s tests`
from the project root. CI uses Python 3.12, PyTorch 2.15.0 (CPU), torchvision
0.29.2, NumPy and Pillow. The tests generate their own pairs and checkpoints.
They check that training resumes with optimizer state and that validation
writes predictions and metrics. They do not require pretrained weights.

## How to Use
### 1. Prepare dataset
* Dowload `suction-based-grasping-dataset.zip` (1.6GB) [[link](https://vision.princeton.edu/projects/2017/arc/)].
Please cite relevant paper:
```
@article{zeng2018robotic, 
    title={Robotic Pick-and-Place of Novel Objects in Clutter with Multi-Affordance Grasping and Cross-Domain Image Matching},  
    author={Zeng, Andy and Song, Shuran and Yu, Kuan-Ting and Donlon, Elliott and Hogan, Francois Robert and Bauza, Maria and Ma, Daolin and Taylor, Orion and Liu,     Melody and Romo, Eudald and Fazeli, Nima and Alet, Ferran and Dafle, Nikhil Chavan and Holladay, Rachel and Morona, Isabella and Nair, Prem Qu and Green, Druck and Taylor, Ian and Liu, Weber and Funkhouser, Thomas and Rodriguez, Alberto},  
    booktitle={Proceedings of the IEEE International Conference on Robotics and Automation}, 
    year={2018}  
}
```
* Train your own semantic segmentation classifers on the suction dataset, generate training samples and test samples for DilatedCRF. You can also download my 
training set and test set (872MB) [[link](https://drive.google.com/file/d/1EhXTVPmgE4mg4ImnKEsd72St2O_zHE2d/view?usp=sharing)], extract the default folder `dataset` to the main directory.   
**NOTE: Customized training and test samples must be organized the same as the default dataset format.**

### 2. Train network
* If you want to customize training process, modify `utils/configuration.py` parameters according to its instructions.
* Train DilatedCRF use default `dataset` folder, or customized dataset path by `-d` argument.   
**NOTE: checkpoints will be written to the default folder `checkpoint`.**
    ```
    python DialatedCRF.py -train
    ```  
    or restore training using the lattest `.pt` file stored in default folder `checkpoint`:
    ```
    python DialatedCRF.py -train -r
    ```
    or you may want to use specified checkpoint:
    ```
    python DialatedCRF.py -train -r -c path/to/your/ckpt
    ```
    Note that checkpoint file must match the parameter `"SCALE"` specified in `utils/configuration.py`. To specify customized dataset folder, use:   
    
    ```
    python DialatedCRF.py -train -d your/dataset/path
    ```
    
For each of `train` and `test`, pair RGB predictions under `output/` with
grayscale masks under `annotations/` using identical filenames. Use the
configured `INT_CLS` for training and `VAL_INT` for validation. Each image
and mask must have identical dimensions. Keep `SIZE` and `SCALE` unchanged
when resuming and increase `EPOCHS` beyond the saved epoch.

### Optional mixed-size training

By default, prepare all images on the configured `SIZE` grid. The legacy
loader still pads uniformly smaller training images with zeros and counts
the padded labels as class 0. Mixed sizes require the opt-in adapter.

```sh
python DialatedCRF.py -train --resize-grid -d dataset
python DialatedCRF.py -v --resize-grid -d dataset -c checkpoint/example.pt
```

Replace the example filename with the checkpoint produced by training.
The adapter resizes each RGB prediction bilinearly to the fixed internal
grid, runs **one** CRF batch, then resizes the logits back to each original
shape. The masks stay on their original grids. No padding enters the loss
or metrics. With default weighted cross-entropy, each real pixel contributes
its class weight, so larger images can contribute more. IoU, precision and
recall pool pixels within each batch. Epoch logs average the batch values.

For integration with a segmentation network, pass an NCHW tensor to
`crf.forward_resized(features)` or a list of CHW tensors with different
sizes to `crf.forward_ragged(features)`. The latter returns a list in input
order. Each input must have `NUM_CLS` channels. Both paths support autograd.
Direct `crf(features)` still requires the configured grid.

Run `python -m examples.train_resized` from the repository root for a CPU
example with two small U-shaped networks and a CRF between them. It checks
gradients and updates at 32 × 32, 80 × 80 and both sizes in one batch.
This proxy gives each image equal reconstruction weight. The CRF's learned
projections remain grid-specific. Rescaling may change aspect ratio or
lose fine detail. This example does not establish accuracy on a W-Net task.

### 3. Validation

Use a trusted local checkpoint with matching configuration and the test
pairs described above. The original [42.4 MB checkpoint](https://drive.google.com/file/d/1fMhrxR9mIx3MthqzI3Z94mxjoOj8knHk/view?usp=sharing)
used `SCALE=0.25`. Its public link returned HTTP 404 on 2026-12-14.
You can use a checkpoint generated by the training command instead.

    ```
    python DialatedCRF.py -v
    ```
    or specify both the dataset and a trusted local checkpoint (replace the example filename)
    ```
    python DialatedCRF.py -v -d your/path/to/dataset/folder -c checkpoint/example.pt
    ```
* Final results will be written to folder `results`. Metrics including `Jaccard`, `F1-score`, `accuracy`, etc., will be gathered as `evaluation.txt` in the folder `results/evaluation`
********************************** 
Contributed by Xi Mo,   
License: Apache 2.0
