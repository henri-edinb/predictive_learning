# Predictive learning

## How it works

This repository accompanies the paper [Predictive learning with local plasticity in excitatory-inhibitory networks](https://www.biorxiv.org/content/10.64898/2026.08.31.748357v1).

The models learn representations of images and sequences through local synaptic updates. Feed-forward connections carry the current input, lateral inhibition lets units compete as their activity settles, and lateral excitation carries information from the previous state. The notebooks examine the resulting representations through learned filters, reconstruction error, activity correlations, and sequence extrapolation.

Start with [Gaussian dynamics](guassian_dynamics.ipynb) for a small synthetic example or [Moving MNIST](moving_mnist_sequence_model.ipynb) for a sequence prediction example. Some notebooks use Colab or local dataset paths. Check the setup cells before running them.

## Notebooks

| Notebook | What it shows |
| --- | --- |
| [Gaussian dynamics](guassian_dynamics.ipynb) | Tracks reconstruction, output decorrelation, and consistency on 2D Gaussian and synthetic crossbar inputs. |
| [Crossbar learning rules](crossbar_non_gaussian.ipynb) | Compares feed-forward plasticity rules on synthetic crossbar inputs. |
| [Static MNIST](mnist_non_gaussian.ipynb) | Compares Hebbian, predictive, BCM, and Földiák learning on digit images. |
| [CIFAR-10 image patches](cifar_non_gaussian.ipynb) | Compares predictive, Hebbian, and BCM learning on ZCA-whitened image patches. |
| [ImageNet image patches](imagenet_non_gaussian.ipynb) | Compares the same three rules on Imagenette using held-out reconstruction error, unit activity, and learned filters. |
| [ImageNet patch example](imagenet_non_gaussian.ipynb) | Loads and displays a whitened ImageNet patch through the Hugging Face-backed generator. |
| [Moving crossbar sequences](moving_cross_sequence_model.ipynb) | Trains sequence predictors on moving crossbars and compares constant and dynamic learning rates. |
| [Moving MNIST sequences](moving_mnist_sequence_model.ipynb) | Trains a sequence predictor with a dynamic learning rate on moving digits. |
| [CatCam video](catcam_video_model.ipynb) | Extracts whitened on/off patches from natural video and trains a predictive network on them. |
| [Continuous crossbar model](continouos_model_crossbar.ipynb) | Runs a continuous rate-based lateral inhibitory model on moving crossbars. |
| [Asynchronous CIFAR-10 model](continuous_async_model_cifar.ipynb) | Runs the asynchronous rate-based model on CIFAR-10 image patches. |
| [Asynchronous excitatory-inhibitory CIFAR-10 model](ei_continuous_async_model_cifar.ipynb) | Runs the probabilistic excitatory-inhibitory model on CIFAR-10 image patches. |
| [Sequence comparison and figures](sequential_figure.ipynb) | Trains and compares models across crossbar, Moving MNIST, and CatCam sequences and generates figures and GIFs. |
| [Article topic embeddings](article_topic_embeddings.ipynb) | Explores lateral inhibition and Gaussian mixtures on AG News embeddings and synthetic 2D clusters. |

### Run the ImageNet patch comparison

Open [imagenet_non_gaussian.ipynb](imagenet_non_gaussian.ipynb) in Jupyter from the repository root. If needed, uncomment the `%pip install` line in the setup cell, then run all cells. A CPU is sufficient.

The first run automatically downloads the 99 MB [Imagenette 160 px archive](https://github.com/fastai/imagenette), a ten-class subset of ImageNet, to `~/.cache/predictive_learning/imagenette2-160.tgz`. Subsequent runs verify and reuse the archive offline. No ImageNet login or manual extraction is needed.

The notebook samples 32 training images and 4 validation images per class, draws eight 16×16 grayscale patches per image, and fits ZCA on training patches only. Each rule gets the same initialization, patch order, and validation sample. The quick run uses 64 units and 500 updates per rule. Adjust `units`, `updates`, and `settling_steps` in the setup cell for longer experiments.

## Movies

### Sequence extrapolation in the Moving MNIST dataset

| Example 1 | Example 2 | Example 3 |
| :---: | :---: | :---: |
| <img src="./gifs/moving_mnist_gif1.gif" width="220px" alt="Ex 1"> | <img src="./gifs/moving_mnist_gif2.gif" width="220px" alt="Ex 2"> | <img src="./gifs/moving_mnist_gif3.gif" width="220px" alt="Ex 3"> |
| **Example 4** | **Example 5** | **Example 6** |
| <img src="./gifs/moving_mnist_gif4.gif" width="220px" alt="Ex 4"> | <img src="./gifs/moving_mnist_gif5.gif" width="220px" alt="Ex 5"> | <img src="./gifs/moving_mnist_gif6.gif" width="220px" alt="Ex 6"> |
| **Example 7** | **Example 8** | **Example 9** |
| <img src="./gifs/moving_mnist_gif7.gif" width="220px" alt="Ex 7"> | <img src="./gifs/moving_mnist_gif8.gif" width="220px" alt="Ex 8"> | <img src="./gifs/moving_mnist_gif9.gif" width="220px" alt="Ex 9"> |

### Sequence extrapolation in the Crossbar dataset
| Example 1 | Example 2 | Example 3 |
| :---: | :---: | :---: |
| <img src="./gifs/sequence_crossbar_gif1.gif" width="220px" alt="Ex 1"> | <img src="./gifs/sequence_crossbar_gif2.gif" width="220px" alt="Ex 2"> | <img src="./gifs/sequence_crossbar_gif3.gif" width="220px" alt="Ex 3"> |

## API reference

### Networks

The network classes live in [`networks.py`](networks.py). Each exposes `default_hparams(input_shape)` as a starting point.

| Class | Model |
| --- | --- |
| `LateralInhibitoryLayer` | Recurrent inhibitory dynamics with feed-forward, lateral, and temporal plasticity. |
| `RateLateralInhibitoryLayer` | Continuous rate-based lateral inhibition. |
| `ProbabilisticExcitatoryInhibitoryLayer` | Probabilistic excitatory-inhibitory dynamics. |

### Creating a Network
To create a network, configure its parameters using the default hyperparameter template and instantiate the class:

```python
from networks import LateralInhibitoryLayer

# Get default hyperparameters for a given input shape (e.g., 12x12 image)
hparams = LateralInhibitoryLayer.default_hparams((12, 12, 1))

# Customize hyperparameters
hparams['num_units_y'] = 36       # Number of neurons in the layer
hparams['activation'] = 'relu'    # Activation function
hparams['gradient'] = 'voltage'   # Gradient calculation method
hparams['w_update'] = 'bcm_abs'   # Weight update rule
hparams['w_lr'] = 0.01            # Feedforward learning rate

# Instantiate the network
net = LateralInhibitoryLayer(hparams)
```

### Network Configuration Options

**Activation Functions** (`hparams['activation']`):
* `'relu'`: standard Rectified Linear Unit.
* `'sigmoid'`: standard logistic sigmoid.
* `'tanh'`: hyperbolic tangent.
* `'exp'`: exponential activation.
* `'linear'`: pass-through (linear) activation.

**Gradients** (`hparams['gradient']`):
* `'voltage'`: Updates based on voltage integration.
* `'rate'`: Updates based solely on rate changes.

**Updates (`w_update`, `p_update`, `m_update`)**:
The network processes synaptic updates over three main connectivity matrices. Common plasticity rules for each matrix are listed below.

* **W (Feedforward)**: Connects inputs (x) to the layer (y).
  * Examples: `'hebbian'`, `'foldiak'`, `'oja'`, `'pehlevan'`, `'chklovskii'`, `'reconstruction'`, `'perceptron'`, `'bcm_abs'`, `'bcm_linear'`, `'bcm_sqr'`, `'bcm_thrs'`.
* **P (Temporal/Prediction)**: Connects previous states (y at t-1) to current states (y at t).
  * Examples: `'hebbian'`, `'chklovskii'`, `'foldiak'`, `'oja'`, `'pehlevan'`, `'reconstruction'`, `'perceptron'`, `'bcm_abs'`, `'bcm_linear'`, `'bcm_sqr'`, `'bcm_thrs'`, `'stdp'`.
* **M (Lateral/Recurrent)**: Internal recurrent connections between units (y to y) for lateral inhibition.
  * Examples: `'hebbian'`, `'chklovskii'`, `'foldiak'`, `'foldiak-constant'`, `'oja'`, `'pehlevan'`, `'perceptron'`, `'bcm_abs'`.

### Generators

The input generators live in [`generators.py`](generators.py). They provide synthetic inputs, still images, and video sequences.

### Creating a Generator
Start with `MultipleSpeedCrossingBar.default_params()`, adjust the returned dictionary, and pass it to the constructor. Dataset-backed generators may take a file path or keyword arguments instead.

```python
from generators import MultipleSpeedCrossingBar

# Get default parameters
gen_params = MultipleSpeedCrossingBar.default_params()

# Modify parameters
gen_params['screen_size'] = 12
gen_params['bar_size'] = 1
gen_params['max_bar_speed'] = 1
gen_params['noise_freq'] = 0.05

# Instantiate the generator
gen = MultipleSpeedCrossingBar(gen_params)

# Fetching samples during a training loop
for step in range(100):
    # For i.i.d. samples:
    gen.set_random_position()

    # Or, to simulate continuous temporal motion:
    # gen.set_next_position()

    # Retrieve the state
    frame = gen.get_current_frame()
```

### Generator lookup

| Generator | Input and configuration |
| --- | --- |
| `EllipticGaussianGenerator` | Synthetic Gaussian inputs. |
| `MultipleSpeedCrossingBar`, `MultipleSpeedCrossingBarZeroMean` | Moving crossbars configured with `screen_size`, `bar_size`, `max_bar_speed`, and `noise_freq`. |
| `PredictableMovingBar` | Synthetic moving-bar sequences. |
| `MNIST`, `MovingMNIST32` | Static digits and moving digit sequences. |
| `CifarImagePatches` | Grayscale CIFAR-10 patches with `patch_size`, `whitening`, `whiten_eps`, and `cache_dir`. |
| `OnOffGrayImageNETPatches`, `OnOffGrayImageNETPatchesHF` | Grayscale on/off ImageNet patches using a local dataset or Hugging Face. |
| `CatCamPatch16` | CatCam video patches with configurable `directory`, `num_movies`, `patch_size`, and `whitening`. |
