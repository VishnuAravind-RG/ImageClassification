# Image classification | digit split audit

The NumPy/SciPy digit exercise in `basecode/nnScript.py` can be checked independently of the CNN and face exercises. From the repository root use Python 3.10+ in a virtual environment with NumPy and SciPy (`python -m pip install numpy scipy`).

```sh
python basecode/nnScript.py --demo
python -m unittest discover -s basecode -p test_digits.py
```

Expected for the synthetic fixture only

```text
rows 30/10/10 | pixels [0, 2]
Validation majority baseline 10.0%
```

Each digit contributes four development rows and one test row. One development row per digit goes to validation. Pixel 1 varies only outside training and must disappear. Ties for the most common training digit go to the lowest digit. This demo measures no trained model.

For the full exercise, `python basecode/nnScript.py` reads the local sibling `mnist_all.mat`, trains and writes **params.pickle** in the working directory (overwrites an existing output). Use a fresh output directory if retaining earlier runs. Only use trusted inputs. Training reserves 1,000 rows per digit, uses seed 42 for splitting and initialization, and reports a majority baseline alongside network accuracies. Inputs need train0…train9 and test0…test9 matrices of matching width with finite 0–255 pixels. Reduce validation_size in split_digits for small custom fixtures. Feature indices may differ from earlier runs because validation rows no longer influence selection.
